import os
os.environ["LIDRA_SKIP_INIT"] = "true"
import argparse
import torch
import cv2
import numpy as np
import json
import re
import trimesh
import sys

from src.models import load_vggt_model, load_sam3_image_model, load_sam3_video_model, unload_model
from src.utils import load_video_frames, vis_instance_masks
from src.geometry_utils import align_to_room_coordinate_system, align_vggt_predictions, get_optimal_view_frame_id, get_walls_info
from src.vggt_predict import vggt_predict
from src.object_segmentation import segment_room_shell, segment_and_track
from src.sg_deduplication import self_category_deduplicate, cross_category_deduplicate
from src.mesh_deduplication import (
    MeshDedupConfig,
    deduplicate_scene_instances,
    format_mesh_dedup_summary,
)
from src.instance_generation import generate_3d_asset_in_subprocess, generate_3d_asset
from src.instance_review import run_instance_review, write_disabled_review
from src.sp_refinement import (
    refine_supported_by_floor_object,
    refine_attached_to_wall_object,
    refine_embedded_in_wall_object,
    refine_supported_by_other_object,
    upright_instance,
    instance_orientation_metrics,
)
from src.agent_backend import add_backend_arguments, make_json_client, make_runner
from src.object_discovery import discover_categories
from src.relation_utils import make_instance_id, normalize_relationship
from src.relation_inference import infer_instance_relationships
from src.visual_spatial_alignment import align_all_instances
from src.floor_generation import create_textured_floor, extract_floor_points, compute_floor_footprint
from src.room_layout import create_layout_shell, fit_layout_from_masks
from src.room_structure import (
    RoomBoundsConfig,
    camera_centers_from_extrinsics,
    estimate_room_bounds,
    format_room_bounds_summary,
    render_room_bounds_preview,
)
from src.wall_generation import create_textured_walls
from src.room_structure_generation import (
    RoomStructureConfig,
    localize_room_structures,
    public_structure_record,
    render_room_structures_preview,
    save_room_structure_reports,
    segment_room_structures,
)
from src.room_height import RoomHeightConfig, estimate_room_height
from src.structure_sam3d import (
    STRUCTURE_CATEGORIES,
    attach_structure_candidates,
    build_structure_generation_inputs,
    constrain_structure_assets,
    deduplicate_structure_assets,
)
from src.replacement.instance_replacer import ReplacementConfig, run_stage35_replacement
from src.replacement.structure_replacer import run_structure_replacements
from src.support_graph import build_support_edges, topological_order
from src.support_surfaces import bottom_footprint, choose_surface, extract_surfaces, place_on_surface, scored_candidates
from src.surface_relation import run_dsh_surface_assignment
from src.scene_agent.state import object_root_name


def _instances_scene_bounds(all_instances):
    """Return world-space bounds of all instance meshes after Stage 4 transforms."""
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for category_instances in all_instances.values():
        for instance_info in category_instances:
            transformed_mesh = instance_info['original_mesh'].copy()
            transformed_mesh.apply_transform(instance_info['T'])
            lower = np.minimum(lower, transformed_mesh.bounds[0])
            upper = np.maximum(upper, transformed_mesh.bounds[1])
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError('No instance meshes available to compute the scene bounds')
    return np.stack([lower, upper])


def _instance_bottom_z(instance_info):
    mesh = instance_info['original_mesh'].copy()
    mesh.apply_transform(instance_info['T'])
    return float(mesh.bounds[0][2])


def _mask_scene_bounds(vggt_results, object_masks):
    """Estimate pre-SAM3D object bounds from confidence-filtered mask points."""
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for category_instances in object_masks.values():
        for track in category_instances:
            lows, highs = [], []
            for record in track:
                frame_id = int(record['frame_id'])
                mask = np.asarray(record['mask']).astype(bool)
                points = vggt_results['world_points'][frame_id][mask]
                confidence = vggt_results['world_points_conf'][frame_id][mask]
                valid = np.isfinite(points).all(axis=1) & np.isfinite(confidence)
                if np.count_nonzero(valid) < 20:
                    continue
                points, confidence = points[valid], confidence[valid]
                points = points[confidence >= np.percentile(confidence, 50)]
                if len(points) >= 10:
                    lows.append(np.percentile(points, 2, axis=0))
                    highs.append(np.percentile(points, 98, axis=0))
            if lows:
                lower = np.minimum(lower, np.percentile(lows, 50, axis=0))
                upper = np.maximum(upper, np.percentile(highs, 50, axis=0))
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        return None
    return np.stack([lower, upper])


def _freeze_room_geometry(vggt_results, wall_masks, floor_masks, args, object_masks):
    """Freeze room XY bounds from reconstruction geometry, before asset generation."""
    floor_points = extract_floor_points(vggt_results['world_points'], floor_masks)
    if len(floor_points) >= 3:
        footprint_points = np.asarray(floor_points)
    else:
        cloud = np.asarray(vggt_results['point_cloud_data'].vertices)
        cloud = cloud[np.isfinite(cloud).all(axis=1) & (np.abs(cloud[:, 2]) < 0.05)]
        if len(cloud) < 3:
            raise ValueError('Not enough near-floor points to freeze room bounds before SAM3D')
        footprint_points = cloud
    lo = np.percentile(footprint_points[:, :2], 2, axis=0)
    hi = np.percentile(footprint_points[:, :2], 98, axis=0)
    geometry_bounds = _mask_scene_bounds(vggt_results, object_masks)
    fallback_source = 'furniture_mask_points_and_floor'
    if geometry_bounds is None:
        geometry_bounds = np.array([[lo[0], lo[1], 0.0], [hi[0], hi[1], 0.0]])
        fallback_source = 'floor_points_only'
    fallback_lo, fallback_hi = compute_floor_footprint(
        vggt_results['point_cloud_data'], geometry_bounds,
        floor_points=floor_points, margin=args.floor_margin,
    )
    if args.room_bounds_mode == 'hybrid':
        try:
            camera_centers = camera_centers_from_extrinsics(vggt_results['extrinsics'])
            floor_lo, floor_hi, report, debug = estimate_room_bounds(
                vggt_results['world_points'], wall_masks, floor_points,
                fallback_bounds=(fallback_lo, fallback_hi),
                camera_centers=camera_centers, config=RoomBoundsConfig(),
            )
            try:
                render_room_bounds_preview(
                    report, debug, os.path.join(args.output_path, 'room_bounds_estimate.png')
                )
            except Exception as error:
                print(f'[Room geometry] Bounds preview failed ({error}); report only')
        except Exception as error:
            print(f'[Room geometry] Wall estimation failed ({error}); using floor footprint')
            floor_lo, floor_hi = fallback_lo, fallback_hi
            report = {
                'mode': 'hybrid',
                'fallback_bounds': {'lo': fallback_lo.tolist(), 'hi': fallback_hi.tolist()},
                'final_bounds': {'lo': floor_lo.tolist(), 'hi': floor_hi.tolist()},
                'error': str(error),
                'warnings': ['room-bounds estimation failed; floor footprint used'],
            }
    else:
        floor_lo, floor_hi = fallback_lo, fallback_hi
        report = {
            'mode': 'floor_footprint',
            'fallback_bounds': {'lo': fallback_lo.tolist(), 'hi': fallback_hi.tolist()},
            'final_bounds': {'lo': floor_lo.tolist(), 'hi': floor_hi.tolist()},
            'warnings': ['floor-footprint mode; SAM wall planes ignored'],
        }
    report['frozen_before_asset_generation'] = True
    report['fallback_object_evidence'] = fallback_source
    with open(os.path.join(args.output_path, 'room_bounds_estimate.json'), 'w') as file:
        json.dump(report, file, indent=2)
    print(f'[Room geometry] Frozen bounds: {format_room_bounds_summary(report)}')
    return floor_lo, floor_hi, floor_points


def _build_room_shell(args, point_cloud, base_bounds, floor_points, xy_bounds, layout, height, height_source, openings):
    floor, floor_info = create_textured_floor(
        point_cloud, base_bounds, args.floor_material, floor_points=floor_points,
        margin=args.floor_margin, thickness=args.floor_thickness, tile_size=args.floor_tile_size,
        xy_bounds=xy_bounds,
    )
    if layout is not None:
        shell, wall_info = create_layout_shell(
            layout, height, height_source, floor_info, floor.visual.material, args.wall_material,
            args.wall_thickness, args.wall_tile_size, openings,
        )
        floor_info.update(xy_bounds=wall_info['floor_xy_bounds'], footprint_xy=layout['footprint_xy'],
                          xy_bounds_source='wall_step')
        return shell, floor_info, wall_info
    shell = {'floor': floor}
    wall_info = None
    if args.wall_material:
        walls, wall_info = create_textured_walls(
            floor, base_bounds, args.wall_material, thickness=args.wall_thickness, tile_size=args.wall_tile_size,
            height=height, height_source=height_source, openings=openings,
        )
        if not walls:
            raise RuntimeError('No wall meshes could be generated from the floor perimeter')
        shell.update((wall.metadata['name'], wall) for wall in walls)
    return shell, floor_info, wall_info


def _calibrate_for_pipeline(args, *, estimate_only=False):
    from outputs.calibrate_metric_scale import calibrate_scene_scale
    from src.metric_scale import MetricScaleConfig

    return calibrate_scene_scale(
        args.output_path, checkpoint=args.moge_checkpoint, moge_python=args.moge_python,
        config=MetricScaleConfig(max_inferences=args.metric_scale_candidates),
        resolution_level=args.metric_scale_resolution_level, num_tokens=args.metric_scale_num_tokens,
        estimate_only=estimate_only,
    )


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = load_video_frames(args.input_video, args.max_frames).to(device)
    print(f"Loaded {len(frames)} frames for processing.")
    vggt_model = load_vggt_model().to(device)
    vggt_prediction_results = vggt_predict(frames, vggt_model)
    vggt_model = unload_model(vggt_model)
    del frames
    torch.cuda.empty_cache()

    if args.category_path:
        with open(args.category_path, 'r') as f:
            category_data = json.load(f)
        categories_and_relations = {
            category: normalize_relationship(relationship)
            for category, relationship in category_data.items()
        }
        detected_categories = list(categories_and_relations.keys())
    else:
        client = make_json_client(
            args.agent_backend, os.path.join(args.output_path, 'agent_calls'), codex_bin=args.codex_bin,
        )
        detected_categories, discovery_frame_ids = discover_categories(
            vggt_prediction_results['colors'],
            vggt_prediction_results['extrinsics'],
            client,
            num_frames=args.discovery_frames,
        )
        categories_and_relations = {category: None for category in detected_categories}
        with open(os.path.join(args.output_path, 'discovered_categories.json'), 'w') as f:
            json.dump({
                'categories': detected_categories,
                'frame_ids': discovery_frame_ids,
            }, f, indent=2, ensure_ascii=False)
    print(f"Detected categories: {detected_categories}")

    # Stage 2: Spatial-Guided Visual Deduplication

    # Use sam3 to predict floor and wall to align the scene to room_coordinate_system
    sam3_image_model = load_sam3_image_model()
    wall_masks, floor_masks, ceiling_masks = segment_room_shell(
        vggt_prediction_results['colors'], sam3_image_model
    )
    R, t = align_to_room_coordinate_system(
        vggt_prediction_results['world_points'],
        wall_masks,
        floor_masks,
        extrinsics=vggt_prediction_results['extrinsics'],
    )
    vggt_prediction_results = align_vggt_predictions(vggt_prediction_results, R, t)
    # save related results
    os.makedirs(os.path.join(args.output_path, 'color'), exist_ok=True)
    os.makedirs(os.path.join(args.output_path, 'depth'), exist_ok=True)
    os.makedirs(os.path.join(args.output_path, 'extrinsics'), exist_ok=True)
    os.makedirs(os.path.join(args.output_path, 'intrinsics'), exist_ok=True)
    np.savetxt(os.path.join(args.output_path, 'intrinsic.txt'), vggt_prediction_results['intrinsic'])
    for i, intrinsic in enumerate(vggt_prediction_results['intrinsics']):
        np.savetxt(os.path.join(args.output_path, 'intrinsics', f"{i}.txt"), intrinsic)
    vggt_prediction_results['point_cloud_data'].export(os.path.join(args.output_path, 'point_cloud.ply'))
    for i, image in enumerate(vggt_prediction_results['colors']):
        cv2.imwrite(os.path.join(args.output_path, 'color', f"{i}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    for i, depth in enumerate(vggt_prediction_results['depths']):
        cv2.imwrite(os.path.join(args.output_path, 'depth', f"{i}.png"), (depth * 1000).astype(np.uint16)) # scale 1000
    for i, extrinsic in enumerate(vggt_prediction_results['extrinsics']):
        np.savetxt(os.path.join(args.output_path, 'extrinsics', f"{i}.txt"), extrinsic)
    if args.metric_scale:
        from src.metric_scale import save_shell_mask_cache
        save_shell_mask_cache(args.output_path, wall_masks, floor_masks, ceiling_masks)
    sam3_image_model = unload_model(sam3_image_model)

    # load sam3 video model and video frames
    sam3_video_model = load_sam3_video_model()
    video_path = os.path.join(args.output_path, 'color')
    response = sam3_video_model.handle_request(
        request=dict(
            type="start_session",
            resource_path=video_path,
        )
    )
    session_id = response["session_id"]

    # for each category, segment and track the instances in the video
    all_masks = {}
    for category in detected_categories:
        print(f"Segmenting and tracking category: {category}")
        category_masks = segment_and_track(category, sam3_video_model, session_id)
        # here we deduplicate inside each category
        deduplicated_category_masks = self_category_deduplicate(category_masks, vggt_prediction_results['world_points'], vggt_prediction_results['world_points_conf'])
        all_masks[category] = deduplicated_category_masks
    room_structures_enabled = bool(
        args.wall_material and not args.disable_replacement and not args.disable_room_structures
    )
    raw_structure_masks = {}
    structure_segmentation_errors = {}
    if room_structures_enabled:
        raw_structure_masks, structure_segmentation_errors = segment_room_structures(
            sam3_video_model, session_id
        )
        import pickle
        with open(os.path.join(args.output_path, 'raw_structure_tracks.pkl'), 'wb') as file:
            pickle.dump(raw_structure_masks, file, protocol=pickle.HIGHEST_PROTOCOL)
    # here we deduplicate inside all objects
    deduplicated_all_masks = cross_category_deduplicate(all_masks, vggt_prediction_results['world_points'], vggt_prediction_results['world_points_conf'])
    floor_lo, floor_hi, floor_points = _freeze_room_geometry(
        vggt_prediction_results, wall_masks, floor_masks, args, deduplicated_all_masks
    )
    camera_centers = camera_centers_from_extrinsics(vggt_prediction_results['extrinsics'])
    wall_height, room_height_report = estimate_room_height(
        vggt_prediction_results['world_points'], ceiling_masks, camera_centers,
        (floor_lo, floor_hi), default_height=args.default_room_height,
        config=RoomHeightConfig(),
    )
    with open(os.path.join(args.output_path, 'room_height_estimate.json'), 'w') as file:
        json.dump(room_height_report, file, indent=2)
    print(
        f"[Room geometry] height={wall_height:.4f}, source={room_height_report['source']}, "
        f"ceiling_masks={len(ceiling_masks)}"
    )
    room_layout = None
    if args.room_layout_mode == 'wall_step' and args.wall_material:
        from importlib.util import find_spec
        if find_spec('mapbox_earcut') is None:
            room_layout = {'status': 'rectangular_fallback', 'reason': 'mapbox_earcut_unavailable'}
        else:
            room_layout = fit_layout_from_masks(
                (floor_lo, floor_hi), wall_height, vggt_prediction_results['world_points'],
                wall_masks, floor_masks, camera_centers, wall_thickness=args.wall_thickness,
            )
    wall_segments = room_layout['walls'] if room_layout and room_layout['status'] == 'wall_step_fitted' else None
    structure_exclusion_masks = {
        category: list(instances) for category, instances in deduplicated_all_masks.items()
    }
    if room_structures_enabled:
        for category in ('painting', 'corkboard', 'whiteboard'):
            if category not in structure_exclusion_masks:
                structure_exclusion_masks[category] = segment_and_track(
                    category, sam3_video_model, session_id
                )
                print(
                    f"[Room structures] auxiliary {category} exclusion tracks: "
                    f"{len(structure_exclusion_masks[category])}"
                )

    # vis the duplicated results
    vis_instance_masks(vggt_prediction_results['colors'], deduplicated_all_masks, os.path.join(args.output_path, 'instance_masks.mp4'))
    sam3_video_model = unload_model(sam3_video_model)

    structure_generation_instances = []
    structure_report = {'enabled': room_structures_enabled, 'instances': []}
    structure_dedup_report = {'enabled': room_structures_enabled, 'source_to_structure': {}}
    if room_structures_enabled:
        try:
            structure_generation_instances, structure_report, structure_dedup_report = \
                localize_room_structures(
                    raw_structure_masks,
                    vggt_prediction_results['intrinsics'],
                    vggt_prediction_results['extrinsics'],
                    (floor_lo, floor_hi), wall_height,
                    config=RoomStructureConfig(),
                    segmentation_errors=structure_segmentation_errors,
                    exclusion_tracks=structure_exclusion_masks,
                )
            if wall_segments is not None:
                try:
                    layout_instances, layout_report, layout_dedup = localize_room_structures(
                        raw_structure_masks, vggt_prediction_results['intrinsics'],
                        vggt_prediction_results['extrinsics'], (floor_lo, floor_hi), wall_height,
                        segmentation_errors=structure_segmentation_errors,
                        exclusion_tracks=structure_exclusion_masks, wall_segments=wall_segments,
                    )
                except (ValueError, FloatingPointError) as error:
                    room_layout.update(status='rectangular_fallback', reason='structure_projection_failed', error=str(error))
                    wall_segments = None
                else:
                    baseline_sources = {track for item in structure_generation_instances for track in item['source_track_ids']}
                    layout_sources = {track for item in layout_instances for track in item['source_track_ids']}
                    lost = sorted(baseline_sources - layout_sources)
                    if lost:
                        room_layout.update(status='rectangular_fallback', reason='structure_tracks_lost', lost_tracks=lost)
                        wall_segments = None
                    else:
                        structure_generation_instances, structure_report, structure_dedup_report = \
                            layout_instances, layout_report, layout_dedup
        except Exception as error:
            structure_report['error'] = repr(error)
            structure_dedup_report['error'] = repr(error)
        save_room_structure_reports(
            args.output_path, structure_report, structure_dedup_report
        )
    if room_layout is not None:
        room_layout.update(height=wall_height, height_source=room_height_report['source'])
        if wall_segments is None:
            room_layout.pop('footprint_xy', None)
            room_layout.pop('walls', None)
        with open(os.path.join(args.output_path, 'room_layout.json'), 'w') as file:
            json.dump(room_layout, file, indent=2)
        print(f"[Room geometry] wall_step: {room_layout['status']} ({room_layout.get('reason', 'accepted')})")

    # stage 3: Optimal-view asset generation

    # get optimal view frame id for each instance
    all_optimal_frame_ids = {}
    for category, category_masks in deduplicated_all_masks.items():
        all_optimal_frame_ids[category] = []
        for instance_masks in category_masks:
            optimal_frame_id = get_optimal_view_frame_id(vggt_prediction_results['world_points'], instance_masks)
            all_optimal_frame_ids[category].append(optimal_frame_id)

    structure_masks, structure_optimal_ids, structure_groups, generation_map = \
        build_structure_generation_inputs(structure_generation_instances)
    generation_masks = dict(deduplicated_all_masks)
    generation_masks.update(structure_masks)
    generation_optimal_ids = dict(all_optimal_frame_ids)
    generation_optimal_ids.update(structure_optimal_ids)
    shell_fit = None
    fitted_room_views = {}
    if args.room_material_fit:
        from src.room_material_stage import fit_provisional_shell, read_fit_options, render_shell_references

        scale = _calibrate_for_pipeline(args, estimate_only=True)
        if scale.get('status') != 'estimated':
            raise RuntimeError('Early room material fitting needs an accepted MoGe-3 scale estimate. '
                               'See metric_scale/metric_scale_report.json')
        shell, early_floor, early_walls = _build_room_shell(
            args, vggt_prediction_results['point_cloud_data'],
            np.array([np.r_[floor_lo, 0.], np.r_[floor_hi, wall_height]]), floor_points,
            (floor_lo, floor_hi), room_layout if wall_segments is not None else None,
            wall_height, room_height_report['source'], [],
        )
        folder = os.path.join(args.output_path, 'room_material_fit')
        shell_fit = fit_provisional_shell(
            args.output_path, folder, shell, early_floor, early_walls,
            read_fit_options(args.room_material_fit, args.codex_bin), scale['factor'],
        )
        if not args.disable_replacement:
            fitted_room_views = render_shell_references(
                folder, [frame for frames in generation_optimal_ids.values() for frame in frames],
            )
    with open(os.path.join(args.output_path, 'structure_generation_map.json'), 'w') as file:
        json.dump({'size_source': 'sam3d_complete_mesh', 'instances': generation_map}, file, indent=2)

    generated_instances = generate_3d_asset_in_subprocess(
        generation_masks,
        generation_optimal_ids,
        vggt_prediction_results['colors'],
        vggt_prediction_results['world_points'],
        vggt_prediction_results['extrinsics'],
        result_path=os.path.join(args.output_path, 'sam3d_results.pkl'),
    )
    structure_generated = {
        category: generated_instances.pop(category, [])
        for category in STRUCTURE_CATEGORIES
    }
    attach_structure_candidates(structure_generated, structure_groups)

    all_instances, deduplicated_all_masks, all_optimal_frame_ids, mesh_dedup_report = \
        deduplicate_scene_instances(
            generated_instances,
            deduplicated_all_masks,
            all_optimal_frame_ids,
            MeshDedupConfig(),
            enabled=not args.disable_mesh_dedup,
        )
    with open(os.path.join(args.output_path, 'mesh_dedup_report.json'), 'w') as file:
        json.dump(mesh_dedup_report, file, indent=2)
    print(f"[Stage 3] Post-SAM3D mesh dedup: {format_mesh_dedup_summary(mesh_dedup_report)}")

    structure_generated, structure_masks, structure_optimal_ids, structure_mesh_report = \
        deduplicate_structure_assets(
            structure_generated, structure_masks, structure_optimal_ids,
            enabled=not args.disable_mesh_dedup, wall_height=wall_height, wall_segments=wall_segments,
        )
    structure_dedup_report['post_sam3d_mesh'] = structure_mesh_report
    print(
        f"[Stage 3] Structure mesh dedup: "
        f"{format_mesh_dedup_summary(structure_mesh_report)}"
    )

    if args.disable_replacement:
        review_report = write_disabled_review(args.output_path)
    else:
        try:
            review_runner = make_runner(
                args.agent_backend, codex_bin=args.codex_bin,
                dsh_bin=args.dsh_bin,
                permission_mode=args.dsh_permission_mode,
                reasoning_effort=args.dsh_review_reasoning_effort,
                timeout=args.replacement_timeout,
                extra_add_dirs=(os.path.join(
                    args.output_path, 'instance_review', 'evidence'
                ),),
            )
            (
                all_instances,
                deduplicated_all_masks,
                all_optimal_frame_ids,
                structure_generated,
                structure_masks,
                structure_optimal_ids,
                review_report,
            ) = run_instance_review(
                all_instances,
                deduplicated_all_masks,
                all_optimal_frame_ids,
                structure_generated,
                structure_masks,
                structure_optimal_ids,
                vggt_prediction_results,
                args.output_path,
                review_runner,
                max_attempts=args.replacement_max_attempts,
            )
        except Exception as error:
            review_root = os.path.join(args.output_path, 'instance_review')
            os.makedirs(review_root, exist_ok=True)
            review_report = {
                'enabled': True,
                'status': 'failed',
                'ok': False,
                'error': repr(error),
                'validation_errors': [repr(error)],
                'summary': {'total': 0, 'accepted': 0, 'rejected': 0,
                            'uncertain': 0, 'kept': 0},
                'instances': {},
                'removed_instance_ids': [],
                'kept_id_mapping': {'furniture': {}, 'structure': {}},
            }
            with open(os.path.join(review_root, 'review_report.json'), 'w') as file:
                json.dump(review_report, file, indent=2)
            print(f"[Instance review] failed safely; all candidates retained: {error}")
    structure_report['instance_review_status'] = review_report['status']
    structure_dedup_report['post_instance_review_counts'] = {
        category: len(items) for category, items in structure_generated.items()
    }

    # Stage 3.5: replace only reviewed SAM3D meshes with procedural sand3d models.
    replacement_config = ReplacementConfig(
        enabled=not args.disable_replacement,
        image_workers=args.replacement_workers,
        model_workers=args.replacement_workers,
        timeout=args.replacement_timeout,
        model_timeout=args.replacement_model_timeout,
        max_attempts=args.replacement_max_attempts,
        bbox_tolerance=args.replacement_bbox_tolerance,
        agent_backend=args.agent_backend,
        codex_bin=args.codex_bin,
        dsh_bin=args.dsh_bin,
        dsh_permission_mode=args.dsh_permission_mode,
        dsh_reasoning_effort=args.dsh_reasoning_effort,
        sand3d_root=args.sand3d_root,
        image_size=args.image_size,
        image_watermark=args.image_watermark,
        device=device,
    )
    if args.disable_replacement:
        replacement_manifest = {'enabled': False, 'instances': {}}
        os.makedirs(os.path.join(args.output_path, 'replacements'), exist_ok=True)
        with open(os.path.join(args.output_path, 'replacements', 'replacement_manifest.json'), 'w') as file:
            json.dump(replacement_manifest, file, indent=2)
    else:
        all_instances, replacement_manifest = run_stage35_replacement(
            all_instances,
            deduplicated_all_masks,
            all_optimal_frame_ids,
            vggt_prediction_results,
            args.output_path,
            replacement_config,
            device=device,
            fitted_room_views=fitted_room_views,
        )
    print(f"[Stage 3.5] replacement summary: {replacement_manifest.get('summary')}")

    # Stage 4: Iterative Visual-Spatial Alignment
    alignment_instances = dict(all_instances)
    alignment_instances.update(structure_generated)
    alignment_optimal_ids = dict(all_optimal_frame_ids)
    alignment_optimal_ids.update(structure_optimal_ids)
    alignment_masks = dict(deduplicated_all_masks)
    alignment_masks.update(structure_masks)
    aligned_instances = align_all_instances(
        alignment_instances,
        alignment_optimal_ids,
        alignment_masks,
        vggt_prediction_results['colors'],
        vggt_prediction_results['world_points'],
        vggt_prediction_results['world_points_conf'],
        vggt_prediction_results['intrinsics'],
        vggt_prediction_results['extrinsics'],
        args.output_path,
        view_radius=args.alignment_radius,
        max_iterations=args.alignment_iterations,
        device=device,
        rotation_mode=args.alignment_rotation_mode,
    )
    all_instances = aligned_instances
    structure_generated = {
        category: all_instances.pop(category, []) for category in STRUCTURE_CATEGORIES
    }
    structure_instances, rejected_structure_poses = constrain_structure_assets(
        structure_generated, wall_height, wall_segments
    )
    structure_report['method'] = 'sam3d_complete_mesh_with_wall_constraints'
    structure_report['wall_height'] = wall_height
    structure_report['room_bounds'] = [floor_lo.tolist(), floor_hi.tolist()]
    structure_report['room_height_source'] = room_height_report['source']
    structure_report['rejected_sam3d_poses'] = rejected_structure_poses
    structure_dedup_report['instances_after'] = {
        category: sum(instance['category'] == category for instance in structure_instances)
        for category in STRUCTURE_CATEGORIES
    }
    structure_dedup_report['source_to_structure'] = {
        source: instance['structure_id']
        for instance in structure_instances
        for source in instance['source_track_ids']
    }

    # Room geometry was frozen before SAM3D; never recompute it from furniture.
    # The same frozen bounds drive Stage 5 snapping, structures, floor and walls.

    # Stage 5: Semantic-Aware Scene Refinement
    needs_agent_relations = not args.category_path or any(
        relationship in {None, 'supported_by_other_objects', 'attached_to_other_objects'}
        for relationship in categories_and_relations.values()
    )
    relation_client = make_json_client(
        args.agent_backend, os.path.join(args.output_path, 'agent_calls'), codex_bin=args.codex_bin,
    ) if needs_agent_relations else None
    instance_relationships = infer_instance_relationships(
        deduplicated_all_masks,
        all_optimal_frame_ids,
        categories_and_relations,
        vggt_prediction_results['colors'],
        relation_client,
        args.output_path,
        replacement_assets=replacement_manifest.get('instances'),
    )
    # Candidate walls are retained for future use (for example, room-layout
    # validation), but Stage 5 now snaps to the final floor-perimeter walls.
    walls_info = get_walls_info(vggt_prediction_results['world_points'], wall_masks)
    print(f"[Stage 5] Retained {len(walls_info)} candidate wall planes for future use; wall snapping uses the floor perimeter.")
    with open(os.path.join(args.output_path, 'wall_candidates.json'), 'w') as file:
        json.dump({
            'note': 'Candidate wall planes retained for future use; Stage 5 snaps to the floor perimeter.',
            'candidates': walls_info,
        }, file, indent=2)
    instance_lookup = {}
    for category, category_instances in all_instances.items():
        for instance_index, instance_info in enumerate(category_instances):
            instance_id = make_instance_id(category, instance_index)
            instance_lookup[instance_id] = instance_info

    for category, category_instances in all_instances.items():
        for instance_index, (optimal_frame_id, instance_info) in enumerate(zip(all_optimal_frame_ids[category], category_instances)):
            instance_id = make_instance_id(category, instance_index)
            relationship_info = instance_relationships[instance_id]
            relationship = relationship_info['relationship']
            print(f"Refining {instance_id} with relationship: {relationship_info}")
            extrinsic = vggt_prediction_results['extrinsics'][optimal_frame_id]
            camera_pos = - extrinsic[:3,:3].T @ extrinsic[:3,3]
            if relationship == "supported_by_floor":
                instance_info = refine_supported_by_floor_object(instance_info)
            elif relationship == "embedded_in_wall":
                instance_info = refine_embedded_in_wall_object(
                    instance_info,
                    (floor_lo, floor_hi),
                    camera_pos=camera_pos,
                    wall_segments=wall_segments,
                )
            elif relationship == "attached_to_wall":
                instance_info = refine_attached_to_wall_object(
                    instance_info,
                    (floor_lo, floor_hi),
                    camera_pos=camera_pos,
                    wall_segments=wall_segments,
                )
            else:
                # Object-supported targets, ceiling-hung objects and ambiguous
                # relationships still obey gravity; their position is corrected
                # later (support graph / no-op) without touching rotation again.
                instance_info = upright_instance(instance_info)
            instance_info['refinement'] = relationship_info

    # Stage 5 phase B: object support in topological order, using the actual
    # named surface of the supporting object when one is available.
    instance_ids = list(instance_lookup)
    support_edges, support_of, support_confidence = build_support_edges(instance_relationships)
    order, broken_edges, effective_support_of = topological_order(
        instance_ids, support_of, support_confidence
    )
    print(
        f"[Stage 5] Object support graph: {len(support_edges)} supports, "
        f"{len(order)} instances, {len(broken_edges)} broken cycle edge(s)"
    )
    support_assignments = {}
    if effective_support_of and args.support_surface_backend == 'dsh':
        support_dsh_runner = make_runner(
            args.agent_backend, codex_bin=args.codex_bin,
            dsh_bin=args.dsh_bin,
            permission_mode=args.dsh_permission_mode,
            reasoning_effort=args.dsh_support_reasoning_effort,
            timeout=args.replacement_timeout,
        )
        support_assignments = run_dsh_surface_assignment(
            all_instances,
            instance_relationships,
            all_optimal_frame_ids,
            args.output_path,
            support_dsh_runner,
        )
    support_placements = {}
    for instance_id in order:
        support_id = effective_support_of.get(instance_id)
        if not support_id:
            continue
        instance_info = instance_lookup[instance_id]
        support_info = instance_lookup[support_id]
        support_surfaces = extract_surfaces(support_info)
        target = bottom_footprint(instance_info)
        candidates = scored_candidates(target, support_surfaces)
        assignment = support_assignments.get(instance_id) or {}
        surface = choose_surface(
            candidates,
            assignment.get('support_surface_id'),
            min_overlap=args.support_min_overlap,
        )
        record = {
            'instance_id': instance_id,
            'support_instance_id': support_id,
            'assigned_surface_id': assignment.get('support_surface_id'),
            'assignment': assignment or None,
            'candidate_count': len(candidates),
            'candidates': candidates[:6],
        }
        if surface is not None:
            record['support_component_id'] = f"{support_id}/{surface['part']}"
            record['relation_type'] = 'supported_by'
        if surface is None:
            previous_bottom = _instance_bottom_z(instance_info)
            refine_supported_by_other_object(instance_info, support_info)
            record.update({
                'method': 'aabb_fallback',
                'previous_bottom_z': previous_bottom,
                'new_bottom_z': _instance_bottom_z(instance_info),
            })
        else:
            agent_label = 'codex' if args.agent_backend == 'codex' else 'dsh'
            selected_by = agent_label if assignment.get('support_surface_id') == surface['id'] else 'geometric'
            instance_info, placement = place_on_surface(
                instance_info,
                surface,
                sink=args.support_sink,
                xy_snap=args.support_xy_snap,
                max_xy_shift=args.support_xy_max_shift,
                min_overlap_for_no_snap=args.support_min_overlap_for_no_snap,
            )
            record.update({
                'method': 'surface',
                'selected_by': selected_by,
                'surface': surface,
                'placement': placement,
            })
        instance_info['support_refinement'] = record
        support_placements[instance_id] = record
        print(
            f"[Stage 5] support {instance_id} -> {support_id}: "
            f"{record['method']} "
            f"{(record.get('surface') or {}).get('id', '')} "
            f"bottom {record.get('placement', {}).get('new_bottom_z', record.get('new_bottom_z'))}"
        )
    for broken in broken_edges:
        support_placements.setdefault(broken['target'], {
            'instance_id': broken['target'],
            'support_instance_id': broken['support'],
            'method': 'cycle_fallback',
            'reason': 'support cycle broken; object left at its floor/wall-refined pose',
            'confidence': broken['confidence'],
        })
    with open(os.path.join(args.output_path, 'support_graph.json'), 'w') as file:
        json.dump({
            'edges': support_edges,
            'order': order,
            'broken_edges': broken_edges,
            'effective_support_of': effective_support_of,
        }, file, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output_path, 'support_placements.json'), 'w') as file:
        json.dump(support_placements, file, indent=2, ensure_ascii=False)
    # Final orientation diagnostics: every instance now has its local +Y
    # aligned to world +Z (floor/object/ceiling) or to the wall basis, except
    # where a degenerate pose left it unchanged.  The metrics make the Stage 5
    # orientation behaviour auditable without reloading the scene.
    orientation_metrics = {}
    for instance_id, instance_info in instance_lookup.items():
        metrics = instance_orientation_metrics(instance_info)
        relationship = instance_relationships.get(instance_id) or {}
        metrics['relationship'] = relationship.get('relationship')
        metrics['support_instance_id'] = relationship.get('support_instance_id')
        metrics['bottom_z_m'] = round(_instance_bottom_z(instance_info), 6)
        placement = support_placements.get(instance_id) or {}
        surface = placement.get('surface') or {}
        if surface.get('normal') is not None:
            normal = np.asarray(surface['normal'], dtype=np.float64)
            normal_length = float(np.linalg.norm(normal))
            if normal_length > 1e-9:
                metrics['support_surface_normal_tilt_deg'] = round(
                    float(np.degrees(np.arccos(np.clip(normal[2] / normal_length, -1.0, 1.0)))), 4
                )
        orientation_metrics[instance_id] = metrics
    tilt_values = [float(metrics['up_tilt_deg']) for metrics in orientation_metrics.values()]
    orientation_summary = {
        'instances': len(orientation_metrics),
        'max_up_tilt_deg': round(max(tilt_values), 4) if tilt_values else None,
        'instances_over_2deg': sorted(
            instance_id for instance_id, metrics in orientation_metrics.items()
            if float(metrics['up_tilt_deg']) > 2.0
        ),
        'instances_over_5deg': sorted(
            instance_id for instance_id, metrics in orientation_metrics.items()
            if float(metrics['up_tilt_deg']) > 5.0
        ),
        'by_relationship': {},
    }
    for relationship_name in sorted({
        metrics['relationship'] for metrics in orientation_metrics.values()
        if metrics['relationship']
    }):
        values = [
            float(metrics['up_tilt_deg']) for metrics in orientation_metrics.values()
            if metrics['relationship'] == relationship_name
        ]
        orientation_summary['by_relationship'][relationship_name] = {
            'count': len(values),
            'max_up_tilt_deg': round(max(values), 4),
            'mean_up_tilt_deg': round(float(np.mean(values)), 4),
        }
    with open(os.path.join(args.output_path, 'orientation_metrics.json'), 'w') as file:
        json.dump({'summary': orientation_summary, 'instances': orientation_metrics},
                  file, indent=2, ensure_ascii=False)
    print(f"[Stage 5] orientation summary: {orientation_summary}")

    for instance_id, record in support_placements.items():
        if instance_id in instance_relationships:
            surface = record.get('surface') or {}
            instance_relationships[instance_id]['support_surface_id'] = (
                surface.get('id') or record.get('assigned_surface_id')
            )
            instance_relationships[instance_id]['support_surface_part'] = surface.get('part')
            instance_relationships[instance_id]['support_component_id'] = record.get('support_component_id')
            instance_relationships[instance_id]['support_placement_method'] = record.get('method')
            instance_relationships[instance_id]['support_new_bottom_z'] = (
                record.get('placement', {}).get('new_bottom_z', record.get('new_bottom_z'))
            )
    for instance_id, metrics in orientation_metrics.items():
        if instance_id in instance_relationships:
            instance_relationships[instance_id]['final_up_tilt_deg'] = metrics['up_tilt_deg']
            instance_relationships[instance_id]['final_forward_elevation_deg'] = metrics['forward_elevation_deg']
            instance_relationships[instance_id]['orientation_refinement'] = metrics.get('orientation_refinement')
            if wall_segments is not None and metrics['relationship'] in {'attached_to_wall', 'embedded_in_wall'}:
                orientation = metrics.get('orientation_refinement') or {}
                if orientation.get('wall_id') and not orientation.get('wall_snap_skipped'):
                    instance_relationships[instance_id]['wall_id'] = orientation['wall_id']
                else:
                    instance_relationships[instance_id]['wall_binding_status'] = 'unresolved'
    with open(os.path.join(args.output_path, 'instance_relationships.json'), 'w') as file:
        json.dump(instance_relationships, file, indent=2, ensure_ascii=False)

    # save the final results (one explicit object root and one geometry per named part)
    scene = trimesh.Scene()
    for category, category_instances in all_instances.items():
        for i, instance_info in enumerate(category_instances):
            instance_id = make_instance_id(category, i)
            root = object_root_name(instance_id)
            scene.graph.update(frame_from='world', frame_to=root, matrix=np.eye(4))
            transform = np.asarray(instance_info['T'], dtype=np.float64)
            parts = instance_info.get('parts')
            if parts:
                for part_index, part in enumerate(parts):
                    mesh = part['mesh'].copy()
                    part_name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(part['name']))
                    node_name = f"{category}_{i}_p{part_index}_{part_name}"
                    scene.add_geometry(
                        mesh, geom_name=node_name, node_name=node_name,
                        parent_node_name=root, transform=transform,
                    )
            else:
                scene.add_geometry(
                    instance_info['original_mesh'].copy(), geom_name=f"{category}_{i}",
                    node_name=f"{category}_{i}", parent_node_name=root, transform=transform,
                )
    base_scene_bounds = scene.bounds.copy()
    structure_parts_by_id = {}
    structure_openings = []
    structure_manifest = {'enabled': False, 'instances': {}}
    if room_structures_enabled:
        if structure_instances:
            try:
                structure_parts_by_id, structure_manifest = run_structure_replacements(
                    structure_instances,
                    vggt_prediction_results,
                    args.output_path,
                    replacement_config,
                    door_depth=args.door_depth,
                    window_depth=args.window_depth,
                    fitted_room_views=fitted_room_views,
                )
                structure_openings = [instance['opening'] for instance in structure_instances]
                structure_report['asset_summary'] = structure_manifest.get('summary')
            except Exception as error:
                structure_parts_by_id = {}
                structure_openings = []
                structure_manifest = {
                    'enabled': True,
                    'instances': {},
                    'error': repr(error),
                    'summary': {'total': len(structure_instances), 'replaced': 0, 'fallback': 0},
                }
                structure_report['asset_error'] = repr(error)
                os.makedirs(os.path.join(args.output_path, 'structures'), exist_ok=True)
                with open(os.path.join(args.output_path, 'structures', 'structure_manifest.json'), 'w') as file:
                    json.dump(structure_manifest, file, indent=2)
        else:
            _, structure_manifest = run_structure_replacements(
                [], vggt_prediction_results, args.output_path, replacement_config,
                door_depth=args.door_depth, window_depth=args.window_depth,
            )
        structure_report['instances'] = [
            public_structure_record(instance) for instance in structure_instances
        ]
        save_room_structure_reports(args.output_path, structure_report, structure_dedup_report)
        if 'room_bounds' in structure_report:
            render_room_structures_preview(
                structure_report, os.path.join(args.output_path, 'room_structures_preview.png')
            )
        print(
            f"[Room structures] {len(structure_instances)} unique instances; "
            f"asset summary={structure_manifest.get('summary')}; "
            f"openings={len(structure_openings)}",
            flush=True,
        )
    if args.floor_material:
        shell, floor_info, wall_material_info = _build_room_shell(
            args, vggt_prediction_results['point_cloud_data'], base_scene_bounds, floor_points,
            (floor_lo, floor_hi), room_layout if wall_segments is not None else None,
            wall_height, room_height_report['source'], structure_openings,
        )
        for name, mesh in shell.items():
            scene.add_geometry(mesh, geom_name=name, node_name=name)
        floor_info['exported_coordinate_system'] = 'glb_y_up'
        with open(os.path.join(args.output_path, 'floor_material.json'), 'w') as file:
            json.dump(floor_info, file, indent=2)
        print(f"Added textured floor: {floor_info}")
    if args.wall_material:
        wall_material_info['exported_coordinate_system'] = 'glb_y_up'
        with open(os.path.join(args.output_path, 'wall_material.json'), 'w') as file:
            json.dump(wall_material_info, file, indent=2)
        print(f"Added {wall_material_info['wall_mesh_count']} textured wall pieces using {args.wall_material}")
    for structure_id, parts in structure_parts_by_id.items():
        entry = structure_manifest['instances'][structure_id]
        root = object_root_name(structure_id)
        scene.graph.update(frame_from='world', frame_to=root, matrix=np.eye(4))
        for part_index, part in enumerate(parts):
            part_name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(part['name']))
            node_name = f"{entry['node_prefix']}_p{part_index}_{part_name}"
            scene.add_geometry(
                part['mesh'], geom_name=node_name, node_name=node_name, parent_node_name=root,
            )
    # z-up to y-up
    scene.apply_transform(np.array([[1, 0, 0, 0],[0, 0, 1, 0],[0, -1, 0, 0],[0, 0, 0, 1]]))
    final_glb = os.path.join(args.output_path, "final_scene.glb")
    scene.export(final_glb)
    if shell_fit is not None:
        from src.room_material_stage import apply_shell_fit

        apply_shell_fit(final_glb, wall_material_info, shell_fit)
    if args.metric_scale:
        report = _calibrate_for_pipeline(args)
        if report.get("status") != "applied":
            raise RuntimeError(
                "MoGe-3 metric calibration did not pass geometric quality checks; "
                "the unscaled scene is retained. See metric_scale/metric_scale_report.json"
            )
        from src.scene_agent.revisions import SceneRevisionStore
        SceneRevisionStore(args.output_path).initialize()
    from src.scene_agent.state import build_scene_state, read_json, write_json_atomic
    from src.scene_structure_graph import build_scene_structure_graph, write_scene_structure_graph
    state_path = os.path.join(args.output_path, "scene_state.json")
    existing_state = read_json(state_path)
    scene_state = (
        existing_state if args.metric_scale and existing_state is not None
        else build_scene_state(args.output_path)
    )
    scene_state["scene_structure_graph"] = build_scene_structure_graph(scene_state)
    graph_path = write_scene_structure_graph(args.output_path, scene_state["scene_structure_graph"])
    if args.metric_scale and existing_state is not None:
        write_json_atomic(state_path, scene_state)
    print(f"[Scene graph] {scene_state['scene_structure_graph']['summary']}; wrote {graph_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vid2Scene pipeline")
    parser.add_argument("--input_video", type=str, default='./assets/example/hallway.mp4', help="Path to input video file or directory of images")
    parser.add_argument("--output_path", type=str, default='./outputs/hallway', help="Directory to save output results")
    parser.add_argument("--category_path", type=str, default=None, help="Optional JSON override for categories and relationships. Omit to discover categories with the selected agent backend.")
    parser.add_argument("--discovery_frames", type=int, default=20, help="Number of spatially distributed frames for category discovery")
    parser.add_argument("--alignment_radius", type=int, default=2, help="Temporal radius of views used for visual-spatial alignment")
    parser.add_argument("--alignment_iterations", type=int, default=3, help="Maximum render-match-optimize iterations per instance")
    parser.add_argument("--alignment_rotation_mode", type=str, default="yaw", choices=["yaw", "full"], help="Stage 4 Umeyama rotation constraint: yaw only (around world +Z) or full rotation")
    parser.add_argument("--disable_mesh_dedup", action="store_true", help="Keep same-category duplicate SAM3D instances instead of merging them by world-space mesh overlap (post-SAM3D dedup is enabled by default)")
    parser.add_argument("--max_frames", type=int, default=160, help="Maximum number of frames to process from the video")
    parser.add_argument("--floor_material", type=str, default=None, help="Material directory containing Color, NormalGL, Roughness and AmbientOcclusion PNG textures")
    parser.add_argument("--floor_tile_size", type=float, default=1.0, help="Physical size of one floor texture tile in meters")
    parser.add_argument("--floor_margin", type=float, default=0.08, help="Floor footprint margin beyond reconstructed bounds in meters")
    parser.add_argument("--floor_thickness", type=float, default=0.03, help="Floor slab thickness in meters")
    parser.add_argument("--wall_material", type=str, default=None, help="Material directory containing Color, NormalGL and Roughness PNG textures; AO is optional")
    parser.add_argument("--wall_tile_size", type=float, default=1.0, help="Physical size of one wall texture tile in meters")
    parser.add_argument("--wall_thickness", type=float, default=0.025, help="Wall slab thickness in meters")
    parser.add_argument("--default_room_height", type=float, default=2.8, help="Room height used only when no consistent ceiling estimate is available")
    parser.add_argument("--metric_scale", action="store_true", help="Apply opt-in MoGe-3 metric calibration after exporting the final scene")
    parser.add_argument("--room_material_fit", metavar="OPTIONS_JSON",
                        help="Fit the provisional shell before SAM3D using a JSON list of offline fitter options")
    parser.add_argument("--moge_checkpoint", default="./models/MoGe3/moge-3-vitg/model.pt", help="Local MoGe-3 ViTG model.pt used by --metric_scale")
    parser.add_argument("--moge_python", default="./MoGe/.venv/bin/python", help="Python executable in the isolated MoGe environment")
    parser.add_argument("--metric_scale_candidates", type=int, default=3, help="Maximum shortlisted frames to infer before choosing the best geometric fit")
    parser.add_argument("--metric_scale_resolution_level", type=int, default=9, choices=range(10), help="MoGe-3 resolution level (0-9)")
    parser.add_argument("--metric_scale_num_tokens", type=int, default=None, help="Optional explicit MoGe-3 token count; overrides resolution level")
    parser.add_argument("--disable_room_structures", action="store_true", help="Skip closed door/window localization, procedural assets and wall openings")
    parser.add_argument("--door_depth", type=float, default=0.08, help="Fallback door depth when the SAM3D mesh has a degenerate depth")
    parser.add_argument("--window_depth", type=float, default=0.06, help="Fallback window depth when the SAM3D mesh has a degenerate depth")
    parser.add_argument("--room_bounds_mode", type=str, default="hybrid", choices=["hybrid", "floor_footprint"], help="Room AABB bounds source: hybrid (SAM wall planes, per-side floor-footprint fallback) or legacy floor footprint")
    parser.add_argument("--room_layout_mode", "--room-layout-mode", default="wall_step", choices=("rectangular", "wall_step"), help="Room shell shape. Fit supported orthogonal wall and corner changes by default.")
    # Stage 3.5 procedural replacement (Seedream front views and agent-driven sand3d modeling).
    parser.add_argument("--disable_replacement", action="store_true", help="Keep SAM3D meshes and skip Stage 3.5 replacement")
    parser.add_argument("--replacement_workers", type=int, default=3, help="Parallel image-generation and modeling jobs")
    parser.add_argument("--replacement_timeout", type=int, default=1200, help="Timeout in seconds for instance review and Stage 5 surface selection jobs")
    parser.add_argument("--replacement_model_timeout", type=int, default=1320, help="Timeout in seconds for one candidate-selecting sand3d modeling job (default 22 minutes)")
    parser.add_argument("--replacement_max_attempts", type=int, default=3, help="Maximum modeling attempts per instance. DSH lowers reasoning effort on timeout, while Codex keeps xhigh.")
    parser.add_argument("--replacement_bbox_tolerance", type=float, default=0.10, help="Relative per-axis tolerance for accepting a replacement GLB")
    parser.add_argument("--image_size", type=str, default="2K", help="Seedream output size parameter")
    parser.add_argument("--image_watermark", action="store_true", help="Request a watermark on generated front views (off by default)")
    parser.add_argument("--sand3d_root", type=str, default="/mnt/d/sand3d", help="sand3d checkout containing the s3d launcher")
    parser.add_argument("--dsh_bin", type=str, default="dsh", help="DeepSeek Harness executable")
    parser.add_argument("--dsh_permission_mode", type=str, default="workspace-write", choices=["workspace-write", "danger-full-access"], help="Permission preset for DSH headless jobs")
    parser.add_argument("--dsh_reasoning_effort", type=str, default="max", choices=["off", "low", "high", "max"], help="DSH reasoning effort for modeling jobs (max by default)")
    parser.add_argument("--dsh_review_reasoning_effort", type=str, default="high", choices=["off", "low", "high", "max"], help="DSH reasoning effort for the unified post-SAM3D instance review")
    parser.add_argument("--dsh_support_reasoning_effort", type=str, default="low", choices=["off", "low", "high", "max"], help="DSH reasoning effort for Stage 5 surface selection")
    parser.add_argument("--support_surface_backend", type=str, default="dsh", choices=["dsh", "geometric"], help="Stage 5 surface selection mode. The dsh option uses the selected agent backend.")
    parser.add_argument("--support_sink", type=float, default=0.0, help="Optional downward offset when placing an object on a soft surface (meters)")
    parser.add_argument("--support_xy_snap", action=argparse.BooleanOptionalAction, default=True, help="Allow a bounded XY snap when the reconstructed target sits just off its support")
    parser.add_argument("--support_xy_max_shift", type=float, default=0.30, help="Maximum XY snap distance in meters")
    parser.add_argument("--support_min_overlap", type=float, default=0.05, help="Minimum target-footprint overlap ratio for accepting a surface candidate")
    parser.add_argument("--support_min_overlap_for_no_snap", type=float, default=0.5, help="Below this overlap ratio the optional XY snap is applied")
    add_backend_arguments(parser)
    args = parser.parse_args()

    if not os.path.exists(args.input_video):
        raise FileNotFoundError(f"Input video or image directory not found: {args.input_video}")
    if args.wall_material and not args.floor_material:
        parser.error('--wall_material requires --floor_material so the walls follow the floor perimeter')
    if args.floor_material and not os.path.isdir(args.floor_material):
        raise NotADirectoryError(f"Floor material directory not found: {args.floor_material}")
    if args.wall_material and not os.path.isdir(args.wall_material):
        raise NotADirectoryError(f"Wall material directory not found: {args.wall_material}")
    if args.room_material_fit and not (args.metric_scale and args.wall_material):
        parser.error('--room_material_fit requires --metric_scale and a floor/wall shell')
    if args.room_material_fit and not os.path.isfile(args.room_material_fit):
        parser.error(f'Room material options file not found: {args.room_material_fit}')
    if args.door_depth <= 0 or args.window_depth <= 0:
        parser.error('--door_depth and --window_depth must be positive')
    if args.metric_scale:
        if args.metric_scale_candidates < 1:
            parser.error('--metric_scale_candidates must be positive')
        if not os.path.isfile(args.moge_checkpoint):
            parser.error(f'MoGe-3 checkpoint not found: {args.moge_checkpoint}')
        if not os.path.isfile(args.moge_python):
            parser.error(f'Isolated MoGe Python not found: {args.moge_python}')
    if not args.disable_replacement:
        from dotenv import load_dotenv
        load_dotenv()
        if not os.environ.get("ARK_API_KEY"):
            parser.error("ARK_API_KEY is required for Stage 3.5 replacement; set it in .env or pass --disable_replacement")
        if not os.path.isfile(os.path.join(args.sand3d_root, "s3d")):
            parser.error(f"sand3d launcher not found under --sand3d_root: {args.sand3d_root}")
    os.makedirs(args.output_path, exist_ok=True)
    main(args)
