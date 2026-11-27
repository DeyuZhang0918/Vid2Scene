import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from pytorch3d.renderer import (
    MeshRasterizer,
    PerspectiveCameras,
    RasterizationSettings,
    TexturesVertex,
)
from pytorch3d.renderer.mesh.utils import interpolate_face_attributes
from pytorch3d.structures import Meshes

from src.models import unload_model
from src.relation_utils import make_instance_id


DEFAULT_MAST3R_CHECKPOINT = "./models/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"


@torch.autocast(device_type="cuda", enabled=False)
def render_object(
    mesh,
    transform,
    extrinsic,
    intrinsic,
    image_size,
    device="cuda",
    raster_bin_size=0,
    lighting=False,
):
    vertices = trimesh.transformations.transform_points(np.asarray(mesh.vertices), transform)
    faces = np.asarray(mesh.faces)
    image_height, image_width = image_size
    rotation_cv = extrinsic[:3, :3]
    translation_cv = extrinsic[:3, 3]
    opencv_to_pytorch3d = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    rotation = rotation_cv.T @ opencv_to_pytorch3d
    translation = opencv_to_pytorch3d @ translation_cv
    cameras = PerspectiveCameras(
        focal_length=((float(intrinsic[0, 0]), float(intrinsic[1, 1])),),
        principal_point=((float(intrinsic[0, 2]), float(intrinsic[1, 2])),),
        image_size=((image_height, image_width),),
        in_ndc=False,
        R=torch.from_numpy(rotation[None]).float().to(device),
        T=torch.from_numpy(translation[None]).float().to(device),
        device=device,
    )
    material = getattr(mesh.visual, 'material', None)
    texture_image = getattr(material, 'baseColorTexture', None)
    if texture_image is not None and len(mesh.visual.uv) == len(vertices):
        texture_array = np.asarray(texture_image.convert('RGB'), dtype=np.float32) / 255.0
        texture_map = torch.from_numpy(texture_array.copy()).float().to(device)
        face_uvs = torch.from_numpy(np.asarray(mesh.visual.uv)[faces]).float().to(device)
        textures = None
    else:
        vertex_colors = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float32)
        if vertex_colors.max() > 1.0:
            vertex_colors /= 255.0
        textures = TexturesVertex(verts_features=torch.from_numpy(vertex_colors[None]).to(device))
    meshes = Meshes(
        verts=[torch.from_numpy(vertices).float().to(device)],
        faces=[torch.from_numpy(faces).long().to(device)],
        textures=textures,
    )
    rasterizer = MeshRasterizer(
        cameras=cameras,
        raster_settings=RasterizationSettings(
            image_size=(image_height, image_width),
            blur_radius=0.0,
            faces_per_pixel=1,
            cull_backfaces=False,
            bin_size=raster_bin_size,
            perspective_correct=True,
        ),
    )
    fragments = rasterizer(meshes)
    face_ids = fragments.pix_to_face[0, ..., 0]
    depths = fragments.zbuf[0, ..., 0]
    mask = (face_ids >= 0) & (depths > 0) & torch.isfinite(depths)
    if texture_image is not None and textures is None:
        pixel_uvs = interpolate_face_attributes(
            fragments.pix_to_face, fragments.bary_coords, face_uvs
        )[0, ..., 0, :]
        pixel_uvs = torch.frac(pixel_uvs)
        grid = pixel_uvs * pixel_uvs.new_tensor([2.0, -2.0]) + pixel_uvs.new_tensor([-1.0, 1.0])
        colors = F.grid_sample(
            texture_map.permute(2, 0, 1)[None],
            grid[None],
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        )[0].permute(1, 2, 0).clamp(0, 1)
    else:
        colors = textures.sample_textures(fragments, faces_packed=meshes.faces_packed())[0, ..., 0, :].clamp(0, 1)
    if lighting:
        light_direction = torch.tensor([-0.3, -0.4, 0.8660254], device=device)
        face_normals = meshes.verts_normals_packed()[meshes.faces_packed()]
        normals = interpolate_face_attributes(
            fragments.pix_to_face, fragments.bary_coords, face_normals
        )[0, ..., 0, :]
        normals = F.normalize(normals, dim=-1)
        diffuse = (normals * light_direction).sum(dim=-1, keepdim=True).abs().clamp(0, 1)
        colors = colors * (0.65 + 0.35 * diffuse)
    colors = colors * mask[..., None] + 0.5 * (~mask[..., None])
    image = (colors * 255).byte().cpu().numpy()
    return {
        "image": image,
        "depth": depths.float().cpu().numpy(),
        "mask": mask.cpu().numpy(),
    }


def render_scene(scene, extrinsic, intrinsic, image_size, device="cuda", lighting=False):
    """Depth-composite scene geometries while preserving their individual textures."""
    best_depth = np.full(image_size, np.inf, dtype=np.float32)
    image = np.full((*image_size, 3), 128, dtype=np.uint8)
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        mesh = scene.geometry[geometry_name]
        rendered = render_object(
            mesh,
            transform,
            extrinsic,
            intrinsic,
            image_size,
            device=device,
            raster_bin_size=0,
            lighting=lighting,
        )
        visible = rendered['mask'] & (rendered['depth'] < best_depth)
        best_depth[visible] = rendered['depth'][visible]
        image[visible] = rendered['image'][visible]
    best_depth[~np.isfinite(best_depth)] = -1.0
    return {
        'image': image,
        'depth': best_depth,
        'mask': best_depth > 0,
    }


def _prepare_mast3r_image(image, size=512):
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB").convert("RGB")
    original_width, original_height = pil_image.size
    scale = size / max(original_width, original_height)
    resized_size = (
        max(1, int(round(original_width * scale))),
        max(1, int(round(original_height * scale))),
    )
    interpolation = Image.LANCZOS if scale < 1 else Image.BICUBIC
    pil_image = pil_image.resize(resized_size, interpolation)
    width, height = pil_image.size
    center_x, center_y = width // 2, height // 2
    half_width = ((2 * center_x) // 16) * 8
    half_height = ((2 * center_y) // 16) * 8
    if width == height:
        half_height = int(3 * half_width / 4)
    left, top = center_x - half_width, center_y - half_height
    pil_image = pil_image.crop((left, top, center_x + half_width, center_y + half_height))
    array = np.asarray(pil_image).astype(np.float32) / 255.0
    tensor = torch.from_numpy((array - 0.5) / 0.5).permute(2, 0, 1)[None]
    view = {
        "img": tensor,
        "true_shape": np.int32([pil_image.size[::-1]]),
        "idx": 0,
        "instance": "0",
    }
    metadata = {"scale": scale, "offset": np.array([left, top], dtype=np.float32)}
    return view, metadata


def _restore_image_coordinates(points, metadata, width, height):
    restored = (points.astype(np.float32) + metadata["offset"]) / metadata["scale"]
    restored = np.rint(restored).astype(np.int32)
    restored[:, 0] = np.clip(restored[:, 0], 0, width - 1)
    restored[:, 1] = np.clip(restored[:, 1], 0, height - 1)
    return restored


class Mast3rMatcher:
    def __init__(self, checkpoint_path=DEFAULT_MAST3R_CHECKPOINT, device="cuda"):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"MASt3R checkpoint not found: {checkpoint_path}")
        repository_root = Path(__file__).resolve().parents[1]
        mast3r_root = str(repository_root / "mast3r")
        if mast3r_root not in sys.path:
            sys.path.insert(0, mast3r_root)
        from mast3r.model import AsymmetricMASt3R

        self.device = device
        self.model = AsymmetricMASt3R.from_pretrained(checkpoint_path).to(device).eval()

    @torch.autocast(device_type="cuda", enabled=False)
    def match(self, real_image, rendered_image, min_confidence=0.1, subsample=8):
        import mast3r.utils.path_to_dust3r  # noqa: F401
        from dust3r.inference import inference
        from mast3r.fast_nn import fast_reciprocal_NNs

        real_view, real_metadata = _prepare_mast3r_image(real_image)
        rendered_view, rendered_metadata = _prepare_mast3r_image(rendered_image)
        output = inference(
            [(real_view, rendered_view)],
            self.model,
            self.device,
            batch_size=1,
            verbose=False,
        )
        view1, pred1 = output["view1"], output["pred1"]
        view2, pred2 = output["view2"], output["pred2"]
        desc1 = pred1["desc"].squeeze(0).detach()
        desc2 = pred2["desc"].squeeze(0).detach()
        real_points, rendered_points = fast_reciprocal_NNs(
            desc1,
            desc2,
            subsample_or_initxy1=subsample,
            device=self.device,
            dist="dot",
            block_size=2 ** 13,
        )
        if len(real_points) == 0:
            height, width = real_image.shape[:2]
            return (
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 2), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
            )
        real_height, real_width = view1["true_shape"][0]
        rendered_height, rendered_width = view2["true_shape"][0]
        valid = (
            (real_points[:, 0] >= 3)
            & (real_points[:, 0] < int(real_width) - 3)
            & (real_points[:, 1] >= 3)
            & (real_points[:, 1] < int(real_height) - 3)
            & (rendered_points[:, 0] >= 3)
            & (rendered_points[:, 0] < int(rendered_width) - 3)
            & (rendered_points[:, 1] >= 3)
            & (rendered_points[:, 1] < int(rendered_height) - 3)
        )
        confidences = np.minimum(
            pred1["desc_conf"].squeeze(0).detach().cpu().numpy()[real_points[:, 1], real_points[:, 0]],
            pred2["desc_conf"].squeeze(0).detach().cpu().numpy()[rendered_points[:, 1], rendered_points[:, 0]],
        )
        valid &= confidences >= min_confidence
        real_points = real_points[valid]
        rendered_points = rendered_points[valid]
        confidences = confidences[valid]
        original_height, original_width = real_image.shape[:2]
        real_points = _restore_image_coordinates(real_points, real_metadata, original_width, original_height)
        rendered_points = _restore_image_coordinates(rendered_points, rendered_metadata, original_width, original_height)
        return real_points, rendered_points, confidences


def _lift_rendered_points(pixels, depth, intrinsic, extrinsic):
    x = pixels[:, 0].astype(np.float32)
    y = pixels[:, 1].astype(np.float32)
    z = depth[pixels[:, 1], pixels[:, 0]]
    camera_points = np.stack([
        (x - intrinsic[0, 2]) / intrinsic[0, 0] * z,
        (y - intrinsic[1, 2]) / intrinsic[1, 1] * z,
        z,
    ], axis=1)
    return (camera_points - extrinsic[:3, 3]) @ extrinsic[:3, :3]


def _rotation_about_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _yaw_similarity(source, target):
    """Similarity transform constrained to a rotation about the world +Z axis.

    The room-aligned internal frame is Z-up, so a floor-supported object should
    only be corrected around the vertical axis during Stage 4; pitch/roll are
    inherited from the SAM3D pose and are handled later by the semantic Stage 5
    rules.  The optimal yaw only depends on the XY coordinates: maximising
    ``sum(t_xy . R_yaw x_xy)`` gives ``yaw = atan2(cross, dot)``.  The scale and
    translation are then refitted in 3D with that fixed rotation.
    """
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    dot = float(np.sum(target_centered[:, 0] * source_centered[:, 0]
                       + target_centered[:, 1] * source_centered[:, 1]))
    cross = float(np.sum(target_centered[:, 1] * source_centered[:, 0]
                         - target_centered[:, 0] * source_centered[:, 1]))
    if abs(dot) < 1e-12 and abs(cross) < 1e-12:
        raise ValueError("Degenerate source point configuration for a yaw-only fit")
    yaw = float(np.arctan2(cross, dot))
    rotation = _rotation_about_z(yaw)
    rotated = source_centered @ rotation.T
    denominator = float(np.sum(rotated ** 2))
    if denominator < 1e-12:
        raise ValueError("Degenerate source point configuration")
    scale = float(np.sum(target_centered * rotated) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid similarity scale")
    translation = target_mean - scale * rotation @ source_mean
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = translation
    return transform, yaw


def umeyama_similarity(source, target, rotation_mode="full"):
    """Estimate a similarity transform mapping ``source`` to ``target``.

    Args:
        source, target: (N, 3) paired points in the room-aligned world frame.
        rotation_mode: ``"full"`` for the unconstrained Umeyama rotation, or
            ``"yaw"`` to constrain the update to a rotation about world +Z.
    """
    if len(source) < 3 or source.shape != target.shape:
        raise ValueError("Umeyama requires at least three paired source and target points")
    if rotation_mode == "yaw":
        return _yaw_similarity(source, target)[0]
    if rotation_mode != "full":
        raise ValueError(f"Unsupported rotation mode: {rotation_mode}")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_variance = np.sum(source_centered ** 2) / len(source)
    if source_variance < 1e-12:
        raise ValueError("Degenerate source point configuration")
    covariance = target_centered.T @ source_centered / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        correction[-1] = -1
    rotation = u @ np.diag(correction) @ vt
    scale = np.sum(singular_values * correction) / source_variance
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid similarity scale")
    translation = target_mean - scale * rotation @ source_mean
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = translation
    return transform


def robust_umeyama(source, target, rotation_mode="full"):
    """Robust Umeyama; the inlier pass is unconstrained, the refit follows the mode."""
    transform = umeyama_similarity(source, target)
    transformed = source @ transform[:3, :3].T + transform[:3, 3]
    residuals = np.linalg.norm(transformed - target, axis=1)
    threshold = max(float(np.median(residuals) * 2.5), float(np.percentile(residuals, 70)), 1e-5)
    inliers = residuals <= threshold
    if inliers.sum() >= 8 and inliers.sum() < len(source):
        transform = umeyama_similarity(source[inliers], target[inliers], rotation_mode=rotation_mode)
        transformed = source[inliers] @ transform[:3, :3].T + transform[:3, 3]
        residuals = np.linalg.norm(transformed - target[inliers], axis=1)
    else:
        inliers = np.ones(len(source), dtype=bool)
        if rotation_mode != "full":
            transform = umeyama_similarity(source, target, rotation_mode=rotation_mode)
    fit_info = {
        "inlier_count": int(inliers.sum()),
        "median_residual": float(np.median(residuals)),
        "rotation_mode": rotation_mode,
    }
    if rotation_mode == "yaw":
        fit_info["yaw_update_degrees"] = float(
            np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))
        )
    return transform, fit_info


def _mask_iou(first, second):
    union = np.logical_or(first, second).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(first, second).sum() / union)


def _instance_output_directory(output_path, instance_id):
    safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", instance_id)
    directory = os.path.join(output_path, "alignment", safe_id)
    os.makedirs(directory, exist_ok=True)
    return directory


def align_instance(
    instance_info,
    instance_masks,
    optimal_frame_id,
    colors,
    world_points,
    world_points_conf,
    intrinsics,
    extrinsics,
    matcher,
    output_directory,
    view_radius=2,
    max_iterations=3,
    min_matches=12,
    rotation_mode="full",
):
    os.makedirs(output_directory, exist_ok=True)
    track = {record["frame_id"]: record["mask"] for record in instance_masks}
    views = sorted(
        frame_id for frame_id in track
        if abs(frame_id - optimal_frame_id) <= view_radius
    )
    if not views:
        raise ValueError("No tracked views available for alignment")
    current_transform = instance_info["T"].copy()
    best_transform = current_transform.copy()
    best_iou = -1.0
    history = []
    for iteration in range(max_iterations + 1):
        real_points_all = []
        rendered_points_all = []
        view_ious = []
        match_count = 0
        for frame_id in views:
            real_mask = track[frame_id]
            image_height, image_width = real_mask.shape
            rendered = render_object(
                instance_info["original_mesh"],
                current_transform,
                extrinsics[frame_id],
                intrinsics[frame_id],
                image_size=(image_height, image_width),
                device=matcher.device,
            )
            view_ious.append(_mask_iou(real_mask, rendered["mask"]))
            if frame_id == optimal_frame_id:
                Image.fromarray(rendered["image"]).save(
                    os.path.join(output_directory, f"iteration_{iteration}_frame_{frame_id}.jpg")
                )
            if iteration == max_iterations:
                continue
            real_pixels, rendered_pixels, _ = matcher.match(colors[frame_id], rendered["image"])
            if len(real_pixels) == 0:
                continue
            valid = (
                real_mask[real_pixels[:, 1], real_pixels[:, 0]]
                & rendered["mask"][rendered_pixels[:, 1], rendered_pixels[:, 0]]
            )
            real_pixels = real_pixels[valid]
            rendered_pixels = rendered_pixels[valid]
            if len(real_pixels) == 0:
                continue
            real_points = world_points[frame_id, real_pixels[:, 1], real_pixels[:, 0]]
            real_confidence = world_points_conf[frame_id, real_pixels[:, 1], real_pixels[:, 0]]
            rendered_points = _lift_rendered_points(
                rendered_pixels,
                rendered["depth"],
                intrinsics[frame_id],
                extrinsics[frame_id],
            )
            valid_points = (
                np.isfinite(real_points).all(axis=1)
                & np.isfinite(rendered_points).all(axis=1)
                & np.isfinite(real_confidence)
                & (real_confidence > 1e-5)
                & (rendered["depth"][rendered_pixels[:, 1], rendered_pixels[:, 0]] > 0)
            )
            real_points = real_points[valid_points]
            rendered_points = rendered_points[valid_points]
            if len(real_points):
                real_points_all.append(real_points)
                rendered_points_all.append(rendered_points)
                match_count += len(real_points)
        mean_iou = float(np.mean(view_ious))
        record = {
            "iteration": iteration,
            "mean_iou": mean_iou,
            "view_ious": view_ious,
            "match_count": match_count,
        }
        history.append(record)
        if mean_iou > best_iou:
            best_iou = mean_iou
            best_transform = current_transform.copy()
        print(
            f"[Alignment] iteration={iteration}, IoU={mean_iou:.4f}, "
            f"matches={match_count}, views={len(views)}"
        )
        if iteration == max_iterations or match_count < min_matches:
            break
        real_points = np.concatenate(real_points_all)
        rendered_points = np.concatenate(rendered_points_all)
        try:
            delta, fit_info = robust_umeyama(
                rendered_points, real_points, rotation_mode=rotation_mode
            )
        except ValueError as error:
            record["update_error"] = str(error)
            break
        scale = float(np.cbrt(abs(np.linalg.det(delta[:3, :3]))))
        record.update(fit_info)
        record["scale_update"] = scale
        if not 0.5 <= scale <= 2.0:
            record["update_error"] = "Rejected extreme scale update"
            break
        current_transform = delta @ current_transform
    instance_info["T"] = best_transform
    instance_info["alignment"] = {
        "best_iou": best_iou,
        "initial_iou": history[0]["mean_iou"],
        "view_ids": views,
        "history": history,
    }
    with open(os.path.join(output_directory, "history.json"), "w") as file:
        json.dump(instance_info["alignment"], file, indent=2)
    return instance_info


def align_all_instances(
    all_instances,
    all_optimal_frame_ids,
    deduplicated_all_masks,
    colors,
    world_points,
    world_points_conf,
    intrinsics,
    extrinsics,
    output_path,
    checkpoint_path=DEFAULT_MAST3R_CHECKPOINT,
    view_radius=2,
    max_iterations=3,
    device="cuda",
    rotation_mode="full",
):
    matcher = Mast3rMatcher(checkpoint_path, device=device)
    try:
        for category, category_instances in all_instances.items():
            for instance_index, (instance_info, instance_masks, optimal_frame_id) in enumerate(zip(
                category_instances,
                deduplicated_all_masks[category],
                all_optimal_frame_ids[category],
            )):
                instance_id = make_instance_id(category, instance_index)
                print(f"[Alignment] instance={instance_id}, optimal_frame={optimal_frame_id}")
                align_instance(
                    instance_info,
                    instance_masks,
                    optimal_frame_id,
                    colors,
                    world_points,
                    world_points_conf,
                    intrinsics,
                    extrinsics,
                    matcher,
                    _instance_output_directory(output_path, instance_id),
                    view_radius=view_radius,
                    max_iterations=max_iterations,
                    rotation_mode=rotation_mode,
                )
    finally:
        model = matcher.model
        matcher.model = None
        unload_model(model)
    return all_instances
