"""Render a GLB from the captured camera trajectory with Blender Cycles.

The pipeline stores OpenCV-style world-to-camera extrinsics and per-frame
intrinsics in the internal Z-up frame. Blender's glTF importer maps the exported
Y-up GLB back to the same Z-up coordinates, so the saved camera centers and
orientations can be applied directly after converting OpenCV camera axes
(+X right, +Y down, +Z forward) to Blender camera axes (-Z forward, +Y up).
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_cycles_orbit import (  # noqa: E402
    add_area_light,
    configure_cycles,
    ensure_vertex_color_materials,
    get_wall_records,
)


def _hide_camera_intersecting_walls(wall_records, camera_center):
    hidden_groups = []
    hidden_meshes = []
    for group_name, objects, _, _ in wall_records:
        intersecting = []
        for obj in objects:
            corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            if all(
                min(point[axis] for point in corners) - 1e-7 <= camera_center[axis]
                <= max(point[axis] for point in corners) + 1e-7
                for axis in range(3)
            ):
                intersecting.append(obj)
        for obj in objects:
            obj.hide_render = bool(intersecting)
        if intersecting:
            hidden_groups.append(group_name)
            hidden_meshes.extend(obj.name for obj in intersecting)
    if wall_records:
        bpy.context.view_layer.update()
    return {'wall_groups': hidden_groups, 'wall_meshes': hidden_meshes}


def _read_source_size(scene_dir):
    color_path = scene_dir / 'color' / '0.jpg'
    if not color_path.is_file():
        raise FileNotFoundError(f'Missing color frame for source size: {color_path}')
    image = bpy.data.images.load(str(color_path))
    try:
        width, height = int(image.size[0]), int(image.size[1])
    finally:
        bpy.data.images.remove(image)
    return width, height


def _camera_matrix(extrinsic):
    """Return (blender_matrix_world, focal_pixels, cx, cy) for one frame."""
    rotation_world_to_camera = extrinsic[:3, :3]
    translation_world_to_camera = extrinsic[:3, 3]
    rotation_camera_to_world = rotation_world_to_camera.T
    center = -rotation_camera_to_world @ translation_world_to_camera
    # OpenCV (+X right, +Y down, +Z forward) -> Blender (-Z forward, +Y up).
    rotation_blender = rotation_camera_to_world @ np.diag([1.0, -1.0, -1.0])
    matrix = Matrix.Translation(Vector(center.tolist())) @ Matrix(rotation_blender.tolist()).to_4x4()
    return matrix, center


def _kelvin_color(temperature):
    k = temperature / 100.
    if k <= 66.:
        red = 255.
        green = 99.4708025861 * math.log(k) - 161.1195681661
        blue = 0. if k <= 19. else 138.5177312231 * math.log(k - 10.) - 305.0447927307
    else:
        red = 329.6987274469 * (k - 60.) ** -.1332047592
        green = 288.1221695283 * (k - 60.) ** -.0755148492
        blue = 255.
    srgb = np.clip(np.array([red, green, blue]) / 255., 0., 1.)
    return np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


def _capture_lamps(scene, rig):
    for index, light in enumerate(rig["lights"]):
        kind = light["type"]
        watts = float(light["watts"])
        kelvin = float(light["kelvin"])
        position, target = np.asarray(light["position"]), np.asarray(light["target"])
        if (kind not in {"AREA", "SPOT"} or not 0 < watts <= 3000 or not 1500 <= kelvin <= 15000
                or position.shape != (3,) or target.shape != (3,)
                or not np.all(np.isfinite([position, target])) or np.linalg.norm(target - position) < .001):
            raise ValueError(f"Invalid capture light at index {index}")
        data = bpy.data.lights.new(f"Capture light {index + 1} ({light['anchor']})", kind)
        data.energy = watts
        data.color = _kelvin_color(kelvin)
        if kind == "AREA":
            data.shape = "RECTANGLE"
            data.size, data.size_y = light["size_m"]
        else:
            data.spot_size = math.radians(light["spot_degrees"])
            data.spot_blend = .80
            data.shadow_soft_size = .08
        node = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(node)
        node.location = Vector(position)
        node.rotation_euler = (Vector(target) - node.location).to_track_quat('-Z', 'Y').to_euler()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scene_dir', help='Pipeline output directory containing final_scene.glb')
    parser.add_argument('mp4', help='Output MP4 path')
    parser.add_argument('--glb', type=Path, help='Render an alternate GLB using this scene’s capture cameras')
    parser.add_argument('--width', type=int, default=1184)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--device', choices=['auto', 'cpu', 'gpu', 'cuda', 'optix'], default='auto')
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--step', type=int, default=1, help='Render every Nth captured frame')
    parser.add_argument('--limit', type=int, default=0, help='Maximum number of frames to render (0 = all)')
    parser.add_argument('--frames', type=int, nargs='+', help='Explicit captured frame IDs, in render order')
    parser.add_argument('--preview', default=None)
    parser.add_argument('--light-rig', type=Path, help='Optional capture-inspired light recipe')
    parser.add_argument('--world_color', type=float, nargs=3, default=[0.62, 0.64, 0.68],
                        help='World background RGB used for the open top of the reconstructed room')
    parser.add_argument('--world_strength', type=float, default=0.7)
    parser.add_argument('--keep_frames', action='store_true')
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    if args.width < 2 or args.height < 2 or args.fps < 1 or args.samples < 1 or args.step < 1:
        raise ValueError('Width, height, fps, samples, and step must be positive')

    scene_dir = Path(args.scene_dir).resolve()
    glb_path = args.glb.resolve() if args.glb else scene_dir / 'final_scene.glb'
    if not glb_path.is_file():
        raise FileNotFoundError(f'Missing {glb_path}')
    extrinsic_paths = sorted(
        (scene_dir / 'extrinsics').glob('*.txt'),
        key=lambda path: int(path.stem),
    )
    intrinsic_paths = sorted(
        (scene_dir / 'intrinsics').glob('*.txt'),
        key=lambda path: int(path.stem),
    )
    if not extrinsic_paths or len(extrinsic_paths) != len(intrinsic_paths):
        raise ValueError('Extrinsic and intrinsic frame counts must match and be nonzero')
    if args.frames is not None:
        if args.step != 1 or args.limit or not set(args.frames) <= set(range(len(extrinsic_paths))):
            parser.error('--frames must contain valid capture frame IDs and cannot be combined with --step or --limit')
        frame_ids = args.frames
    else:
        frame_ids = list(range(0, len(extrinsic_paths), args.step))
        if args.limit > 0:
            frame_ids = frame_ids[:args.limit]
    output_path = Path(args.mp4).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path = Path(args.preview).resolve() if args.preview else output_path.with_suffix('.png')
    started = time.monotonic()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    imported_meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    if not imported_meshes:
        raise ValueError('No meshes found in the imported GLB')
    ensure_vertex_color_materials(imported_meshes)

    bounds = []
    for obj in imported_meshes:
        bounds.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
        if obj.name.split('.')[0] == 'ceiling':
            # Keep the ceiling in the captured view while letting the exterior
            # studio lights and environment illuminate the closed room.
            obj.visible_shadow = False
            obj.visible_diffuse = False
    lo = Vector(tuple(min(point[axis] for point in bounds) for axis in range(3)))
    hi = Vector(tuple(max(point[axis] for point in bounds) for axis in range(3)))
    center = (lo + hi) / 2
    target = Vector((center.x, center.y, lo.z + (hi.z - lo.z) * 0.42))
    radius = math.hypot(hi.x - lo.x, hi.y - lo.y) * 0.95
    rig = json.loads(args.light_rig.read_text()) if args.light_rig else None
    light_scale = (radius / 3) ** 2 * (rig["studio_fill_fraction"] if rig else 1.)
    source_width, source_height = _read_source_size(scene_dir)
    print(
        f'Blender meshes: {len(imported_meshes)}; bounds: {tuple(lo)} to {tuple(hi)}; '
        f'source frame: {source_width}x{source_height}; frames: {len(frame_ids)}',
        flush=True,
    )

    camera_data = bpy.data.cameras.new('CaptureTrajectoryCamera')
    camera = bpy.data.objects.new('CaptureTrajectoryCamera', camera_data)
    scene.collection.objects.link(camera)
    camera_data.sensor_fit = 'HORIZONTAL'
    camera_data.sensor_width = 36.0
    camera_data.clip_start = 0.01
    camera_data.clip_end = max(100.0, radius * 20.0)
    scene.camera = camera
    add_area_light(scene, 'Key', (center.x - radius, center.y - radius, hi.z + 1.8 * radius), target, 700 * light_scale, 1.8 * radius)
    add_area_light(scene, 'Fill', (center.x + radius, center.y + 0.5 * radius, hi.z + 1.3 * radius), target, 400 * light_scale, 1.5 * radius)
    add_area_light(scene, 'Top', (center.x, center.y, hi.z + 2 * radius), target, 300 * light_scale, 1.5 * radius)
    if rig:
        _capture_lamps(scene, rig)

    world = bpy.data.worlds.new('TrajectoryWorld')
    world.use_nodes = True
    background = world.node_tree.nodes.get('Background')
    background.inputs['Color'].default_value = (*args.world_color, 1.0)
    background.inputs['Strength'].default_value = rig["world_strength"] if rig else args.world_strength
    scene.world = world
    scene.view_settings.view_transform = 'AgX'
    if rig:
        scene.view_settings.exposure = rig["exposure"]
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.image_settings.compression = 15
    scene.render.fps = args.fps
    scene.render.use_persistent_data = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = args.threads
    configure_cycles(scene, args.device)
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4

    frames_root = output_path.parent / f'.trajectory_frames_{output_path.stem}'
    frames_directory = Path(tempfile.mkdtemp(prefix='.cycles_traj_', dir=output_path.parent)) if not args.keep_frames else frames_root
    if args.keep_frames:
        frames_directory.mkdir(parents=True, exist_ok=True)
    wall_records = get_wall_records(imported_meshes)
    camera_wall_corrections = []
    print(f'Frame directory: {frames_directory}', flush=True)
    try:
        for output_index, frame_id in enumerate(frame_ids):
            extrinsic = np.loadtxt(extrinsic_paths[frame_id])
            intrinsic = np.loadtxt(intrinsic_paths[frame_id])
            camera.matrix_world, camera_center = _camera_matrix(extrinsic)
            visibility = _hide_camera_intersecting_walls(wall_records, Vector(camera_center.tolist()))
            if visibility['wall_groups']:
                correction = {
                    'output_index': output_index,
                    'source_frame': frame_id,
                    'seconds': output_index / args.fps,
                    'camera_center': camera_center.tolist(),
                    **visibility,
                }
                camera_wall_corrections.append(correction)
                print(f'[Trajectory] camera-wall intersection: {correction}', flush=True)
            camera_data.lens = float(intrinsic[0, 0]) * camera_data.sensor_width / source_width
            cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
            if abs(cx - source_width / 2.0) > 0.75 or abs(cy - source_height / 2.0) > 0.75:
                raise ValueError(
                    f'Frame {frame_id}: off-center principal point ({cx:.2f}, {cy:.2f}) is not supported'
                )
            frame_path = frames_directory / f'{output_index:04d}.png'
            scene.render.filepath = str(frame_path)
            bpy.ops.render.render(write_still=True)
            if output_index == 0:
                shutil.copyfile(frame_path, preview_path)
                print(f'Preview: {preview_path}', flush=True)
            if output_index % 10 == 0 or output_index == len(frame_ids) - 1:
                elapsed = time.monotonic() - started
                print(
                    f'[Trajectory] frame={output_index + 1}/{len(frame_ids)} '
                    f'source_frame={frame_id} camera={tuple(round(v, 3) for v in camera_center)} '
                    f'elapsed={elapsed:.1f}s',
                    flush=True,
                )
        subprocess.run([
            'ffmpeg', '-y', '-loglevel', 'error',
            '-framerate', str(args.fps), '-i', str(frames_directory / '%04d.png'),
            '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output_path),
        ], check=True)
    finally:
        if not args.keep_frames:
            shutil.rmtree(frames_directory, ignore_errors=True)
    report_path = output_path.with_name(output_path.stem + '_camera_wall_visibility.json')
    report_path.write_text(json.dumps({
        'scene_dir': str(scene_dir),
        'light_rig': str(args.light_rig.resolve()) if args.light_rig else None,
        'glb_modified': False,
        'camera_trajectory_modified': False,
        'corrections': camera_wall_corrections,
    }, indent=2))
    print(f'Wrote {output_path}; elapsed={time.monotonic() - started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
