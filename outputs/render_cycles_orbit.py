"""Render a GLB with Blender Cycles, full-resolution meshes, and PBR materials."""

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector


def configure_cycles(scene, requested_device):
    if not bpy.app.build_options.cycles:
        raise RuntimeError('This bpy build does not include Cycles')
    scene.render.engine = 'CYCLES'
    device = 'CPU'
    if requested_device != 'cpu':
        preferences = bpy.context.preferences.addons['cycles'].preferences
        if requested_device in {'cuda', 'optix'}:
            backends = [requested_device.upper()]
        elif Path('/dev/dxg').exists():
            # WSL's stub OptiX loader can silently render on CPU; use a real CUDA context.
            backends = ['CUDA']
        else:
            backends = ['OPTIX', 'CUDA']
        for backend in backends:
            try:
                preferences.compute_device_type = backend
                preferences.get_devices()
                devices = list(preferences.devices)
                if any(item.type != 'CPU' for item in devices):
                    for item in devices:
                        item.use = item.type != 'CPU'
                    device = 'GPU'
                    print(f'Cycles {backend}: {[item.name for item in devices if item.use]}', flush=True)
                    break
            except (TypeError, ValueError, RuntimeError) as error:
                print(f'{backend} unavailable: {error}', flush=True)
    if requested_device in {'gpu', 'cuda', 'optix'} and device != 'GPU':
        raise RuntimeError('No Cycles GPU device is available')
    scene.cycles.device = device
    scene.cycles.use_denoising = True
    denoisers = scene.cycles.bl_rna.properties['denoiser'].enum_items.keys()
    use_optix_denoiser = device == 'GPU' and 'OPTIX' in denoisers and not Path('/dev/dxg').exists()
    scene.cycles.denoiser = 'OPTIX' if use_optix_denoiser else 'OPENIMAGEDENOISE'
    if hasattr(scene.cycles, 'denoising_use_gpu'):
        scene.cycles.denoising_use_gpu = device == 'GPU'
    print(f'Cycles device: {device}; denoiser: {scene.cycles.denoiser}', flush=True)
    return device


def ensure_vertex_color_materials(meshes):
    for obj in meshes:
        color_attributes = obj.data.color_attributes
        if not color_attributes:
            continue
        preserve_material = False
        for material in obj.data.materials:
            if not material or not material.use_nodes:
                continue
            nodes = material.node_tree.nodes
            if any(node.bl_idname == 'ShaderNodeTexImage' for node in nodes):
                preserve_material = True
                break
            for node in nodes:
                if node.bl_idname != 'ShaderNodeBsdfPrincipled':
                    continue
                alpha = node.inputs['Alpha'].default_value
                transmission = node.inputs['Transmission Weight'].default_value
                if alpha < 0.999 or transmission > 0.001:
                    preserve_material = True
                    break
            if preserve_material:
                break
        if preserve_material:
            continue
        material = bpy.data.materials.new(f'{obj.name}_VertexColor')
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        vertex_color = nodes.new('ShaderNodeVertexColor')
        vertex_color.layer_name = color_attributes.active_color_name or color_attributes[0].name
        shader = nodes.new('ShaderNodeBsdfPrincipled')
        shader.inputs['Roughness'].default_value = 0.8
        shader.inputs['Specular IOR Level'].default_value = 0.25
        output = nodes.new('ShaderNodeOutputMaterial')
        material.node_tree.links.new(vertex_color.outputs['Color'], shader.inputs['Base Color'])
        material.node_tree.links.new(shader.outputs['BSDF'], output.inputs['Surface'])
        obj.data.materials.clear()
        obj.data.materials.append(material)
        print(f'Vertex color material: {obj.name} / {vertex_color.layer_name}', flush=True)


def get_wall_records(meshes):
    groups = {}
    for obj in meshes:
        if not obj.name.startswith('wall_'):
            continue
        group_name = obj.name.split('_piece_')[0]
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        center = sum(corners, Vector()) / len(corners)
        dimensions = [max(point[axis] for point in corners) - min(point[axis] for point in corners) for axis in range(3)]
        normal_axis = min(range(2), key=lambda axis: dimensions[axis])
        if group_name not in groups:
            groups[group_name] = {'objects': [], 'center': center, 'normal_axis': normal_axis}
        groups[group_name]['objects'].append(obj)
    return [(name, value['objects'], value['center'], value['normal_axis']) for name, value in groups.items()]


def hide_foreground_walls(wall_records, camera_position, target):
    hidden = []
    for group_name, objects, center, normal_axis in wall_records:
        wall_offset = center[normal_axis] - target[normal_axis]
        camera_offset = camera_position[normal_axis] - target[normal_axis]
        hide = wall_offset * camera_offset > 0
        for obj in objects:
            obj.hide_render = hide
            if hide:
                hidden.append(obj.name)
    if wall_records:
        bpy.context.view_layer.update()
    return hidden


def point_at(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()


def add_area_light(scene, name, location, target, power, size):
    data = bpy.data.lights.new(name, type='AREA')
    data.energy = power
    data.shape = 'DISK'
    data.size = size
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = location
    point_at(obj, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('glb')
    parser.add_argument('mp4')
    parser.add_argument('--n_frames', type=int, default=120)
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--device', choices=['auto', 'cpu', 'gpu', 'cuda', 'optix'], default='auto')
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--preview')
    parser.add_argument('--preview_only', action='store_true')
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    if args.n_frames < 1 or args.fps < 1 or args.samples < 1:
        raise ValueError('Frame count, fps, and samples must be positive')

    glb_path = Path(args.glb).resolve()
    output_path = Path(args.mp4).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path = Path(args.preview).resolve() if args.preview else output_path.with_suffix('.png')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    scene = bpy.context.scene
    bpy.context.view_layer.update()

    bounds = []
    imported_meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    if not imported_meshes:
        raise ValueError('No meshes found in the imported GLB')
    ensure_vertex_color_materials(imported_meshes)
    for obj in imported_meshes:
        bounds.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
        if obj.name.split('.')[0] == 'ceiling':
            obj.hide_render = True
    lo = Vector(tuple(min(point[axis] for point in bounds) for axis in range(3)))
    hi = Vector(tuple(max(point[axis] for point in bounds) for axis in range(3)))
    center = (lo + hi) / 2
    target = Vector((center.x, center.y, lo.z + (hi.z - lo.z) * 0.42))
    radius = math.hypot(hi.x - lo.x, hi.y - lo.y) * 0.95
    light_scale = (radius / 3) ** 2
    wall_records = get_wall_records(imported_meshes)
    print(f'Blender meshes: {len(imported_meshes)}; walls: {len(wall_records)}; bounds: {tuple(lo)} to {tuple(hi)}', flush=True)

    camera_data = bpy.data.cameras.new('OrbitCamera')
    camera = bpy.data.objects.new('OrbitCamera', camera_data)
    scene.collection.objects.link(camera)
    camera_data.sensor_fit = 'HORIZONTAL'
    camera_data.angle_x = math.radians(60)
    camera_data.clip_start = 0.01
    camera_data.clip_end = max(1000, radius * 20)
    scene.camera = camera
    add_area_light(scene, 'Key', (center.x - radius, center.y - radius, hi.z + 1.8 * radius), target, 700 * light_scale, 1.8 * radius)
    add_area_light(scene, 'Fill', (center.x + radius, center.y + 0.5 * radius, hi.z + 1.3 * radius), target, 400 * light_scale, 1.5 * radius)
    add_area_light(scene, 'Top', (center.x, center.y, hi.z + 2 * radius), target, 300 * light_scale, 1.5 * radius)

    world = bpy.data.worlds.new('StudioWorld')
    world.use_nodes = True
    background = world.node_tree.nodes.get('Background')
    background.inputs['Color'].default_value = (0.16, 0.18, 0.22, 1.0)
    background.inputs['Strength'].default_value = 0.3
    scene.world = world
    scene.view_settings.view_transform = 'AgX'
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

    with tempfile.TemporaryDirectory(prefix='.cycles_frames_', dir=output_path.parent) as frames_directory:
        for frame_id in range(args.n_frames):
            theta = 2 * math.pi * frame_id / args.n_frames
            camera.location = (
                target.x + radius * math.cos(theta),
                target.y + radius * math.sin(theta),
                target.z + 0.65 * radius,
            )
            point_at(camera, target)
            hidden_walls = hide_foreground_walls(wall_records, camera.location, target)
            frame_path = Path(frames_directory) / f'{frame_id:04d}.png'
            scene.render.filepath = str(frame_path)
            bpy.ops.render.render(write_still=True)
            if frame_id == 0:
                shutil.copyfile(frame_path, preview_path)
                print(f'Preview: {preview_path}', flush=True)
            visibility_log = ','.join(hidden_walls) if hidden_walls else 'none'
            print(f'[Cycles] frame={frame_id + 1}/{args.n_frames}, hidden_walls={visibility_log}', flush=True)
        if not args.preview_only:
            subprocess.run([
                'ffmpeg', '-y', '-loglevel', 'error',
                '-framerate', str(args.fps), '-i', str(Path(frames_directory) / '%04d.png'),
                '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output_path),
            ], check=True)
    print(f'Wrote {output_path if not args.preview_only else preview_path}', flush=True)


if __name__ == '__main__':
    main()
