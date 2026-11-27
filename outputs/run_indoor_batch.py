"""Run and validate a serial collection of textured-room reconstruction jobs."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np
import trimesh


ID_PATTERN = re.compile(r'^[A-Za-z0-9_-]+$')


def run_logged(command, log_path, environment=None, timeout=10800):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w') as log_file:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError(f'Command timed out after {timeout}s; see {log_path}') from error
    if return_code != 0:
        raise RuntimeError(f'Command exited with {return_code}; see {log_path}')
    return return_code


def video_metadata(video_path, strict=False):
    result = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=codec_name,width,height,r_frame_rate,nb_frames,duration', '-of', 'json', str(video_path),
    ], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)['streams'][0]
    if strict:
        assert stream['codec_name'] == 'h264'
        assert stream['width'] == 960 and stream['height'] == 720
        assert Fraction(stream['r_frame_rate']) == 10
        assert int(stream['nb_frames']) == 120
        assert abs(float(stream['duration']) - 12.0) < 0.001
    return stream


def validate_scene(output_directory):
    required = [
        'point_cloud.ply', 'instance_masks.mp4', 'intrinsic.txt', 'final_scene.glb',
        'floor_material.json', 'wall_material.json', 'discovered_categories.json',
        'instance_relationships.json',
    ]
    for name in required:
        if not (output_directory / name).is_file():
            raise ValueError(f'Missing {name}')
    color_count = len(list((output_directory / 'color').glob('*.jpg')))
    if color_count == 0:
        raise ValueError('No color frames')
    for name in ['depth', 'extrinsics', 'intrinsics']:
        if len(list((output_directory / name).glob('*'))) != color_count:
            raise ValueError(f'Inconsistent {name} frame count')

    scene = trimesh.load(output_directory / 'final_scene.glb', force='scene')
    floor = scene.geometry['floor']
    wall_info = json.loads((output_directory / 'wall_material.json').read_text())
    floor_info = json.loads((output_directory / 'floor_material.json').read_text())
    wall_names = [name for name in scene.geometry if name.startswith('wall_')]
    wall_mesh_count = wall_info.get('wall_mesh_count', 4)
    if len(wall_names) != wall_mesh_count or wall_info['wall_count'] != 4:
        raise ValueError('Wall group/piece counts do not match wall_material.json')
    if not np.allclose(wall_info['floor_xy_bounds'], floor.bounds[:, :2], atol=1e-6):
        raise ValueError('Wall and floor footprints differ')
    if not np.isclose(floor.bounds[1, 2], 0.0, atol=1e-6):
        raise ValueError('Floor top must be z=0 in its internal Z-up geometry')
    if floor.visual.kind != 'texture':
        raise ValueError('Floor material is missing')
    for attribute in ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture']:
        if getattr(floor.visual.material, attribute) is None:
            raise ValueError(f'Floor is missing {attribute}')
    for record in wall_info['walls']:
        axis_index = 0 if record['axis'] == 'x' else 1
        other_axis = 1 - axis_index
        boundary_index = 0 if record['side'] == 'min' else 1
        pieces = record.get('pieces') or [record]
        for piece in pieces:
            wall = scene.geometry[piece['name']]
            wall_bounds = np.asarray(piece['bounds'])
            inner_index = 1 if record['side'] == 'min' else 0
            if not np.isclose(wall_bounds[inner_index, axis_index], floor.bounds[boundary_index, axis_index], atol=1e-6):
                raise ValueError(f'{piece["name"]}: inner face does not match floor')
            if (
                np.any(wall_bounds[:, other_axis] < floor.bounds[0, other_axis] - 1e-6)
                or np.any(wall_bounds[:, other_axis] > floor.bounds[1, other_axis] + 1e-6)
            ):
                raise ValueError(f'{piece["name"]}: wall piece exceeds the floor span')
            if wall.visual.kind != 'texture':
                raise ValueError(f'{piece["name"]}: missing texture')
            for attribute in ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture']:
                if getattr(wall.visual.material, attribute) is None:
                    raise ValueError(f'{piece["name"]}: missing {attribute}')
    for name, mesh in scene.geometry.items():
        if len(mesh.vertices) == 0 or not np.isfinite(mesh.vertices).all():
            raise ValueError(f'Invalid geometry: {name}')

    categories = json.loads((output_directory / 'discovered_categories.json').read_text())['categories']
    relationships = json.loads((output_directory / 'instance_relationships.json').read_text())
    histories = [
        json.loads(path.read_text())
        for path in (output_directory / 'alignment').glob('*/history.json')
    ]
    instance_count = len(relationships)
    if instance_count < 1:
        raise ValueError('The scene contains no reconstructed object instances')
    if len(histories) != instance_count:
        raise ValueError('Instance, relationship, and alignment counts differ')
    extrinsics = np.stack([
        np.loadtxt(path)
        for path in sorted((output_directory / 'extrinsics').glob('*.txt'), key=lambda path: int(path.stem))
    ])
    camera_centers = -np.einsum(
        'nij,nj->ni',
        np.transpose(extrinsics[:, :3, :3], (0, 2, 1)),
        extrinsics[:, :3, 3],
    )
    mean_camera_height = float(np.mean(camera_centers[:, 2]))
    if mean_camera_height <= 0:
        raise ValueError('Camera centers are below the floor; room orientation is inverted')
    return {
        'category_count': len(categories),
        'categories': categories,
        'instance_count': instance_count,
        'geometry_count': len(scene.geometry),
        'floor_count': 1,
        'wall_count': 4,
        'wall_mesh_count': wall_mesh_count,
        'vertex_count': sum(len(mesh.vertices) for mesh in scene.geometry.values()),
        'face_count': sum(len(mesh.faces) for mesh in scene.geometry.values()),
        'frame_count': color_count,
        'floor_material': floor_info['material_directory'],
        'wall_material': wall_info['material_directory'],
        'initial_mean_iou': float(np.mean([item['initial_iou'] for item in histories])),
        'best_mean_iou': float(np.mean([item['best_iou'] for item in histories])),
        'wall_names': sorted(wall_names),
    }


def validate_render(output_directory, expected_walls):
    video_path = output_directory / 'final_scene_cycles_slow_orbit.mp4'
    metadata = video_metadata(video_path, strict=True)
    subprocess.run([
        'ffmpeg', '-v', 'error', '-i', str(video_path), '-f', 'null', '-',
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    log_text = (output_directory / 'render.log').read_text()
    records = re.findall(r'\[Cycles\] frame=(\d+)/120, hidden_walls=([^\s]+)', log_text)
    if [int(frame) for frame, _ in records] != list(range(1, 121)):
        raise ValueError('Render log does not contain all 120 ordered frames')
    hidden_states = sorted(set(walls for _, walls in records))
    if len(hidden_states) < 2:
        raise ValueError('Wall visibility did not change during the orbit')
    hidden_walls = set()
    for _, walls in records:
        if walls != 'none':
            hidden_walls.update(walls.split(','))
    if hidden_walls != set(expected_walls):
        raise ValueError('Not every wall participated in foreground hiding')
    preview_path = output_directory / 'final_scene_cycles_preview.png'
    if not preview_path.is_file():
        raise ValueError('Missing first-frame preview')
    contact_sheet = output_directory / 'final_scene_cycles_contact_sheet.jpg'
    subprocess.run([
        'ffmpeg', '-y', '-loglevel', 'error', '-i', str(video_path), '-vf',
        "select='eq(n,0)+eq(n,30)+eq(n,60)+eq(n,90)',scale=480:360,tile=2x2",
        '-frames:v', '1', str(contact_sheet),
    ], check=True)
    return metadata, hidden_states


def choose_output_directory(output_root, video_id):
    candidate = output_root / video_id
    if candidate.exists():
        try:
            return candidate, validate_scene(candidate)
        except Exception:
            attempt = 2
            while (output_root / f'{video_id}_attempt{attempt}').exists():
                attempt += 1
            return output_root / f'{video_id}_attempt{attempt}', None
    return candidate, None


def process_entry(entry, output_directory, scene_stats, environment, render_environment, repository_root, manifest_path):
    video_id = entry['id']
    input_path = Path(entry.get('path', manifest_path.parent / f'{video_id}.mp4'))
    if not input_path.is_absolute():
        input_path = repository_root / input_path
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    video_metadata(input_path)
    report = {
        'id': video_id,
        'source_url': entry['source_url'],
        'license_url': entry['license_url'],
        'input_path': str(input_path),
        'output_directory': str(output_directory),
    }
    if scene_stats is None:
        command = [
            sys.executable, 'main.py', '--input_video', str(input_path),
            '--output_path', str(output_directory), '--max_frames', '200',
            '--discovery_frames', '20', '--alignment_radius', '2',
            '--alignment_iterations', '3',
            '--floor_material', './materials/WoodFloor007_2K-PNG',
            '--wall_material', './materials/Wallpaper001A_2K-PNG',
        ]
        run_logged(command, output_directory / 'pipeline.log', environment)
        report['pipeline_exit_code'] = 0
        report['resumed_scene'] = False
        scene_stats = validate_scene(output_directory)
    else:
        report['resumed_scene'] = True
        previous_report_path = output_directory / 'scene_report.json'
        if previous_report_path.is_file():
            previous_report = json.loads(previous_report_path.read_text())
            report['pipeline_exit_code'] = previous_report.get('pipeline_exit_code')
        print(f'[Batch] Reusing validated scene: {video_id}', flush=True)
    report.update(scene_stats)
    (output_directory / 'scene_report.json').write_text(json.dumps(report, indent=2))
    try:
        metadata, hidden_states = validate_render(output_directory, report['wall_names'])
        report['resumed_video'] = True
        print(f'[Batch] Reusing validated video: {video_id}', flush=True)
    except Exception:
        command = [
            sys.executable, 'outputs/render_cycles_orbit.py',
            str(output_directory / 'final_scene.glb'),
            str(output_directory / 'final_scene_cycles_slow_orbit.mp4'),
            '--device', 'cuda', '--threads', '16', '--samples', '64',
            '--n_frames', '120', '--fps', '10',
            '--preview', str(output_directory / 'final_scene_cycles_preview.png'),
        ]
        run_logged(command, output_directory / 'render.log', render_environment, timeout=1800)
        metadata, hidden_states = validate_render(output_directory, report['wall_names'])
        report['render_exit_code'] = 0
        report['resumed_video'] = False
    report.update({
        'status': 'complete',
        'video': str(output_directory / 'final_scene_cycles_slow_orbit.mp4'),
        'video_metadata': metadata,
        'wall_visibility_states': hidden_states,
        'contact_sheet': str(output_directory / 'final_scene_cycles_contact_sheet.jpg'),
    })
    (output_directory / 'scene_report.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='inputs/indoor_videos/selected.json')
    parser.add_argument('--output_root', default='outputs/batch')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--expected', type=int, default=10)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    manifest_path = Path(args.manifest).resolve()
    entries = json.loads(manifest_path.read_text())
    if isinstance(entries, dict):
        entries = entries['videos']
    if args.ids:
        selected = set(args.ids)
        entries = [entry for entry in entries if entry['id'] in selected]
    if len(entries) != args.expected:
        raise ValueError(f'Expected {args.expected} selected videos, got {len(entries)}')
    ids = [entry['id'] for entry in entries]
    if len(ids) != len(set(ids)) or any(not ID_PATTERN.fullmatch(video_id) for video_id in ids):
        raise ValueError('Video IDs must be unique and filesystem-safe')
    if len({entry['source_url'] for entry in entries}) != len(entries):
        raise ValueError('Source video URLs must be distinct')
    if args.list:
        for entry in entries:
            print(f'{entry["id"]}: {entry["source_url"]}')
        return

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment['LIDRA_SKIP_INIT'] = 'true'
    environment['PYTHONUNBUFFERED'] = '1'
    render_environment = environment.copy()
    render_environment['LD_LIBRARY_PATH'] = str(Path(sys.executable).resolve().parent.parent / 'lib')
    reports = []
    failures = 0
    for entry in entries:
        video_id = entry['id']
        output_directory, scene_stats = choose_output_directory(output_root, video_id)
        output_directory.mkdir(parents=True, exist_ok=True)
        report = {
            'id': video_id,
            'source_url': entry['source_url'],
            'license_url': entry['license_url'],
            'output_directory': str(output_directory),
            'status': 'running',
        }
        (output_directory / 'scene_report.json').write_text(json.dumps(report, indent=2))
        print(f'[Batch] START {video_id}: {output_directory}', flush=True)
        try:
            report = process_entry(
                entry, output_directory, scene_stats, environment,
                render_environment, repository_root, manifest_path,
            )
            print(f'[Batch] COMPLETE {video_id}', flush=True)
        except Exception as error:
            failures += 1
            report.update({
                'status': 'failed',
                'error': str(error),
                'traceback': traceback.format_exc(),
            })
            (output_directory / 'scene_report.json').write_text(json.dumps(report, indent=2))
            print(f'[Batch] FAILED {video_id}: {error}', flush=True)
        reports.append(report)
        completed = sum(item['status'] == 'complete' for item in reports)
        status = 'complete' if completed == args.expected else ('running' if len(reports) < args.expected else 'failed')
        (output_root / 'batch_status.json').write_text(json.dumps({
            'status': status, 'completed': completed, 'failed': failures,
            'expected': args.expected, 'scenes': reports,
        }, indent=2))
    if failures:
        raise RuntimeError(f'{failures} scenes failed; inspect batch_status.json')


if __name__ == '__main__':
    main()
