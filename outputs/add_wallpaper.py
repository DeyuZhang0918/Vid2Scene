"""Add floor-aligned textured walls to an existing GLB scene."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.wall_generation import create_textured_walls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory')
    parser.add_argument('material_dir')
    parser.add_argument('output_glb')
    parser.add_argument('--tile_size', type=float, default=1.0)
    parser.add_argument('--thickness', type=float, default=0.025)
    parser.add_argument('--default_room_height', type=float, default=2.8)
    args = parser.parse_args()
    run_directory = Path(args.run_directory)
    source_path = run_directory / 'final_scene.glb'
    scene = trimesh.load(source_path, force='scene')
    if 'floor' not in scene.geometry:
        raise ValueError('The input scene must contain the generated floor')
    if any(name.startswith('wall_') for name in scene.geometry):
        raise ValueError('The input scene already contains generated walls')
    y_up_to_z_up = np.array([
        [1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ])
    scene.apply_transform(y_up_to_z_up)
    floor_nodes = [
        node for node in scene.graph.nodes_geometry
        if scene.graph[node][1] == 'floor'
    ]
    assert len(floor_nodes) == 1
    floor_mesh = scene.geometry['floor'].copy()
    floor_mesh.apply_transform(scene.graph[floor_nodes[0]][0])
    height_path = run_directory / 'room_height_estimate.json'
    if height_path.is_file():
        height_record = json.loads(height_path.read_text())
        height = float(height_record['height'])
        height_source = height_record['source']
    else:
        height = float(args.default_room_height)
        height_source = 'default'
    walls, info = create_textured_walls(
        floor_mesh,
        scene.bounds,
        args.material_dir,
        thickness=args.thickness,
        tile_size=args.tile_size,
        height=height,
        height_source=height_source,
    )
    for wall in walls:
        name = wall.metadata['name']
        scene.add_geometry(wall, geom_name=name, node_name=name)
    scene.apply_transform(np.linalg.inv(y_up_to_z_up))
    scene.export(args.output_glb)
    info['exported_coordinate_system'] = 'glb_y_up'
    info['source_scene'] = str(source_path)
    with open(Path(args.output_glb).with_name('wall_material.json'), 'w') as file:
        json.dump(info, file, indent=2)

    loaded = trimesh.load(args.output_glb, force='scene')
    loaded_walls = [mesh for name, mesh in loaded.geometry.items() if name.startswith('wall_')]
    assert len(loaded_walls) == 4
    for wall in loaded_walls:
        assert wall.visual.kind == 'texture'
        assert wall.visual.material.baseColorTexture is not None
        assert wall.visual.material.normalTexture is not None
    print(f'Floor XY bounds: {info["floor_xy_bounds"]}', flush=True)
    print(f'Added {len(walls)} floor-aligned walls; wrote {args.output_glb}', flush=True)


if __name__ == '__main__':
    main()
