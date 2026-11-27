"""Add the textured floor used by the main pipeline to an existing result."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.floor_generation import create_textured_floor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('glb')
    parser.add_argument('point_cloud')
    parser.add_argument('material_dir')
    parser.add_argument('output_glb')
    parser.add_argument('--margin', type=float, default=0.08)
    parser.add_argument('--thickness', type=float, default=0.03)
    parser.add_argument('--tile_size', type=float, default=1.0)
    args = parser.parse_args()

    scene = trimesh.load(args.glb, force='scene')
    if 'floor' in scene.geometry:
        raise ValueError('The input scene already contains a floor; use the original final_scene.glb')
    y_up_to_z_up = np.array([
        [1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ])
    scene.apply_transform(y_up_to_z_up)
    point_cloud = trimesh.load(args.point_cloud, process=False)
    floor, info = create_textured_floor(
        point_cloud,
        scene.bounds,
        args.material_dir,
        margin=args.margin,
        thickness=args.thickness,
        tile_size=args.tile_size,
    )
    scene.add_geometry(floor, geom_name='floor', node_name='floor')
    scene.apply_transform(np.linalg.inv(y_up_to_z_up))
    scene.export(args.output_glb)
    info['exported_coordinate_system'] = 'glb_y_up'
    info['source_scene'] = args.glb
    metadata_path = str(Path(args.output_glb).with_suffix('.json'))
    with open(metadata_path, 'w') as file:
        json.dump(info, file, indent=2)

    loaded = trimesh.load(args.output_glb, force='scene')
    loaded_floor = loaded.geometry['floor'].copy()
    floor_nodes = [
        node for node in loaded.graph.nodes_geometry
        if loaded.graph[node][1] == 'floor'
    ]
    assert len(floor_nodes) == 1
    loaded_floor.apply_transform(loaded.graph[floor_nodes[0]][0])
    assert loaded_floor.visual.kind == 'texture'
    assert loaded_floor.visual.material.baseColorTexture is not None
    assert loaded_floor.visual.material.normalTexture is not None
    assert np.allclose(loaded_floor.bounds[:, 1], [-args.thickness, 0.0], atol=1e-6)
    print(json.dumps(info, indent=2))
    print(f'Wrote {args.output_glb}')


if __name__ == '__main__':
    main()
