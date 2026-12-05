from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def _load_texture(material_dir, suffix, mode='RGB', required=True):
    matches = sorted(Path(material_dir).glob(f'*_{suffix}.png'))
    if not matches:
        if required:
            raise FileNotFoundError(f"No {suffix} texture found in {material_dir}")
        return None
    with Image.open(matches[0]) as image:
        return image.convert(mode).copy()


def _wall_material(material_dir):
    roughness = _load_texture(material_dir, 'Roughness', mode='L')
    metallic_roughness = Image.merge(
        'RGB',
        (Image.new('L', roughness.size, 255), roughness, Image.new('L', roughness.size, 0)),
    )
    return trimesh.visual.material.PBRMaterial(
        name=Path(material_dir).name,
        baseColorTexture=_load_texture(material_dir, 'Color'),
        normalTexture=_load_texture(material_dir, 'NormalGL'),
        metallicRoughnessTexture=metallic_roughness,
        occlusionTexture=_load_texture(material_dir, 'AmbientOcclusion', mode='RGB', required=False),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )


def _make_wall_piece(bounds, material, tile_size, name):
    mesh = trimesh.creation.box(bounds=bounds)
    mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices)[np.asarray(mesh.faces).reshape(-1)],
        faces=np.arange(len(mesh.faces) * 3).reshape(-1, 3),
        process=False,
    )
    normals = np.asarray(mesh.vertex_normals)
    dominant_axis = np.argmax(np.abs(normals), axis=1)
    uv = np.empty((len(mesh.vertices), 2), dtype=np.float64)
    for vertex_index, normal_axis in enumerate(dominant_axis):
        if normal_axis == 2:
            tangent_axes = [0, 1]
        elif normal_axis == 0:
            tangent_axes = [1, 2]
        else:
            tangent_axes = [0, 2]
        uv[vertex_index] = mesh.vertices[vertex_index, tangent_axes] / tile_size
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh.metadata['name'] = name
    return mesh


def _validate_opening(opening, wall_id, horizontal_extent, height):
    if opening.get('wall_id') != wall_id:
        return None
    horizontal = np.array(opening.get('horizontal_bounds'), dtype=np.float64)
    vertical = np.array(opening.get('vertical_bounds'), dtype=np.float64)
    if horizontal.shape != (2,) or vertical.shape != (2,):
        raise ValueError(f"Invalid opening bounds for {opening.get('structure_id')}")
    if not np.isfinite(horizontal).all() or not np.isfinite(vertical).all():
        raise ValueError(f"Non-finite opening bounds for {opening.get('structure_id')}")
    tolerance = 1e-6
    for bounds, extent in ((horizontal, horizontal_extent), (vertical, (0.0, height))):
        lower, upper = extent
        if bounds[0] < lower - tolerance or bounds[1] > upper + tolerance:
            raise ValueError(f"Opening lies outside {wall_id}: {opening}")
        # A door on the floor can acquire a near-zero offset during metric scaling.
        # Snap accepted limits before using them as wall-grid cuts.
        if abs(bounds[0] - lower) <= tolerance:
            bounds[0] = lower
        if abs(bounds[1] - upper) <= tolerance:
            bounds[1] = upper
        if bounds[1] - bounds[0] <= tolerance:
            raise ValueError(f"Opening lies outside {wall_id}: {opening}")
    return {
        'structure_id': opening.get('structure_id'),
        'wall_id': wall_id,
        'horizontal_bounds': [float(horizontal[0]), float(horizontal[1])],
        'vertical_bounds': [float(vertical[0]), float(vertical[1])],
        'rect': opening.get('rect'),
    }


def create_textured_walls(
    floor_mesh,
    scene_bounds,
    material_dir,
    thickness=0.025,
    tile_size=1.0,
    height=None,
    height_source='room_height_estimate',
    openings=None,
):
    """Create four textured wall groups with optional rectangular through-holes."""
    if thickness <= 0 or tile_size <= 0:
        raise ValueError("Wall thickness and tile size must be positive")
    floor_bounds = np.asarray(floor_mesh.bounds, dtype=np.float64)
    bounds = np.asarray(scene_bounds, dtype=np.float64)
    if floor_bounds.shape != (2, 3) or not np.isfinite(floor_bounds).all():
        raise ValueError("The floor mesh must have finite 2x3 bounds")
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Scene bounds must be a finite 2x3 array")
    if abs(floor_bounds[1, 2]) > 0.05:
        raise ValueError("The floor mesh must be Z-up with its top near z=0")
    if np.any(floor_bounds[1, :2] <= floor_bounds[0, :2]):
        raise ValueError("The floor must have a positive XY extent")
    if height is None or not np.isfinite(height) or float(height) <= 0:
        raise ValueError("An independently estimated positive wall height is required")
    height = float(height)

    material = _wall_material(material_dir)
    meshes = []
    wall_records = []
    opening_records = []
    specifications = [
        ('x', 0, -1, 'min'),
        ('x', 1, 1, 'max'),
        ('y', 0, -1, 'min'),
        ('y', 1, 1, 'max'),
    ]
    openings = openings or []
    for wall_index, (axis, boundary_index, side, side_name) in enumerate(specifications):
        axis_index = 0 if axis == 'x' else 1
        other_axis = 1 - axis_index
        wall_id = f'{axis}_{side_name}'
        position = float(floor_bounds[boundary_index, axis_index])
        horizontal_extent = floor_bounds[:, other_axis].astype(np.float64)
        wall_openings = [
            value for opening in openings
            if (value := _validate_opening(opening, wall_id, horizontal_extent, height)) is not None
        ]
        opening_records.extend(wall_openings)
        wall_bounds = np.zeros((2, 3), dtype=np.float64)
        if side < 0:
            wall_bounds[:, axis_index] = [position - thickness, position]
        else:
            wall_bounds[:, axis_index] = [position, position + thickness]
        wall_bounds[0, other_axis] = horizontal_extent[0]
        wall_bounds[1, other_axis] = horizontal_extent[1]
        wall_bounds[1, 2] = height

        horizontal_cuts = {float(horizontal_extent[0]), float(horizontal_extent[1])}
        vertical_cuts = {0.0, height}
        for opening in wall_openings:
            horizontal_cuts.update(opening['horizontal_bounds'])
            vertical_cuts.update(opening['vertical_bounds'])
        horizontal_cuts = sorted(horizontal_cuts)
        vertical_cuts = sorted(vertical_cuts)
        pieces = []
        for horizontal_index in range(len(horizontal_cuts) - 1):
            h0 = horizontal_cuts[horizontal_index]
            h1 = horizontal_cuts[horizontal_index + 1]
            if h1 - h0 <= 1e-9:
                continue
            for vertical_index in range(len(vertical_cuts) - 1):
                z0 = vertical_cuts[vertical_index]
                z1 = vertical_cuts[vertical_index + 1]
                if z1 - z0 <= 1e-9:
                    continue
                center_u = (h0 + h1) * 0.5
                center_z = (z0 + z1) * 0.5
                inside_opening = any(
                    opening['horizontal_bounds'][0] < center_u < opening['horizontal_bounds'][1]
                    and opening['vertical_bounds'][0] < center_z < opening['vertical_bounds'][1]
                    for opening in wall_openings
                )
                if inside_opening:
                    continue
                piece_bounds = wall_bounds.copy()
                piece_bounds[:, other_axis] = [h0, h1]
                piece_bounds[:, 2] = [z0, z1]
                name = (
                    f'wall_{wall_index}' if not wall_openings
                    else f'wall_{wall_index}_piece_{len(pieces):03d}'
                )
                mesh = _make_wall_piece(piece_bounds, material, tile_size, name)
                meshes.append(mesh)
                pieces.append({'name': name, 'bounds': piece_bounds.tolist()})
        if not pieces:
            raise ValueError(f'Openings remove the entire {wall_id} wall')
        wall_records.append({
            'name': f'wall_{wall_index}',
            'wall_id': wall_id,
            'axis': axis,
            'side': side_name,
            'inner_plane_position': position,
            'span': horizontal_extent.tolist(),
            'bottom_z': 0.0,
            'height_m': height,
            'bounds': wall_bounds.tolist(),
            'pieces': pieces,
            'openings': wall_openings,
        })

    info = {
        'material_directory': str(material_dir),
        'coordinate_system': 'internal_z_up',
        'floor_xy_bounds': floor_bounds[:, :2].tolist(),
        'wall_alignment': 'inner_faces_match_floor_perimeter',
        'height_source': height_source,
        'height_m': height,
        'thickness_m': thickness,
        'tile_size_m': tile_size,
        'wall_count': 4,
        'wall_mesh_count': len(meshes),
        'textures': ['Color', 'NormalGL', 'Roughness'],
        'walls': wall_records,
        'openings': opening_records,
    }
    return meshes, info
