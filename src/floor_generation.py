from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def extract_floor_points(world_points, floor_masks):
    """Return room-aligned Z-up points selected by the SAM3 floor masks."""
    selected_points = []
    for record in floor_masks:
        points = world_points[record['frame_id']][record['mask']]
        valid = np.isfinite(points).all(axis=1) & (np.abs(points[:, 2]) < 0.1)
        if valid.any():
            selected_points.append(points[valid])
    if not selected_points:
        return np.empty((0, 3), dtype=np.float64)
    return np.concatenate(selected_points)


def _load_material_texture(material_dir, suffix, mode='RGB'):
    matches = sorted(Path(material_dir).glob(f'*_{suffix}.png'))
    if not matches:
        raise FileNotFoundError(f"No {suffix} texture found in {material_dir}")
    with Image.open(matches[0]) as image:
        return image.convert(mode).copy()


def compute_floor_footprint(point_cloud, scene_bounds, floor_points=None, margin=0.08):
    """Return the XY extents of the floor slab in the internal Z-up frame.

    The extents combine the 2nd/98th percentile of near-floor points with the
    bounds of all object meshes, then add the configured margin. main.py freezes
    these extents before Stage 5 so that wall-attached objects snap to the same
    planes that later become the inner faces of the generated walls.
    """
    if margin < 0:
        raise ValueError("Floor margin must be nonnegative")
    cloud_points = np.asarray(point_cloud.vertices)
    valid = np.isfinite(cloud_points).all(axis=1) & (np.abs(cloud_points[:, 2]) < 0.05)
    near_floor_points = cloud_points[valid]
    if floor_points is not None and len(floor_points) >= 3:
        near_floor_points = np.asarray(floor_points, dtype=np.float64)
    if len(near_floor_points) < 3:
        raise ValueError("Not enough points near z=0 to estimate the floor extent")

    floor_lo = np.percentile(near_floor_points[:, :2], 2, axis=0)
    floor_hi = np.percentile(near_floor_points[:, :2], 98, axis=0)
    bounds = np.asarray(scene_bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Scene bounds must be a finite 2x3 array")
    lo = np.minimum(floor_lo, bounds[0, :2]) - margin
    hi = np.maximum(floor_hi, bounds[1, :2]) + margin
    return lo, hi


def create_textured_floor(
    point_cloud,
    scene_bounds,
    material_dir,
    floor_points=None,
    margin=0.08,
    thickness=0.03,
    tile_size=1.0,
    xy_bounds=None,
):
    """Create a floor box in the internal Z-up frame with meter-scaled UVs.

    When xy_bounds is provided it is used verbatim as the floor extent. main.py
    passes the footprint frozen before Stage 5 so floor generation, wall
    generation, and wall-attached object refinement share the same perimeter.
    """
    if margin < 0 or thickness <= 0 or tile_size <= 0:
        raise ValueError("Floor margin must be nonnegative; thickness and tile size must be positive")
    if xy_bounds is None:
        lo, hi = compute_floor_footprint(point_cloud, scene_bounds, floor_points, margin)
        bounds_source = 'estimated'
    else:
        xy_bounds = np.asarray(xy_bounds, dtype=np.float64)
        if xy_bounds.shape != (2, 2) or not np.isfinite(xy_bounds).all():
            raise ValueError("Floor xy_bounds must be a finite 2x2 array")
        lo, hi = xy_bounds
        if np.any(hi <= lo):
            raise ValueError("Floor xy_bounds must have a positive extent")
        bounds_source = 'provided'
    if floor_points is not None and len(floor_points) > 0:
        floor_point_count = len(floor_points)
    else:
        cloud_points = np.asarray(point_cloud.vertices)
        valid = np.isfinite(cloud_points).all(axis=1) & (np.abs(cloud_points[:, 2]) < 0.05)
        floor_point_count = int(valid.sum())
    center = (lo + hi) / 2
    extent = hi - lo

    floor = trimesh.creation.box(
        extents=[extent[0], extent[1], thickness],
        transform=trimesh.transformations.translation_matrix(
            [center[0], center[1], -thickness / 2]
        ),
    )
    floor = trimesh.Trimesh(
        vertices=np.asarray(floor.vertices)[np.asarray(floor.faces).reshape(-1)],
        faces=np.arange(len(floor.faces) * 3).reshape(-1, 3),
        process=False,
    )
    normals = np.asarray(floor.vertex_normals)
    dominant_axis = np.argmax(np.abs(normals), axis=1)
    uv = np.empty((len(floor.vertices), 2), dtype=np.float64)
    for vertex_index, axis in enumerate(dominant_axis):
        tangent_axes = [other for other in range(3) if other != axis]
        uv[vertex_index] = floor.vertices[vertex_index, tangent_axes] / tile_size

    roughness = _load_material_texture(material_dir, 'Roughness', mode='L')
    metallic_roughness = Image.merge(
        'RGB',
        (Image.new('L', roughness.size, 255), roughness, Image.new('L', roughness.size, 0)),
    )
    material = trimesh.visual.material.PBRMaterial(
        name=Path(material_dir).name,
        baseColorTexture=_load_material_texture(material_dir, 'Color'),
        normalTexture=_load_material_texture(material_dir, 'NormalGL'),
        metallicRoughnessTexture=metallic_roughness,
        occlusionTexture=_load_material_texture(material_dir, 'AmbientOcclusion', mode='L'),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    floor.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    info = {
        'material_directory': str(material_dir),
        'coordinate_system': 'internal_z_up',
        'xy_bounds': [lo.tolist(), hi.tolist()],
        'top_z': 0.0,
        'thickness_m': thickness,
        'tile_size_m': tile_size,
        'floor_point_count': int(floor_point_count),
        'xy_bounds_source': bounds_source,
        'textures': ['Color', 'NormalGL', 'Roughness', 'AmbientOcclusion'],
    }
    return floor, info
