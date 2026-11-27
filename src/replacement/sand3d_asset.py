"""Load sand3d GLBs into the pipeline's internal Z-up frame.

The sand3d exporter writes a normal glTF (Y-up, metres) with one node per named
part.  This module bakes the node transforms, rotates the result into the
pipeline's Z-up frame, normalises the object (bottom on z=0, centred in x/y)
and provides the transform that maps the canonical sand3d frame into the SAM3D
mesh-local frame.

SAM3D's mesh-local frame is Y-up; the pipeline's Stage 4/5 transforms ``T`` map
that local frame to the world.  Replacement meshes are baked into the SAM3D
local frame, so the original ``T`` can be reused unchanged.
"""

import json
from pathlib import Path

import numpy as np
import trimesh


# glTF Y-up -> internal Z-up: internal (x, y, z) = (X, -Z, Y)
GLB_TO_ZUP = np.array(
    [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64
)

# Mapping from the canonical sand3d frame (Z-up, front -Y) to the SAM3D
# mesh-local frame (Y-up, "forward" +Z): (x, y, z) -> (x, z, -y).
R0 = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64
)


def _linear_to_srgb_255(linear):
    linear = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _material_color(mesh):
    """Return an sRGB uint8 colour for a trimesh mesh, or None."""
    visual = getattr(mesh, "visual", None)
    material = getattr(visual, "material", None)
    base = getattr(material, "baseColorFactor", None)
    if base is None:
        base = getattr(material, "diffuse", None)
    if base is None:
        return None
    base = np.asarray(base, dtype=np.float64).reshape(-1)
    if base.size < 3:
        return None
    if base.max() > 1.0:
        # trimesh stores glTF baseColorFactor as uint8 values of the LINEAR colour
        base = base[:3] / 255.0
        return _linear_to_srgb_255(base)
    # A float colour from OBJ/other loaders is treated as linear as well.
    return _linear_to_srgb_255(base[:3])


def _apply_vertex_colors(mesh, color):
    """Force a plain ColorVisuals layer so Stage 4 / GLB export never depend on UVs."""
    if color is None:
        color = np.array([170, 170, 170], dtype=np.uint8)
    rgba = np.concatenate([np.asarray(color, dtype=np.uint8).reshape(3), np.array([255], dtype=np.uint8)])
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.tile(rgba, (len(mesh.vertices), 1)),
    )
    return mesh


def load_glb_parts(glb_path, preserve_materials=False):
    """Load named GLB parts in canonical Z-up metres.

    Final furniture and structural parts can preserve imported PBR materials and
    alpha. Alignment uses a separate vertex-color merge of the same geometry.
    """
    scene = trimesh.load(str(glb_path), force="scene")
    flat = scene.graph.to_flattened()
    parts = []
    seen = {}
    for node in sorted(flat):
        leaf = flat[node]
        geometry_name = leaf.get("geometry")
        if not geometry_name:
            continue
        transform = np.asarray(leaf.get("transform"), dtype=np.float64)
        if transform.shape != (4, 4):
            continue
        source = scene.geometry[geometry_name]
        mesh = source.copy()
        mesh.apply_transform(transform)
        mesh.apply_transform(GLB_TO_ZUP)
        color = _material_color(source)
        if not preserve_materials:
            _apply_vertex_colors(mesh, color)
        name = str(node).split("/")[-1] or str(geometry_name)
        name = name.replace(" ", "_")
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        parts.append({
            "name": name,
            "node": str(node),
            "mesh": mesh,
            "color_srgb": None if color is None else [int(v) for v in color],
        })
    if not parts:
        raise ValueError(f"GLB contains no mesh parts: {glb_path}")
    return parts


def parts_bounds(parts):
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for part in parts:
        bounds = part["mesh"].bounds
        lower = np.minimum(lower, bounds[0])
        upper = np.maximum(upper, bounds[1])
    return lower, upper


def normalize_parts(parts):
    """Centre the object in x/y and put its bottom on z=0 (in place)."""
    lower, upper = parts_bounds(parts)
    offset = np.array([
        -(lower[0] + upper[0]) / 2.0,
        -(lower[1] + upper[1]) / 2.0,
        -lower[2],
    ])
    for part in parts:
        part["mesh"].apply_translation(offset)
    return parts


def parts_size(parts):
    lower, upper = parts_bounds(parts)
    return upper - lower


def merge_parts(parts):
    """Concatenate parts into one trimesh mesh, preserving per-part vertex colours."""
    meshes = []
    for part in parts:
        mesh = part["mesh"].copy()
        color = part.get("color_srgb")
        if color is not None:
            _apply_vertex_colors(mesh, np.asarray(color, dtype=np.uint8))
        meshes.append(mesh)
    merged = trimesh.util.concatenate(meshes)
    return merged


def bake_parts(parts, transform):
    baked = []
    for part in parts:
        mesh = part["mesh"].copy()
        mesh.apply_transform(transform)
        baked.append({**part, "mesh": mesh})
    return baked


def _rotation_y(degrees):
    angle = np.radians(float(degrees))
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 0] = c
    matrix[0, 2] = s
    matrix[2, 0] = -s
    matrix[2, 2] = c
    return matrix


def sam3d_local_transform(size_m, target_local_extents, yaw_degrees=0.0):
    """Return the transform canonical sand3d frame -> SAM3D mesh-local frame.

    Args:
        size_m: (3,) achieved canonical bounding box in metres (x width,
            y depth, z height) before scaling.
        target_local_extents: (3,) SAM3D mesh-local bbox extents in metres
            (X width, Y height, Z depth).
        yaw_degrees: optional yaw about the SAM3D local +Y axis, used to pick
            the world facing of the replacement.

    The returned 4x4 matrix applies per-axis scaling first, then R0, then the
    yaw, and finally a translation that matches the SAM3D local bbox centre
    (X/Z) and bottom (Y min).
    """
    size_m = np.asarray(size_m, dtype=np.float64).reshape(3)
    target = np.asarray(target_local_extents, dtype=np.float64).reshape(3)
    if np.any(size_m <= 1e-9):
        raise ValueError(f"degenerate replacement size: {size_m}")
    # canonical (x,y,z) -> sam (x, z, -y)
    scale = np.diag([
        target[0] / size_m[0],
        target[2] / size_m[1],
        target[1] / size_m[2],
        1.0,
    ])
    rotation = _rotation_y(yaw_degrees) @ R0
    matrix = rotation @ scale
    return matrix  # translation is added by align_to_target_bbox()


def align_to_target_bbox(parts, target_bounds):
    """Translate parts so their bbox matches target_bounds (x/z centres, y min)."""
    lower, upper = parts_bounds(parts)
    target_lo = np.asarray(target_bounds[0], dtype=np.float64)
    target_hi = np.asarray(target_bounds[1], dtype=np.float64)
    offset = np.array([
        (target_lo[0] + target_hi[0]) / 2.0 - (lower[0] + upper[0]) / 2.0,
        target_lo[1] - lower[1],
        (target_lo[2] + target_hi[2]) / 2.0 - (lower[2] + upper[2]) / 2.0,
    ])
    return np.array([
        [1, 0, 0, offset[0]],
        [0, 1, 0, offset[1]],
        [0, 0, 1, offset[2]],
        [0, 0, 0, 1],
    ], dtype=np.float64)


def canonical_target_extents(original_mesh):
    """Target canonical dimensions (width, depth, height) from a SAM3D mesh.

    SAM3D's mesh-local frame is Y-up, so X is width, Y is height and Z is
    depth.  The values are in the mesh-local unit (metres in practice).
    """
    bounds = np.asarray(original_mesh.bounds, dtype=np.float64)
    extents = bounds[1] - bounds[0]
    return {"width": float(extents[0]), "depth": float(extents[2]), "height": float(extents[1]),
            "local_extents": [float(extents[0]), float(extents[1]), float(extents[2])],
            "local_bounds": bounds.tolist()}


def dims_relative_error(achieved, target):
    achieved = np.asarray(achieved, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return ((achieved - target) / np.maximum(target, 1e-9)).tolist()


def check_glb_magic(path):
    try:
        with open(path, "rb") as file:
            return file.read(4) == b"glTF"
    except OSError:
        return False


def load_catalog(path):
    if not path or not Path(path).is_file():
        return None
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def bake_into_sam3d(parts, size_m, target_local_extents, target_local_bounds, yaw_degrees=0.0):
    """Scale/rotate parts into the SAM3D local frame and align their bbox.

    Returns (A, baked_parts) where A is the canonical -> SAM3D-local transform
    and baked_parts are already expressed in that local frame.
    """
    matrix = sam3d_local_transform(size_m, target_local_extents, yaw_degrees)
    baked = bake_parts(parts, matrix)
    translation = align_to_target_bbox(baked, target_local_bounds)
    final = translation @ matrix
    return final, bake_parts(parts, final)
