"""Auditable reference-image textures for flat artwork on sand3d assemblies."""

from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

from src.replacement.sand3d_asset import GLB_TO_ZUP, load_glb_parts, normalize_parts


TEXTURE_CATEGORIES = {"painting", "picture", "poster", "photograph"}


def crop_generated_object(image_path, output_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    array = np.asarray(image)
    mask = (array.min(axis=2) < 245).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        raise ValueError(f"Reference image has no non-white object: {image_path}")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area = [int(value) for value in stats[largest]]
    if area < 0.01 * image.width * image.height or width < 8 or height < 8:
        raise ValueError(f"Reference object is too small in image: {image_path}")
    margin = 2
    box = (
        max(0, x - margin), max(0, y - margin),
        min(image.width, x + width + margin), min(image.height, y + height + margin),
    )
    cropped = image.crop(box)
    cropped.save(output_path)
    return {
        "source": str(Path(image_path).resolve()),
        "cropped": str(Path(output_path).resolve()),
        "crop_box": list(box),
        "pixels": list(cropped.size),
    }


def add_front_texture(glb_path, reference_image, output_glb, cropped_image):
    parts = load_glb_parts(glb_path, preserve_materials=True)
    normalize_parts(parts)
    lower = np.min([part["mesh"].bounds[0] for part in parts], axis=0)
    upper = np.max([part["mesh"].bounds[1] for part in parts], axis=0)
    epsilon = max(0.00005, float(upper[2] - lower[2]) * 0.0002)
    y = float(lower[1] - epsilon)
    x0, x1 = float(lower[0]), float(upper[0])
    z0, z1 = float(lower[2]), float(upper[2])
    mesh = trimesh.Trimesh(
        vertices=np.array([
            [x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1],
        ], dtype=np.float64),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        process=False,
    )
    with Image.open(cropped_image) as source:
        texture = source.convert("RGB").copy()
    material = trimesh.visual.material.PBRMaterial(
        name="seedream_front_reference",
        baseColorTexture=texture,
        metallicFactor=0.0,
        roughnessFactor=0.72,
        doubleSided=False,
    )
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64),
        material=material,
    )
    scene = trimesh.Scene()
    for index, part in enumerate(parts):
        name = f"sand3d_part_{index}_{part['name']}"
        scene.add_geometry(part["mesh"], geom_name=name, node_name=name)
    scene.add_geometry(mesh, geom_name="reference_front", node_name="reference_front")
    scene.apply_transform(GLB_TO_ZUP.T)
    with Path(output_glb).open("wb") as file:
        file.write(scene.export(file_type="glb"))
    return {
        "part": "reference_front",
        "image": str(Path(cropped_image).resolve()),
        "mapping": "canonical XY crop to full front X/Z rectangle, front -Y",
        "epsilon_m": epsilon,
        "sand3d_geometry_retained": True,
    }


def apply_artwork_texture(glb_path, reference_image, output_glb, cropped_image):
    crop = crop_generated_object(reference_image, cropped_image)
    mapping = add_front_texture(glb_path, cropped_image, output_glb, cropped_image)
    return {"crop": crop, "mapping": mapping}
