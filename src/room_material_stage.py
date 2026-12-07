"""Prepare a fitted shell and captured-camera context before object generation."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import trimesh

from outputs.compare_room_materials import _render
from outputs.rebuild_room_materials import add_fit_options, fit_shell_materials, parse_fit_options
from outputs.rebuild_room_materials import write_fitted_materials
from src.replacement.sand3d_asset import GLB_TO_ZUP
from src.room_material_evidence import Surface


def read_fit_options(path, codex_bin="codex"):
    argv = json.loads(Path(path).read_text())
    if not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
        raise ValueError("Room material config must be a JSON list of offline fitter arguments")
    parser = argparse.ArgumentParser(prog="room material config", allow_abbrev=False)
    add_fit_options(parser)
    parser.set_defaults(codex_bin=codex_bin)
    return parse_fit_options(parser, argv)


def fit_provisional_shell(source, folder, meshes, floor_info, wall_info, options, fitting_scale):
    """Export the frozen shell with the same surface IDs the final exporter uses."""
    source, folder = Path(source).resolve(), Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    cameras = folder / "capture_cameras"
    cameras.mkdir()
    for name in ("color", "intrinsics"):
        (cameras / name).symlink_to(source / name, target_is_directory=True)
    # The final metric transaction replaces the source extrinsics in place.
    shutil.copytree(source / "extrinsics", cameras / "extrinsics")
    room = {
        "nodes": dict.fromkeys(meshes), "height": wall_info["height_m"],
        "floor_xy_bounds": floor_info["xy_bounds"], "floor_thickness": floor_info["thickness_m"],
        "floor_material": floor_info["material_directory"],
    }
    if "footprint_xy" in wall_info:
        room.update(footprint_xy=wall_info["footprint_xy"], wall_segments=wall_info["walls"])
    shell = trimesh.Scene()
    for name, mesh in meshes.items():
        shell.add_geometry(mesh, geom_name=name, node_name=name, transform=GLB_TO_ZUP.T)
    original = folder / "base_shell.glb"
    shell.export(original)
    fit = fit_shell_materials(options, source, folder, {"room": room, "revision": "pre_sam3d"},
                              original, fitting_scale=fitting_scale, render_source=cameras)
    save_shell_fit(folder, fit)
    return fit


def render_shell_references(folder, frame_ids):
    frames = sorted(set(frame_ids))
    if not frames:
        return {}
    folder = Path(folder).resolve()
    source = folder / "capture_cameras"
    with Image.open(source / "color" / f"{frames[0]}.jpg") as image:
        size = (592, max(2, 2 * round(296 * image.height / image.width)))
    images = _render(source, folder / "room_shell.glb", frames, size,
                     folder / "object_context.mp4", 16, "auto")
    return {frame: images / f"{index:04d}.png" for index, frame in enumerate(frames)}


def save_shell_fit(folder, fit):
    """Keep the selected recipes and PBR maps available for subsequent wall rebuilds."""
    surfaces, selected, report = fit
    maps, entries = {}, []
    for surface in surfaces:
        treatment, recipe = selected[surface.name]
        if treatment is None:
            continue
        basis = asdict(surface)
        basis = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in basis.items()}
        settings, map_ids = {}, {}
        for key, value in treatment.items():
            if isinstance(value, np.ndarray):
                map_ids[key] = f"map_{len(maps)}"
                maps[map_ids[key]] = value
            elif key in {"asset", "color", "roughness", "normal_scale", "clamp_uv"}:
                settings[key] = value
        entries.append({"surface": basis, "settings": settings, "maps": map_ids,
                        "uv": {key: recipe[key] for key in ("uv_rotation_degrees", "tile_m", "uv_offset") if key in recipe}})
    np.savez_compressed(folder / "selected_pbr_maps.npz", **maps)
    staged = folder / "selected_materials.tmp"
    staged.write_text(json.dumps({"fitting_scale": report["fitting_scale"], "surfaces": entries}, indent=2))
    staged.replace(folder / "selected_materials.json")


def load_shell_fit(folder):
    path = folder / "selected_materials.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    surfaces, selected = [], {}
    with np.load(folder / "selected_pbr_maps.npz", allow_pickle=False) as maps:
        for entry in report["surfaces"]:
            basis = entry["surface"]
            for key in ("origin", "u", "v", "normal"):
                basis[key] = np.asarray(basis[key], dtype=float)
            surface = Surface(**basis)
            surfaces.append(surface)
            treatment = {**entry["settings"], **{key: maps[name] for key, name in entry["maps"].items()}}
            selected[surface.name] = treatment, entry["uv"]
    return surfaces, selected, report


def apply_shell_fit(glb, wall_info, fit, *, applied_metric_scale=1.):
    surfaces, selected, report = fit
    names = {"floor": ("floor",), "ceiling": ("ceiling",) if "footprint_xy" in wall_info else ()}
    for wall in wall_info["walls"]:
        names[wall["wall_id"]] = tuple(wall.get("nodes") or [piece["name"] for piece in wall["pieces"]])
    surfaces = [replace(surface, nodes=names[surface.name]) for surface in surfaces if names.get(surface.name)]
    if surfaces:
        write_fitted_materials(glb, glb, surfaces, selected,
                               fitting_scale=report["fitting_scale"] / applied_metric_scale)
