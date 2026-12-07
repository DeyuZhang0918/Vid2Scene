"""Fit and export shell materials offline from an existing metric Vid2Scene result."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.room_layout import _solid  # noqa: E402
from src.room_material_evidence import gather_evidence, shell_surfaces  # noqa: E402
from src.room_material_glb import ShellGLB, linear_color, validate_and_extract  # noqa: E402
from src.room_material_library import (  # noqa: E402
    DEFAULT_LIBRARY, LIBRARIES, load_candidate, query_materials,
)
from src.room_materials import observed_color, rank_textures, repeat_uv, texture_treatment, wall_bands  # noqa: E402
from src.room_material_trim import apply_trim, detect_trim  # noqa: E402
from src.room_surface_pattern import measure_seams  # noqa: E402
from outputs.review_room_materials import review_materials  # noqa: E402


def _candidate_set(explicit, query, limit, cache, library, fallback=None):
    choices = list(explicit)
    candidates, errors = [], []
    if query:
        matches = query_materials(library, cache, query, limit)
        choices.extend(matches)
        if not matches:
            errors.append({"query": query, "provider": library, "error": "No matching materials"})
    if not choices and fallback:
        choices.append(fallback)
    if fallback and not explicit and choices == [fallback] and not Path(fallback).is_dir():
        raise ValueError(f"Missing source material directory {fallback}; provide a material candidate or query")
    sources = set()
    for spec in dict.fromkeys(choices):
        try:
            candidate = load_candidate(spec, cache, 1.0, library=library)
        except (OSError, ValueError, BadZipFile) as exc:
            errors.append({"candidate": str(spec), "error": str(exc)})
        else:
            if candidate["source"] not in sources:
                sources.add(candidate["source"])
                candidates.append(candidate)
    if choices and not candidates:
        raise ValueError(f"None of the selected materials is available: {errors}")
    return candidates, errors


def _wall_mask(surface, known, bands):
    z = surface.height - (np.arange(len(known)) + .5) / len(known) * surface.height
    valid = np.ones(len(z), dtype=bool)
    for lo, hi in bands:
        valid &= (z < lo) | (z > hi)
    return known & valid[:, None]


def _band_color(walls, evidence, band):
    samples = []
    for wall in walls:
        rgb, known, _ = evidence[wall.name]["fit"]
        in_band = known & ~_wall_mask(wall, known, [band])
        r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
        warm = (r - g >= 15) & (g - b >= 7) & (r > 48) & (r < 220)
        samples.append(rgb[in_band & warm])
    pixels = np.concatenate(samples)
    if len(pixels) < 32:
        raise ValueError("The requested wood band has too few warm shell observations")
    return np.median(pixels, axis=0).astype(int).tolist(), len(pixels)


def _band_treatment(surface, paint, wood, band):
    # A 2D finish at a consistent metric height. The plane geometry is preserved.
    rows = max(256, round(surface.height * 320))
    height = surface.height
    zs = height - (np.arange(rows) + .5) * height / rows
    active = (zs >= band[0]) & (zs <= band[1])
    color = np.broadcast_to(np.asarray(paint, np.uint8), (rows, 32, 3)).copy()
    rough = np.full(color.shape[:2], 222, np.uint8)
    edges = np.minimum(np.abs(zs - band[1]), np.abs(zs - band[0]))
    # A shallow tone change at the trim edge helps the transition read at room scale.
    tone = np.where(edges[active] < .009, .75, 1.)[:, None, None]
    color[active] = np.clip(np.array(wood)[None, None, :] * tone, 0, 255).astype(np.uint8)
    rough[active] = 150
    return {"asset": "paint_with_wood_band", "base_color": color, "rough_map": rough,
            "roughness": 1., "clamp_uv": True}


def _coverage(entry, split):
    return float(entry[split][1].sum() / entry["valid_grid"].sum())


def _surface_options(surface, entry, candidates, shared_wall, band, band_color, floor_pattern,
                     review, fit_seams, regions):
    rgb, known, counts = entry["fit"]
    coverage = _coverage(entry, "fit")
    bands = [band] if band else [zone["z_m"] for zone in regions]
    clean = _wall_mask(surface, known, bands) if surface.kind == "wall" and bands else known
    color = observed_color(rgb, clean)
    report = {"nodes": surface.nodes, "kind": surface.kind, "size_m": [surface.width, surface.height],
              "fit_coverage": round(coverage, 4), "heldout_coverage": round(_coverage(entry, "heldout"), 4),
              "median_observations": float(np.median(counts[known])) if np.any(known) else 0.,
              "observed_base_srgb": color}
    if surface.kind == "wall":
        report["observed_height_bands"] = wall_bands(rgb, known, surface)
        # Soft pooling prevents differently lit sections of one paint from becoming different colors.
        if shared_wall is not None:
            if color is None or coverage < .12:
                color = shared_wall
                report["base_color_source"] = "shared_wall_low_coverage_fallback"
            else:
                color = np.rint(.35 * np.asarray(color) + .65 * np.asarray(shared_wall)).astype(int).tolist()
                report["base_color_source"] = "observed_wall_and_shared_paint"
    min_coverage = {"floor": .10, "wall": 0., "ceiling": .18}[surface.kind]
    if color is None or coverage < min_coverage:
        return [(None, {**report, "status": "retained_source_low_coverage"})]
    status = "applied" if surface.nodes else "evidence_only_no_mesh"
    if band and surface.kind == "wall":
        treatment = _band_treatment(surface, color, band_color, band)
        recipe = {"asset": treatment["asset"], "base_srgb": color, "band_z_m": band, "band_base_srgb": band_color}
    elif candidates and coverage >= .10:
        observed = None
        if fit_seams and surface.kind == "floor":
            lightness = cv2.cvtColor(rgb.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)[..., 0]
            observed = measure_seams(lightness, clean, (surface.width, surface.height), floor_pattern)
            report["observed_seams"] = observed
        ranked = rank_textures(
            surface, rgb, clean, candidates, color, floor_pattern if surface.kind == "floor" else "repeat",
            observed=observed,
        )
        if review and surface.kind == "wall":
            donor, best = ranked[0]
            subdued = {**best, "low_frequency_strength": .30, "normal_scale": .14}
            proposals = [*ranked[:2], (donor, subdued)]
        elif review:
            contrast = [entry for entry in ranked if entry[1]["uv_fit"] == "contrast"]
            measured = [entry for entry in ranked if entry[1]["uv_fit"] == "measured_seams"]
            # Always render both geometry-driven and texture-only options when available.
            proposals = contrast[:1] + measured[:1] + contrast[1:3 - len(measured[:1])]
        else:
            proposals = ranked[:1]
        return [(texture_treatment(donor, recipe),
                 {**report, **recipe, "status": status, "candidate_scores": [r for _, r in ranked]})
                for donor, recipe in proposals]
    else:
        treatment = {"asset": "matte_paint", "color": color, "roughness": .89 if surface.kind == "wall" else .94}
        recipe = {"asset": treatment["asset"], "base_srgb": color, "roughness": treatment["roughness"]}
    return [(treatment, {**report, **recipe, "status": status})]


def _preview_frames(evidence, frame_residue=2, limit=8):
    floor = evidence["floor"]["frames"]
    frames = sorted({f for entry in evidence.values() for f in entry["frames"] if f % 5 == frame_residue})
    picked = []
    for segment in np.array_split(frames, min(limit, len(frames))) if frames else []:
        frame = max(segment, key=lambda value: floor.get(value, 0.) * 2
                    + sum(entry["frames"].get(value, 0.) for entry in evidence.values()))
        picked.append(int(frame))
    return picked


def write_fitted_materials(original, path, surfaces, selected, *, save_maps=False, fitting_scale=1.):
    path = Path(path)
    glb = ShellGLB(original)
    for surface in surfaces:
        treatment, report = selected[surface.name]
        if treatment is None or not surface.nodes:
            continue

        def map_uv(world):
            relative = world * fitting_scale - surface.origin
            xy = np.stack((relative @ surface.u, relative @ surface.v), axis=-1)
            if treatment.get("clamp_uv"):
                return xy / [surface.width, surface.height]
            return repeat_uv(xy, report["uv_rotation_degrees"], report["tile_m"], report.get("uv_offset", (0., 0.)))

        glb.apply_surface(surface, treatment, map_uv)
        if save_maps and "base_color" in treatment:
            cv2.imwrite(str(path.parent / f"{surface.name}_base_color.png"),
                        cv2.cvtColor(treatment["base_color"], cv2.COLOR_RGB2BGR))
    glb.write(path)
    return glb.modified_nodes


def rebuild(args):
    source = args.scene_dir.resolve()
    destination = args.output_dir.resolve()
    if destination == source or destination in source.parents:
        raise ValueError("Material experiments need a separate output directory")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Use a fresh output directory: {destination}")
    state = json.loads((source / "scene_state.json").read_text())
    if state.get("length_unit") != "meter":
        raise ValueError("Select an already metric-calibrated source scene")
    fit_shell_materials(args, source, destination, state, source / "final_scene.glb")


def fit_shell_materials(args, source, destination, state, original, *, fitting_scale=1., render_source=None):
    """Fit in metric space while exporting UVs in the input geometry's coordinate frame."""
    if not np.isfinite(fitting_scale) or fitting_scale <= 0:
        raise ValueError("Material fitting requires a positive finite metric scale")
    surfaces, footprint = shell_surfaces(state["room"])
    surfaces = [replace(surface, origin=surface.origin * fitting_scale, width=surface.width * fitting_scale,
                        height=surface.height * fitting_scale) for surface in surfaces]
    if args.wood_band and args.wood_band[1] >= state["room"]["height"] * fitting_scale:
        raise ValueError("The wood band must fit below the ceiling")
    cache = args.cache_dir.resolve() if args.cache_dir else destination.parent / "material_cache"
    source_floor = state["room"].get("floor_material")
    floor, floor_errors = _candidate_set(
        args.floor_candidate, args.floor_query, args.query_limit, cache, args.material_library,
        str(ROOT / source_floor) if source_floor else None,
    )
    wall, wall_errors = _candidate_set(
        args.wall_candidate, args.wall_query, args.query_limit, cache, args.material_library,
    )
    if not floor:
        raise ValueError("Provide a floor material directory, asset ID or ambientCG query")
    evidence = gather_evidence(source, surfaces, footprint * fitting_scale, destination / "evidence",
                               args.pixels_per_meter, reserve_review=args.review_materials,
                               observe_trim=args.detect_trim, fitting_scale=fitting_scale)
    walls = [surface for surface in surfaces if surface.kind == "wall"]
    trim, trim_proposals = detect_trim(walls, evidence) if args.detect_trim else ({}, [])
    wood = load_candidate(args.trim_candidate, cache, 1., library=args.material_library) if (
        args.trim_candidate and any(zone["style"] == "wood" for values in trim.values() for zone in values)
    ) else None
    colors = []
    for surface in walls:
        entry = evidence[surface.name]
        rgb, known, _ = entry["fit"]
        if _coverage(entry, "fit") >= .15:
            bands = [args.wood_band] if args.wood_band else [
                zone["z_m"] for zone in trim.get(surface.name, [])
            ]
            color = observed_color(rgb, _wall_mask(surface, known, bands))
            if color is not None:
                colors.append(color)
    shared_wall = np.median(colors, axis=0).astype(int).tolist() if colors else None
    band_color, band_count = _band_color(walls, evidence, args.wood_band) if args.wood_band else (None, 0)
    options = {}
    for surface in surfaces:
        chosen = floor if surface.kind == "floor" else wall if surface.kind == "wall" else []
        regions = trim.get(surface.name, [])
        ranked = _surface_options(
            surface, evidence[surface.name], chosen, shared_wall, args.wood_band, band_color, args.floor_pattern,
            args.review_materials, args.fit_seams, regions,
        )
        options[surface.name] = [
            (apply_trim(surface, treatment, recipe, regions, wood),
             {**recipe, "trim_regions": regions} if regions else recipe)
            for treatment, recipe in ranked
        ]

    def export_variant(path, variant):
        selected = {name: values[min(variant, len(values) - 1)] for name, values in options.items()}
        write_fitted_materials(original, path, surfaces, selected, fitting_scale=fitting_scale)

    review = None
    if args.review_materials:
        keys = ("asset", "provider", "tile_m", "uv_rotation_degrees", "uv_fit", "uv_offset",
                "pattern_strength", "low_frequency_strength", "normal_scale", "fit_coverage")
        review_options = {
            name: [{key: report[key] for key in keys if key in report} for _, report in choices]
            for name, choices in options.items()
        }
        review = review_materials(render_source or source, destination / "review", review_options,
                                  _preview_frames(evidence, frame_residue=1, limit=4),
                                  export_variant, args.codex_bin)
    choices = review["choices"] if review else {}
    selected = {name: values[choices.get(name, {}).get("variant", 0)] for name, values in options.items()}
    reports = {name: report for name, (_, report) in selected.items()}
    new_glb = destination / "final_scene.glb"
    modified_nodes = write_fitted_materials(original, new_glb, surfaces, selected, save_maps=True,
                                           fitting_scale=fitting_scale)
    added_ceiling = None
    ceiling_report = reports["ceiling"]
    if args.complete_ceiling and ceiling_report["status"] == "evidence_only_no_mesh":
        height = float(state["room"]["height"])
        thickness = float(state["room"]["floor_thickness"])
        ceiling_matte = trimesh.visual.material.PBRMaterial(
            name="ceiling_observed_paint", baseColorFactor=[*linear_color(ceiling_report["base_srgb"]), 1.],
            roughnessFactor=ceiling_report["roughness"], metallicFactor=0.,
        )
        added_ceiling = _solid(footprint, height, height + thickness, ceiling_matte, 1.)
        ceiling_report["shell_only_ceiling"] = {"bottom_z_m": height * fitting_scale,
                                               "thickness_m": thickness * fitting_scale}
    verification = validate_and_extract(original, new_glb, {name for s in surfaces for name in s.nodes},
                                        destination / "room_shell.glb", added_ceiling=added_ceiling)
    libraries_used = {item["provider"] for item in reports.values()
                      if item.get("status") == "applied" and item.get("provider")}
    trim_source = {key: wood[key] for key in ("asset", "provider", "source")} if wood else None
    if trim_source:
        libraries_used.add(trim_source["provider"])
    libraries_used = sorted(libraries_used)
    report = {
        "source_scene": str(source), "source_revision": state["revision"], "source_glb": str(original),
        "render_source": str(render_source or source),
        "fitting_scale": fitting_scale,
        "material_library": args.material_library, "material_libraries_used": libraries_used,
        "polyhaven_credit": "Textures from Poly Haven (https://polyhaven.com)" if "polyhaven" in libraries_used else None,
        "pixels_per_meter": args.pixels_per_meter,
        "fit_split": "frame_id % 5 not in (1, 2)" if args.review_materials else "frame_id % 5 != 2",
        "material_review": review,
        "heldout_split": "frame_id % 5 == 2", "comparison_frames": _preview_frames(evidence),
        "warning": "Colors are image-appearance estimates under capture lighting. Roughness and normal maps are priors.",
        "shared_wall_srgb": shared_wall, "wood_band_observed_pixels": band_count,
        "trim": {"regions": trim, "proposals": trim_proposals, "wood_material": trim_source},
        "material_lookup_errors": floor_errors + wall_errors, "surfaces": reports,
        "modified_shell_nodes": modified_nodes, **verification,
    }
    (destination / "room_material_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({"output": str(destination), "comparison_frames": report["comparison_frames"],
                      "material_library": report["material_library"], "material_libraries_used": libraries_used,
                      "polyhaven_credit": report["polyhaven_credit"],
                      "surfaces": {key: [item["status"], item.get("asset"), item["fit_coverage"]]
                                   for key, item in reports.items()}, **verification}, indent=2))
    return surfaces, selected, report


def add_fit_options(parser):
    parser.add_argument("--material-library", choices=LIBRARIES, default=DEFAULT_LIBRARY,
                        help="Library for online queries and unqualified asset IDs (default: %(default)s)")
    parser.add_argument("--floor-candidate", action="append", default=[], metavar="ASSET_ID_OR_DIR")
    parser.add_argument("--floor-query", help="Keyword query in the selected material library")
    parser.add_argument("--floor-pattern", choices=("repeat", "carpet_tiles"), default="repeat")
    parser.add_argument("--fit-seams", action="store_true",
                        help="Use measured tile or plank pitch, direction and phase when supported")
    parser.add_argument("--wall-candidate", action="append", default=[], metavar="ASSET_ID_OR_DIR")
    parser.add_argument("--wall-query", help="Keyword query in the selected material library")
    parser.add_argument("--review-materials", action="store_true",
                        help="Render shortlisted materials and use a bounded Codex review on separate frames")
    parser.add_argument("--codex-bin", default="codex", help="Codex CLI for material review")
    parser.add_argument("--wood-band", nargs=2, type=float, metavar=("Z_BOTTOM", "Z_TOP"),
                        help="Apply a measured horizontal trim band using the observed warm color")
    parser.add_argument("--detect-trim", action="store_true",
                        help="Detect supported per-wall rails and skirting from the lower wall evidence")
    parser.add_argument("--trim-candidate", metavar="ASSET_ID_OR_DIR",
                        help="Material donor for detected wood regions")
    parser.add_argument("--complete-ceiling", action="store_true",
                        help="Add a well-observed missing ceiling to the shell-only GLB at the measured height")
    parser.add_argument("--query-limit", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--pixels-per-meter", type=int, default=80)


def parse_fit_options(parser, argv=None):
    args = parser.parse_args(argv)
    if not 20 <= args.pixels_per_meter <= 200:
        parser.error("--pixels-per-meter must be between 20 and 200")
    if args.wood_band and (not 0 <= args.wood_band[0] < args.wood_band[1]
                           or args.wall_candidate or args.wall_query or args.detect_trim):
        parser.error("--wood-band requires increasing heights, default wall paint and no automatic trim")
    if args.trim_candidate and not args.detect_trim:
        parser.error("--trim-candidate requires --detect-trim")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    add_fit_options(parser)
    args = parse_fit_options(parser)
    cv2.setNumThreads(1)
    rebuild(args)


if __name__ == "__main__":
    main()
