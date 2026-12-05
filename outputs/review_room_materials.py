"""Bounded visual review of pre-rendered material variants on separate review frames."""

from hashlib import sha256
import json

import numpy as np
from PIL import Image, ImageDraw

from outputs.compare_room_materials import _render
from src.agent_backend import make_json_client


def validate_choices(response, options):
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != len(options):
        raise ValueError("The review must choose exactly one variant per reviewable surface")
    selected = {}
    for choice in choices:
        if not isinstance(choice, dict):
            raise ValueError("A material choice must be a JSON object")
        name = choice.get("surface")
        variant = choice.get("variant")
        reason = choice.get("reason")
        if (name not in options or name in selected or type(variant) is not int
                or not 0 <= variant < len(options[name]) or not isinstance(reason, str) or not reason.strip()):
            raise ValueError(f"Invalid material choice: {name!r}, {variant!r}")
        selected[name] = {"variant": variant, "reason": reason}
    return selected


def _contact_sheet(source, frame, index, renders, path, evidence, reviewable):
    with Image.open(source / "color" / f"{frame}.jpg") as image:
        size = (380, round(380 * image.height / image.width))
    paths = [source / "color" / f"{frame}.jpg", *(folder / f"{index:04d}.png" for folder in renders)]
    canvas = Image.new("RGB", (size[0] * len(paths), size[1] + 28), "white")
    draw = ImageDraw.Draw(canvas)
    for col, image_path in enumerate(paths):
        draw.text((6 + col * size[0], 7), "Capture" if col == 0 else f"Variant {col - 1}", fill="black")
        with Image.open(image_path) as image:
            canvas.paste(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), (col * size[0], 28))
    with np.load(evidence / f"review_{frame:04d}.npz") as masks:
        for name in reviewable:
            if name not in masks.files:
                continue
            mask = masks[name]
            yy, xx = np.nonzero(mask)
            if len(xx) < 150:
                continue
            nearest = np.argmin((xx - np.median(xx)) ** 2 + (yy - np.median(yy)) ** 2)
            px = min(size[0] - 90, round(xx[nearest] * size[0] / mask.shape[1]))
            py = min(size[1] + 9, 28 + round(yy[nearest] * size[1] / mask.shape[0]))
            bound = draw.textbbox((px + 3, py + 2), name)
            draw.rectangle((px, py, max(px + 26, bound[2] + 3), py + 16), fill="#283341")
            draw.text((px + 3, py + 2), name, fill="white")
    canvas.save(path, quality=94)
    return canvas


def _reference_sheet(evidence, folder, reviewable):
    width, height = 385, 300
    ortho = Image.new("RGB", (width * min(3, len(reviewable)), height * ((len(reviewable) + 2) // 3)), "#ededed")
    draw = ImageDraw.Draw(ortho)
    for index, name in enumerate(reviewable):
        x, y = index % 3 * width, index // 3 * height
        draw.text((x + 8, y + 8), f"Fit reference - {name} (dark = unseen)", fill="black")
        with Image.open(evidence / f"{name}_fit.png") as image:
            image.thumbnail((width - 14, height - 35), Image.Resampling.LANCZOS)
            ortho.paste(image.convert("RGB"), (x + 7, y + 26))
    path = folder / "fit_orthographic_references.jpg"
    ortho.save(path, quality=94)
    return ortho, path


def review_materials(source, folder, options, frames, export_variant, codex_bin):
    variants = max(map(len, options.values()))
    reviewable = {name: records for name, records in options.items() if len(records) > 1}
    if not reviewable or not frames:
        return {"status": "skipped_no_reviewable_evidence", "choices": {}, "frames": frames}
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(source / "color" / "0.jpg") as image:
        size = (640, max(2, 2 * round(320 * image.height / image.width)))
    renders = []
    for variant in range(variants):
        glb = folder / f"variant_{variant}.glb"
        export_variant(glb, variant)
        renders.append(_render(source, glb, frames, size, folder / f"variant_{variant}.mp4", 16, "auto"))
    images = []
    sheets = []
    evidence = folder.parent / "evidence"
    for index, frame in enumerate(frames):
        path = folder / f"review_frame_{frame:04d}.jpg"
        images.append(_contact_sheet(source, frame, index, renders, path, evidence, reviewable))
        sheets.append({"frame": frame, "path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()})
    ortho, path = _reference_sheet(evidence, folder, reviewable)
    images.append(ortho)
    sheets.append({"role": "fit_orthographic_references", "path": str(path),
                   "sha256": sha256(path.read_bytes()).hexdigest()})
    try:
        client = make_json_client("codex", folder / "agent", codex_bin=codex_bin, timeout=200, max_retries=2)
        response = client.complete_json(
            "You are a room material reviewer. Assess only material appearance, keeping lighting and geometry fixed.",
            "Each attached sheet shows the real capture followed by rendered variants 0, 1 and (if present) 2 "
            "at the same camera. For each reviewable surface, pick one of its listed variant indices. "
            "Use the wall location descriptions to distinguish walls. Prefer the captured material class, "
            "board or checker width, alignment, weave and restrained mottling. Do not compensate for a "
            "cast shadow or a lamp hotspot by choosing a stained texture. Keep variant 0 when evidence "
            "is ambiguous or when the tested variants look equivalent. Explain the visible reason "
            "briefly. The validated numeric parameters are already encoded in the offered choices. "
            "The last image shows the fitting orthos for context.\n"
            + json.dumps(reviewable, ensure_ascii=False),
            images=images, max_tokens=2200, task="room_material_review",
        )
        selected = validate_choices(response, reviewable)
        result = {"status": "reviewed", "choices": selected, "response": response}
    except (OSError, RuntimeError, ValueError, AttributeError) as error:
        result = {"status": "retained_fit_after_review_failure", "choices": {}, "failure": str(error)}
    result.update(frames=frames, sheets=sheets, variants=variants)
    (folder / "material_review.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result
