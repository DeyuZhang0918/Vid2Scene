"""Create an optional lighting preview from measured fixture and opening positions."""

import json
from pathlib import Path

import numpy as np

from src.room_wall_segments import wall_segments


def _nearest_wall(xy, walls):
    result = []
    for wall in walls.values():
        start, end = np.asarray(wall["start"]), np.asarray(wall["end"])
        edge = end - start
        t = np.clip((xy - start) @ edge / (edge @ edge), 0., 1.)
        point = start + t * edge
        result.append((np.linalg.norm(point - xy), point, np.asarray(wall["inward"])))
    if not result:
        raise ValueError("A fixture lighting preview needs a room perimeter")
    _, point, inward = min(result, key=lambda item: item[0])
    return point, inward


def build_capture_rig(scene_dir):
    state = json.loads((Path(scene_dir) / "scene_state.json").read_text())
    room = state["room"]
    walls = wall_segments(room)
    lights = []
    for instance, record in state["objects"].items():
        category = record.get("category", instance.split(":")[0]).lower()
        bounds = np.asarray(record.get("world_bounds"), dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
            continue
        lo, hi = bounds
        center = (lo + hi) / 2.
        extent = hi - lo
        if category == "window":
            wall, direction = _nearest_wall(center[:2], walls)
            location = np.r_[wall + direction * .20, center[2]]
            target = location + np.r_[direction * 1.8, -.48]
            lights.append({
                "anchor": instance, "type": "AREA", "position": location.tolist(), "target": target.tolist(),
                "size_m": [float(max(extent[:2])), float(extent[2])], "watts": 105., "kelvin": 7200.,
                "evidence": "daylight proxy placed on the room side of the measured window",
            })
        elif category in {"floor lamp", "table lamp", "desk lamp"}:
            wall, direction = _nearest_wall(center[:2], walls)
            for label, pad, delta, watts in [("up", .035, .40, 21.), ("down", -.26, -.44, 17.)]:
                location = np.r_[center[:2] + direction * .04, hi[2] + pad]
                target = np.r_[wall + direction * .04, np.clip(hi[2] + delta, .10, room["height"] - .10)]
                lights.append({
                    "anchor": instance, "lobe": label, "type": "SPOT", "position": location.tolist(),
                    "target": target.tolist(), "spot_degrees": 96., "watts": watts, "kelvin": 2800.,
                    "evidence": "warm shade spill estimated from the upper extent of the measured lamp",
                })
    has_daylight = any(light["type"] == "AREA" for light in lights)
    return {
        "label": "Capture-inspired lighting",
        "studio_fill_fraction": .55 if has_daylight else .85 if lights else 1.,
        "world_strength": .57 if has_daylight else .70,
        "exposure": .12 if has_daylight else 0.,
        "lights": lights,
        "parameter_provenance": "World-space anchors are measured; power, spread and temperature are visual priors.",
    }
