"""Repair unsupported room-boundary fallbacks that exclude captured cameras."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.room_structure import (  # noqa: E402
    RoomBoundsConfig,
    camera_centers_from_extrinsics,
    constrain_fallback_room_bounds,
)
from src.scene_agent.evaluate import validate_revision  # noqa: E402
from src.scene_agent.revisions import SceneRevisionStore  # noqa: E402
from src.scene_agent.state import read_json, write_json_atomic  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    parser.add_argument("--clearance", type=float, default=None,
                        help="Camera clearance in current scene units; defaults to the estimator value times the metric scale")
    parser.add_argument("--accept", action="store_true", help="Accept immediately after deterministic validation")
    args = parser.parse_args()
    store = SceneRevisionStore(args.scene_dir)
    state = store.current()
    if (state.get("room") or {}).get("footprint_xy"):
        raise ValueError("AABB camera-bound repair cannot modify a fitted room perimeter")
    if (state.get("room") or {}).get("camera_containment"):
        raise ValueError("The current revision already has a room-camera containment repair")
    source_report = read_json(store.scene_dir / "room_bounds_estimate.json", {}) or {}
    source_sides = source_report.get("sides") or {}
    fallback_sides = [
        side for side, record in source_sides.items() if record.get("source") == "floor_fallback"
    ]
    if not fallback_sides:
        raise ValueError("No original floor-fallback wall is available for camera repair")
    paths = sorted(
        (store.scene_dir / "extrinsics").glob("*.txt"), key=lambda path: int(path.stem),
    )
    extrinsics = np.stack([np.loadtxt(path) for path in paths])
    centers = camera_centers_from_extrinsics(extrinsics)
    factor = float(state.get("metric_scale_factor") or 1.0)
    clearance = args.clearance if args.clearance is not None else RoomBoundsConfig().camera_clearance * factor
    bounds = np.asarray(state["room"]["floor_xy_bounds"], dtype=np.float64)
    lo, hi, containment = constrain_fallback_room_bounds(
        bounds[0], bounds[1], source_sides, centers, clearance,
    )
    if not containment["adjustments"]:
        print(json.dumps({"status": "no_adjustment", "containment": containment}, indent=2))
        return 0
    expected = np.stack([lo, hi])
    patch = {
        "base_revision": state["revision"],
        "author": "room_camera_containment_repair",
        "operations": [{
            "op": "repair_fallback_room_bounds",
            "fallback_sides": fallback_sides,
            "clearance": float(clearance),
            "expected_bounds": expected.tolist(),
            "reason": "Unsupported floor-fallback walls must not separate captured cameras from the room interior",
        }],
    }
    candidate = store.create(patch)
    for instance_id, record in candidate["objects"].items():
        previous = state["objects"][instance_id]
        if not np.allclose(record["canonical_to_world"], previous["canonical_to_world"], atol=1e-8, rtol=0):
            raise ValueError(f"Room repair unexpectedly changed the object transform: {instance_id}")
        if not np.allclose(record["world_bounds"], previous["world_bounds"], atol=2e-6, rtol=0):
            raise ValueError(f"Room repair unexpectedly changed the object bounds: {instance_id}")
    validation = validate_revision(store.scene_dir, candidate["revision"], mask_iou=False)
    report = {
        "revision": candidate["revision"],
        "base_revision": state["revision"],
        "accepted": False,
        "previous_bounds": bounds.tolist(),
        "bounds": expected.tolist(),
        "containment": containment,
        "object_transforms_unchanged": True,
        "camera_extrinsics_changed": False,
        "rebuilt_geometry": ["floor", "wall_*"],
        "validation": validation,
    }
    revision_report = store.revision_path(candidate["revision"]) / "room_camera_repair.json"
    write_json_atomic(revision_report, report)
    if not validation["ok"]:
        raise ValueError(f"Room-camera revision failed validation; see {revision_report}")
    if args.accept:
        store.accept(candidate["revision"], validation)
        report["accepted"] = True
        write_json_atomic(revision_report, report)
        write_json_atomic(store.scene_dir / "room_bounds_camera_containment.json", report)
    print(json.dumps({
        "revision": candidate["revision"],
        "accepted": args.accept,
        "previous_bounds": bounds.tolist(),
        "bounds": expected.tolist(),
        "adjustments": containment["adjustments"],
        "validation_ok": validation["ok"],
        "report": str(revision_report),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
