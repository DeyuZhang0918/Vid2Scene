import json
import re
import shutil
import tempfile
from pathlib import Path

from src.agent_backend import CodexRunner, SCHEMAS


CATEGORY_GRANULARITY_GUIDANCE = (
    "Use the most general useful category: chair covers office chair, table covers desk, "
    "and bag covers backpack."
)


# Room-structure categories are intentionally excluded from the object
# registry: doors, windows, wall panels, trim, etc. are part of the room shell
# and will be reconstructed by a dedicated room-structure stage later.  The
# LLM prompt asks for this too, but this deterministic filter guarantees that
# a stray suggestion (or a synonym) never reaches SAM3/SAM3D/Stage 3.5.
_STRUCTURAL_CATEGORY_PATTERNS = (
    re.compile(r"\b(door|doors|doorframe|doorframes|window|windows|windowframe|windowframes)\b"),
    re.compile(r"\b(baseboard|baseboards|molding|moldings|moulding|mouldings|trim|trims|casing|casings|ledge|ledges|handrail|handrails|railing|railings)\b"),
    re.compile(r"^wall\s+(panel|panels|section|sections|segment|segments|surface|surfaces)$"),
    re.compile(r"^(wall|walls|floor|floors|ceiling|ceilings|partition|partitions|pillar|pillars|column|columns|stair|stairs|stairway|staircase|arch|archway|archways)$"),
)


def normalize_category(category):
    """Lowercase and collapse whitespace/punctuation into single spaces."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(category).strip().lower()).split())


def is_structural_category(category):
    """True for room-shell categories that must not become independent assets."""
    normalized = normalize_category(category)
    if not normalized:
        return False
    return any(pattern.search(normalized) for pattern in _STRUCTURAL_CATEGORY_PATTERNS)


_DISCOVERY_PROMPT = f"""You build an open-vocabulary category list for indoor 3D asset generation.
Inspect the ordered visual evidence as multiple views of one scene. Include independently useful assets such
as furniture, movable objects, and wall-mounted boards and artwork. An object can be cropped or occluded in
every individual frame. Include its category when views together make the whole object identifiable. Ignore
reflections, screen content, and parts of larger objects.

Exclude fixed room structure including doors, windows, walls, floors, ceilings, panels and trim, as well as
floor coverings and small fixtures. Use short, common English names suitable as SAM3 text prompts. Merge
synonyms and overlapping parent and child classes. {CATEGORY_GRANULARITY_GUIDANCE}
Return one JSON object with a new_categories array of strings.
"""


def _stage_source(source, workspace):
    if source.is_file():
        suffix = source.suffix.lower()
        clip = workspace / (f"clip{suffix}" if re.fullmatch(r"\.[a-z0-9]+", suffix) else "clip")
        shutil.copyfile(source, clip)
        instruction = (
            f"Your sole input is the original local video ./{clip.name}. Use local tools such as ffprobe and ffmpeg "
            "to extract and inspect visual evidence. Cover the whole timeline and sample more densely where "
            "an object is briefly visible or cropped."
        )
        return "video", instruction

    if not source.is_dir():
        raise ValueError(f"Expected a video file or frame directory: {source}")
    frames = [path for path in source.iterdir() if path.is_file() and path.suffix in {".jpg", ".jpeg", ".png"}]
    if not frames:
        raise ValueError(f"No image files found in directory: {source}")
    frame_dir = workspace / "frames"
    frame_dir.mkdir()
    for frame in frames:
        shutil.copyfile(frame, frame_dir / frame.name)
    return "frame_directory", (
        f"Your sole input is ./frames, containing {len(frames)} source images. Treat numeric filename "
        "indices as temporal order. Choose how to inspect the full sequence using local tools."
    )


def _parse_categories(text):
    response = json.loads(text)
    if not isinstance(response, dict) or set(response) != {"new_categories"}:
        raise ValueError("Expected an object with a new_categories field")
    values = response["new_categories"]
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError("Expected new_categories to be an array of strings")
    categories = {}
    for value in values:
        category = " ".join(value.lower().split())
        if category and len(category) <= 80 and not is_structural_category(category):
            categories.setdefault(category.casefold(), category)
    if not categories:
        raise ValueError("Codex did not discover any usable object categories")
    return list(categories.values())


def discover_categories(input_path, output_dir, *, codex_bin="codex"):
    """Run Codex on the source media and save the SAM3 category list and logs."""
    source = Path(input_path).resolve(strict=True)
    output_dir = Path(output_dir).resolve()
    log_root = output_dir / "agent_calls"
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = Path(tempfile.mkdtemp(prefix="discovery_", dir=log_root))
    runner = CodexRunner(codex_bin)
    # Keep the agent outside the repository so project notes cannot supply scene categories.
    with tempfile.TemporaryDirectory(prefix="vid2scene_discovery_", dir="/tmp") as tmp:
        workspace = Path(tmp)
        input_kind, instructions = _stage_source(source, workspace)
        prompt = (
            f"{_DISCOVERY_PROMPT}\n{instructions} Use only this input as visual evidence. "
            "Write any intermediate files in your current working directory."
        )
        for attempt in range(3):
            result = runner.run(
                workspace, prompt, tag="discovery", schema=SCHEMAS["discovery"],
                output_dir=log_dir / f"attempt{attempt}",
            )
            if not result["completed"]:
                last_error = "Codex did not complete the discovery task"
                continue
            try:
                categories = _parse_categories(Path(result["final_message_path"]).read_text(encoding="utf-8"))
            except (ValueError, OSError) as error:
                last_error = str(error)
                continue
            report = {
                "categories": categories,
                "backend": runner.backend,
                "model": runner.model,
                "input_kind": input_kind,
                "input_path": str(source),
                "logs": str(log_dir.relative_to(output_dir)),
            }
            report_path = log_dir / "discovered_categories.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            report_path.replace(output_dir / "discovered_categories.json")
            return categories
    raise RuntimeError(f"Category discovery failed: {last_error}. See {log_dir}")
