# Vid2Scene

Vid2Scene turns a casually captured indoor video (or an ordered sequence of frames) into an **editable, compositional 3D scene**. Instead of a single fused mesh, the exported `final_scene.glb` contains the floor, walls, doors, windows and every furniture object as separate, named, textured assets — each with generative source code, real-frame evidence and audit reports. Scenes can be re-rendered as orbit videos, captured-camera trajectory replays, and side-by-side comparisons against the input video.

> This is a research codebase targeting axis-aligned rectangular rooms with closed doors and windows. Recognition, appearance, layout and metric scale are model estimates, not measurements.

## Architecture at a glance

The pipeline combines multi-view geometry, open-vocabulary segmentation, generative asset modeling and agent-based refinement:

1. **Object discovery.** Codex analyzes the source video, chooses its own frame samples, and returns furniture and decor categories as SAM3 text prompts. For a frame-directory input, Codex analyzes the supplied images.
2. **Geometry, room shell, and tracking.** VGGT-Omega estimates per-frame cameras, depth and world points. SAM3 segments the room shell and tracks furniture plus doors/windows across the reconstruction frames. Point-cloud deduplication and post-SAM3D mesh deduplication merge repeated observations of the same instance.
3. **Unified instance review.** A review agent (DSH headless, with a per-object DeepSeek JSON fallback) checks every candidate against real-frame evidence; only validated explicit rejections are removed.
4. **Editable asset generation.** SAM3D predicts each object's complete mesh and initial pose. Seedream generates three canonical-front candidates from the same cutout/crop evidence; one DSH agent inspects all candidates plus the originals, selects the best, and writes a **sand3d** program that rebuilds the object as named parts with PBR materials. Per-instance failures fall back to the SAM3D mesh.
5. **Alignment and semantic placement.** MASt3R correspondences between real and rendered views refine object poses. The relationship model receives annotated frames and the actual sand3d part lists for visible assets. Semantic rules then align objects with gravity, seat them on real upward-facing surfaces, attach or embed them into walls, and cut real door/window openings. A component-level scene graph records the primary support or attachment and verified secondary contacts.
6. **Optional metric scale.** An isolated MoGe-3 step estimates one global scale factor from ceiling-rich frames and consistently rescales geometry, point cloud, depths and camera translations.
7. **Optional multi-agent optimization.** Visual Critics, a Placement Planner, sand3d Modelers and independent Verifiers repair appearance, geometry and placement in revisioned scenes. The Planner can propose XYZ translation, rotation about all three world axes, and positive absolute asset dimensions. It can confirm floor support and use inferred leaning contacts when planning placement. The validator blocks new or worsened high-confidence physics issues and reports inherited violations for independent visual review. Blocking collision and out-of-room issues are scheduled before appearance work.
8. **Export and rendering.** The Y-up GLB keeps one root node per object and one child per named part. Blender Cycles scripts render orbit videos, captured-camera trajectory replays and input-vs-reconstruction comparisons.

Further reading:

- [docs/workflow_at_a_glance.md](docs/workflow_at_a_glance.md) — concise walkthrough
- [docs/system_overview.md](docs/system_overview.md) — full system description
- [docs/implementation_details.md](docs/implementation_details.md) — data contracts and acceptance rules
- [AGENTS.md](AGENTS.md) — repository map and engineering conventions

## Setup

Run on Linux with CUDA, Conda, and FFmpeg. The pipeline was verified on an RTX 4090 D 24 GB under WSL2. The DeepSeek backend uses the external `dsh` CLI for local agent tasks. Procedural asset generation uses the `sand3d` launcher.

### 1. Clone

```bash
git clone <repository-url>
cd Vid2Scene
git submodule update --init --recursive
```

### 2. Root Conda environment

```bash
conda env create -f environments/default.yml
conda activate Vid2Scene
```

### 3. SAM3D Objects

```bash
cd sam-3d-objects
export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"
pip install -e '.[dev]'
pip install -e '.[p3d]'   # two-step install works around the pytorch3d/pytorch dependency
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
pip install -e '.[inference]'
./patching/hydra
cd ..
```

### 4. SAM3, VGGT-Omega and utilities

```bash
cd sam3 && pip install '.[dev,notebooks,train]' && cd ..
cd vggt-omega && pip install -e . && cd ..
pip install colorcet requests python-dotenv
```

### 5. Checkpoints

Run from the repository root; all paths are repository-relative.

| Path | Source |
| --- | --- |
| `models/VGGT-OMEGA/vggt_omega_1b_512.pt` | Hugging Face `facebook/VGGT-Omega` (gated) |
| `models/SAM3/sam3.pt` | Hugging Face `facebook/sam3` (gated) |
| `models/SAM3D/checkpoints/` (incl. `pipeline.yaml`) | Hugging Face `facebook/sam-3d-objects` (gated) |
| `models/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth` | [NAVER checkpoint URL](https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth) |

Authenticate with the Hugging Face CLI and obtain access to the gated Meta repositories before downloading.

### 6. API keys and CLI authentication

Copy `.env.example` to `.env` and fill in:

- `DEEPSEEK_API_KEY` — relationship inference and the review/placement/verification agents when using the DeepSeek backend (`DEEPSEEK_BASE_URL` defaults to `https://api.deepseek.com`).
- `ARK_API_KEY` — Seedream front-view generation (`ARK_IMAGE_MODEL` defaults to `doubao-seedream-5.5`).

Keys are read only from the environment or the git-ignored `.env` and are never logged.

Install and authenticate the Codex CLI for automatic category discovery. Use `codex login status` to check the login and `--codex_bin` to select a different executable. Codex uses local tools such as FFmpeg to inspect the source video. Supply a category-to-relationship JSON file with `--category_path` to bypass discovery.

### 7. Optional: MoGe-3 metric calibration

MoGe runs in its own isolated environment and is never imported into the root one:

```bash
git submodule update --init MoGe
conda create -n Vid2Scene-MoGe -c conda-forge -y python=3.11 uv
conda run -n Vid2Scene-MoGe uv sync --directory "$PWD/MoGe"
MoGe/.venv/bin/hf download Ruicheng/moge-3-vitg model.pt --local-dir models/MoGe3/moge-3-vitg
```

### Platform notes

- Install `setuptools<81` if SAM3 fails on a missing `pkg_resources`; install ffmpeg with `conda install -c conda-forge ffmpeg`.
- Before building PyTorch3D/gsplat from source, link the Conda CUDA headers into the include path: `ln -sf $CONDA_PREFIX/targets/x86_64-linux/include/* $CONDA_PREFIX/include/`.
- Always run through an activated Conda environment. Invoking the interpreter directly requires `PATH=$CONDA_PREFIX/bin:$PATH`, `CONDA_PREFIX` and `LIDRA_SKIP_INIT=true` to be set explicitly (SAM3D derives `CUDA_HOME` from `CONDA_PREFIX`; `main.py` sets `LIDRA_SKIP_INIT=true` before SAM3D-related imports).

## Quickstart

```bash
python main.py \
  --input_video ./assets/example/hallway.mp4 \
  --output_path ./outputs/hallway_full \
  --max_frames 200 \
  --alignment_radius 2 \
  --alignment_iterations 3
```

- `--input_video` accepts a video file or a directory of lowercase `.jpg`, `.jpeg`, and `.png` frames. `--max_frames` limits the frames used for reconstruction (default 160). Codex chooses its own samples from the original input during discovery.
- Without `--category_path`, Codex discovers categories before VGGT-Omega and SAM3 run. Accepted categories and the path to the discovery logs are written to `discovered_categories.json`. The logs are saved under `agent_calls/discovery_*/`.
- `--floor_material materials/WoodFloor007_2K-PNG --wall_material materials/Wallpaper001A_2K-PNG` adds a textured floor slab and four walls with real door/window openings (walls require the floor option).
- `--metric_scale` applies MoGe-3 metric calibration after export. `--room_material_fit` also uses a scale estimate before SAM3D to fit the provisional shell.
- Useful switches: `--disable_replacement`, `--disable_mesh_dedup`, `--disable_room_structures`, `--alignment_rotation_mode {yaw,full}`, `--default_room_height 2.8`.

The main output is `outputs/<scene>/final_scene.glb` together with per-stage audit artifacts (`replacements/`, `structures/`, `scene_structure_graph.json`, validation reports, and more).

### Fit the room shell before object generation

Use `--room_material_fit room_material_options.json` together with `--metric_scale`,
`--floor_material` and `--wall_material`. The JSON file is a list of the same
options accepted by `outputs/rebuild_room_materials.py`. For a carpeted room with
wood trim, an example is

```json
[
  "--floor-candidate", "ambientcg:Carpet012",
  "--floor-pattern", "carpet_tiles",
  "--fit-seams", "--detect-trim",
  "--trim-candidate", "polyhaven:oak_veneer_01"
]
```

The pipeline estimates scale with MoGe-3 before SAM3D, then uses the offline
fitter on the provisional shell. The fitted shell and saved cameras share the
current reconstruction coordinates. Stage 3.5 receives a render of the fitted
shell from each object's selected capture camera alongside the original
evidence. Initial scene export reuses the selected PBR materials on wall pieces
and floor, including walls cut around final door and window openings. The final
export and camera trajectory receive normal metric calibration afterward. Scene
Agent revisions reuse the saved fit when they rebuild the shell.

`room_material_fit/room_shell.glb` is the fitted provisional shell. Its report
and evidence are compatible with `outputs/compare_room_materials.py`, which
renders the base and fitted shells from matching captured cameras. The fit
configuration and camera snapshots allow the comparison to be repeated after
the metric export.

### Orthogonal wall protrusions and recesses

`main.py` and `outputs/run_stage35_batch.py` default to `--room_layout_mode wall_step`.
When floor and wall materials are enabled, the pipeline uses the reconstructed
point maps, SAM3 masks and camera trajectory before SAM3D to fit separate
rectangular protrusions and recesses, including multiple changes along one wall.
It also supports rectangular corner cuts and extensions that continue one
adjacent wall. The changes must form a single closed orthogonal perimeter that
keeps the observed floor and captured cameras. Install `mapbox-earcut` for the
polygonal shell. Missing triangulation support, insufficient evidence,
incompatible wall thickness, or lost accepted door/window tracks can cause a
rectangular fallback. `room_layout.json` records the decision in `wall_steps`
and the resulting wall IDs, with `wall_step` kept for a single mid-wall edit.

An accepted layout supplies the wall segments for door/window openings,
wall-mounted objects, the semantic graph and scene revisions. The floor and
ceiling share that polygon. Orbit previews show the interior with the ceiling
hidden from the camera. Use `--room_layout_mode rectangular` to explicitly
select the rectangular pipeline. Slanted walls, curved walls and multi-room
layouts are outside the fitter's model.

### Codex agent backend

`--agent_backend codex` selects the Codex CLI for inference and local agent tasks
after category discovery. Codex runs with `gpt-6.2-sol` at `xhigh` and uses the
current Codex login. Seedream candidate generation uses Ark credentials.

```bash
codex login status
python outputs/run_stage35_batch.py --scene all \
  --agent_backend codex --agent-optimize --output_root outputs/codex_batch
```

The backend option also applies to `main.py` and `outputs/run_scene_agents.py`.
It defaults to `deepseek` for those jobs. Automatic category discovery always
uses Codex. The run records Codex turns, model/effort, output schemas, and
successful evidence-tool reads. Asset selection requires tool receipts for
each of the three candidates and the two captured references before applying
the existing selected-image and GLB validation.

### Rendering and optimization tools

```bash
# Cycles orbit video (960x720, 120 frames, 10 fps by default)
python outputs/render_cycles_orbit.py <scene>/final_scene.glb <out.mp4> --device auto

# Captured-camera trajectory replay and input-vs-reconstruction comparison
python outputs/render_cycles_trajectory.py <scene> <out.mp4> --fps 5
python outputs/make_trajectory_comparison.py <scene> <input_video> <out.mp4>

# Optional post-export multi-agent optimization (requires a metric-scaled scene)
python outputs/run_scene_agents.py outputs/<scene> --workers 3 --max-rounds 3 --max-assets-per-round 6

# Full batch pipeline including agents and final videos
python outputs/run_stage35_batch.py --scene all --output_root outputs/<batch> --agent-optimize

# Audit an existing scene without reloading models
python outputs/validate_stage35.py outputs/<scene>

# Rebuild one orthogonal protrusion or recess from a finished scene's cached RGB-D
python outputs/rebuild_room_layout.py outputs/new_batch_agent_pipeline_v1/hallway outputs/hallway_wall_layout
```

Agent optimization defaults to a maximum of three rounds, with up to six
objects per round and three workers. Use `--max-rounds 10` for an existing
metric scene or `--agent-optimize --agent-rounds 10` in the batch runner. The
optimizer can finish early when no actionable candidates are available outside
cooldown. Check `agent_optimization/<run_id>/run_report.json` for the rounds
executed, the accepted revisions, and the final revision.

To let Agents decide who acts next, select `--routing swarm` for an existing
scene. For example, run a bounded optimization from your chosen metric export:

```bash
python outputs/run_scene_agents.py outputs/<scene> --routing swarm \
  --agent-backend codex --max-rounds 10 --max-agent-calls 110 \
  --max-handoffs 60 --max-handoffs-per-object 4 --max-metered-tokens 5000000
```

Critics can request original track evidence or hand work to another role.
Planners can request a rebuild, and independent Verifiers can ask for more
evidence before issuing their final verdict. Handoffs carry the original
track, cited frames, and base revision. The Python coordinator still enforces
validation and commits accepted revisions serially.

`agent_budget.json` records model job starts, including retries, and reported
usage. The token threshold stops new jobs based on reported uncached input
plus output. Jobs already running may bring the final total above that
threshold. `handoffs.json` records followed and denied requests. The batch
runner exposes the same settings as `--agent-routing`, `--agent-max-calls`,
`--agent-max-handoffs`, `--agent-max-handoffs-per-object` and
`--agent-max-metered-tokens`.

The offline room-layout tool uses the cached SAM3 room masks, room geometry and
materials from an existing export. It fits a single wall step with multi-view
evidence, retains a rectangle when the evidence is insufficient, and generates a
matching floor, walls and ceiling with existing openings. It writes standalone
and combined GLBs, a top-down comparison, a report, and a scene graph bound to the
actual wall segments. It requires `mapbox-earcut` for triangulation and
Matplotlib for the plot.

The component graph uses `supported_by` and `attached_to` for primary relations,
plus `touching` and `leans_against` for additional contacts. Geometry checks
validate observed contacts against the exported GLB. Reviewed `required`
contacts also gate acceptance of scene revisions. Use
`outputs/scene_structure_graph_tool.py --help` for scene analysis,
`--room-layout` for an offline shell, and `--contacts` to supply reviewed
contact records. See [the graph contract](docs/implementation_details.md#12-组件级场景图).

### Fit room shell materials from cached captures

For an existing metric-scaled scene with saved RGB-D and room-shell masks,
rectify the visible shell into per-surface reference images and fit materials
without rerunning reconstruction. Online searches and unqualified asset IDs
use **ambientCG** by default. Choose Poly Haven with
`--material-library polyhaven`. Candidates also accept local PBR directories
and qualified IDs such as `polyhaven:wood_floor` or `ambientcg:WoodFloor046`,
so one run can compare candidates from both libraries. Repeat
`--floor-candidate` or use `--floor-query` to search the selected library.
Walls default to matte paint
with color estimated from the capture. Use `--wall-candidate` for a textured
finish.

```bash
python outputs/rebuild_room_materials.py outputs/<metric_scene> outputs/<materials_run> \
  --floor-candidate materials/WoodFloor007_2K-PNG --floor-candidate WoodFloor046
python outputs/compare_room_materials.py outputs/<materials_run>
```

For a Poly Haven comparison on the same source scene:

```bash
python outputs/rebuild_room_materials.py outputs/<metric_scene> outputs/<polyhaven_run> \
  --material-library polyhaven --floor-candidate wood_floor --wall-candidate white_plaster_02
python outputs/compare_room_materials.py outputs/<polyhaven_run> --reference-run outputs/<materials_run>
```

Poly Haven textures come from the [Poly Haven API](https://polyhaven.com/our-api).
The material report records the provider and source URL for each selected texture.

The new directory contains a material-only `final_scene.glb`, a standalone
`room_shell.glb`, reference images with coverage masks and a material report.
`--complete-ceiling` adds a well-observed missing ceiling to the standalone
shell at the measured height. The comparison tool renders held-out capture
views with matched lighting and reports visible surface color errors. Fitted
colors reflect capture appearance, and normal and roughness maps come from the
material donors.

For refinements after the first material pass, add `--fit-seams` to measure
floor seam pitch, orientation and offset from the rectified evidence. Use
`--floor-pattern carpet_tiles` for square carpet tiles. `--detect-trim`
looks for supported rails and skirting on each wall using repeat observations
and depth checks. `--trim-candidate polyhaven:oak_veneer_01` supplies a wood
donor for the detected regions.

`--review-materials` renders up to three variants and uses a bounded Codex
review of the capture pairs and surface reference images. The program
validates the selected variant per surface and saves the evidence and reasons
under `review/`. It keeps the initial fit if the review fails. With review
enabled, frames with IDs modulo five equal to one are reserved for review
and IDs equal to two are reserved for the final comparison.

`compare_room_materials.py --capture-lighting` renders the same fitted GLB
under studio and capture-inspired lighting. The latter places approximate
lights using reconstructed window and lamp positions. Its recipes and renders
are saved under `lighting_preview/`. Lamp power and color temperature are
rendering priors.

## Validation

Run the focused placement and physics checks with
`python -m unittest discover -s tests` in the project environment.

In a fresh 200-frame ICL living-room run, high-confidence physics issues fell
from six to zero in the first three Agent rounds. The run completed ten rounds
and kept the revision accepted in round nine. Later rounds mainly refined
appearance, and all five exported videos passed full decoding. See the
[run record](AGENTS.md#ten-round-icl-living-room-validation-2026-12-05) for
the remaining geometry issues and the corrected mask measurements.

## Repository layout

- `main.py` — end-to-end pipeline CLI
- `src/` — pipeline stages: geometry, segmentation, deduplication, replacement, alignment, placement, room shell, metric scale, and the `scene_agent/` multi-agent optimization stage
- `outputs/*.py` — versioned utilities: batch runners, renderers, offline estimators, validators
- `sam3/`, `sam-3d-objects/`, `vggt/`, `vggt-omega/` — vendored upstream source trees
- `mast3r/`, `MoGe/` — git submodules (MASt3R matching; optional metric calibration)
- `materials/` — example PBR floor/wall materials; `assets/example/` — example input video
- `docs/` — architecture and contract documentation

## License and acknowledgements

The root project is released under the [MIT License](LICENSE). Bundled components keep their own licenses: SAM3 and SAM3D Objects (Meta), VGGT and VGGT-Omega (Meta), MASt3R (CC BY-NC-SA 4.0 with additional checkpoint terms), and MoGe (MIT). Model checkpoints are gated or separately licensed — review each project's terms before redistribution or commercial use.

This project builds on the open-source work of SAM3, SAM3D Objects, VGGT, VGGT-Omega, MASt3R, MoGe, PyTorch3D, Open3D and Blender.
