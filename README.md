# Vid2Scene

Vid2Scene turns a casually captured indoor video (or an ordered sequence of frames) into an **editable, compositional 3D scene**. Instead of a single fused mesh, the exported `final_scene.glb` contains the floor, walls, doors, windows and every furniture object as separate, named, textured assets — each with generative source code, real-frame evidence and audit reports. Scenes can be re-rendered as orbit videos, captured-camera trajectory replays, and side-by-side comparisons against the input video.

> This is a research codebase targeting axis-aligned rectangular rooms with closed doors and windows. Recognition, appearance, layout and metric scale are model estimates, not measurements.

## Architecture at a glance

The pipeline combines multi-view geometry, open-vocabulary segmentation, generative asset modeling and agent-based refinement:

1. **Geometry and room shell.** VGGT-Omega estimates per-frame cameras, depth and world points. SAM3 segments walls, floors and ceilings, which align the scene to a Z-up room frame, freeze the four AABB wall inner faces, and independently estimate room height.
2. **Object discovery and tracking.** DeepSeek progressively discovers furniture categories from coverage-selected frames; SAM3 tracks furniture plus doors/windows across the video. Point-cloud deduplication and post-SAM3D mesh deduplication merge repeated observations of the same instance.
3. **Unified instance review.** A review agent (DSH headless, with a per-object DeepSeek JSON fallback) checks every candidate against real-frame evidence; only validated explicit rejections are removed.
4. **Editable asset generation.** SAM3D predicts each object's complete mesh and initial pose. Seedream generates three canonical-front candidates from the same cutout/crop evidence; one DSH agent inspects all candidates plus the originals, selects the best, and writes a **sand3d** program that rebuilds the object as named parts with PBR materials. Per-instance failures fall back to the SAM3D mesh.
5. **Alignment and semantic placement.** MASt3R correspondences between real and rendered views refine object poses. Semantic rules then align objects with gravity, seat them on real upward-facing surfaces of named parts, attach or embed them into walls, and cut real door/window openings. A component-level scene graph (rooted at `floor`, with only `supported_by` / `attached_to` edges) records the final topology.
6. **Optional metric scale.** An isolated MoGe-3 step estimates one global scale factor from ceiling-rich frames and consistently rescales geometry, point cloud, depths and camera translations.
7. **Optional multi-agent optimization.** A post-export agent team — visual Critics, a bounded Placement Planner, isolated sand3d Modelers and independent Verifiers, coordinated by a deterministic Coordinator — iteratively repairs appearance and physical issues. Every change becomes a rollback-able revision that must pass deterministic geometry/physics validation and independent visual review; blocking collision or out-of-room issues are always scheduled before appearance work.
8. **Export and rendering.** The Y-up GLB keeps one root node per object and one child per named part. Blender Cycles scripts render orbit videos, captured-camera trajectory replays and input-vs-reconstruction comparisons.

Further reading:

- [docs/workflow_at_a_glance.md](docs/workflow_at_a_glance.md) — concise walkthrough
- [docs/system_overview.md](docs/system_overview.md) — full system description
- [docs/implementation_details.md](docs/implementation_details.md) — data contracts and acceptance rules
- [AGENTS.md](AGENTS.md) — repository map and engineering conventions

## Setup

Requirements: Linux with CUDA (verified on an RTX 4090 D 24 GB under WSL2), Conda, ffmpeg, and — for the asset-replacement and agent stages — the external `dsh` CLI and `sand3d` launcher.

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

### 6. API keys

Copy `.env.example` to `.env` and fill in:

- `DEEPSEEK_API_KEY` — category discovery, relationship inference, and the review/placement/verification agents (`DEEPSEEK_BASE_URL` defaults to `https://api.deepseek.com`).
- `ARK_API_KEY` — Seedream front-view generation (`ARK_IMAGE_MODEL` defaults to `doubao-seedream-5.5`).

Keys are read only from the environment or the git-ignored `.env` and are never logged.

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
  --discovery_frames 20 \
  --alignment_radius 2 \
  --alignment_iterations 3
```

- `--input_video` also accepts a directory of `.jpg/.jpeg/.png` frames; `--max_frames` uniformly subsamples the input (default 160).
- Without `--category_path`, categories and relationships are inferred automatically; supplying a JSON file overrides category discovery.
- `--floor_material materials/WoodFloor007_2K-PNG --wall_material materials/Wallpaper001A_2K-PNG` adds a textured floor slab and four walls with real door/window openings (walls require the floor option).
- `--metric_scale` enables optional MoGe-3 metric calibration after export.
- Useful switches: `--disable_replacement`, `--disable_mesh_dedup`, `--disable_room_structures`, `--alignment_rotation_mode {yaw,full}`, `--default_room_height 2.8`.

The main output is `outputs/<scene>/final_scene.glb` together with per-stage audit artifacts (`replacements/`, `structures/`, `scene_structure_graph.json`, validation reports, and more).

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
```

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
