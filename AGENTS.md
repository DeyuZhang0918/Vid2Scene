# Vid2Scene agent guide

## Project overview

Vid2Scene is a research pipeline that turns a casually captured video, or a directory of video frames, into a compositional 3D scene. It combines camera/depth reconstruction, open-vocabulary image and video segmentation, 3D instance deduplication, single-object mesh generation, and relationship-based scene refinement. The integrated application is a local CLI driven by `main.py`; it is not a web service or an installable root Python package.

This checkout contains a local adaptation that uses **VGGT-Omega** for geometry rather than the original VGGT model. Function and variable names such as `load_vggt_model`, `vggt_predict`, and `align_vggt_predictions` remain, but the active implementation imports `vggt_omega` and loads `vggt_omega_1b_512.pt`. The older `vggt/` source tree is still bundled for standalone use but is not called by the root pipeline.

The local checkout now contains implementations of the original five pipeline stages plus a local Stage 3.5 procedural replacement and surface-aware chain refinement, while retaining intentional differences from the paper:

1. **Object discovery from source media.** Codex inspects the original video or frame directory with local tools and returns the category list for SAM3. Room-structure categories are excluded by the prompt and a deterministic filter. Closed doors and windows are handled by the separate wall-geometry stage below. An optional JSON file overrides categories and supplies relationships.
2. **Spatial-guided visual deduplication:** implemented with VGGT-Omega, SAM3, room alignment, and 3D-overlap deduplication. The local thresholds and additional cross-category pass intentionally differ from the paper. A second, post-SAM3D same-category mesh-overlap pass (`src/mesh_deduplication.py`, after mesh generation and before Stage 3.5) catches duplicates whose SAM3 tracklets only cover parts of an object; it compares completed meshes in world space, keeps the instance with the most mask support, and records every decision in `mesh_dedup_report.json`.
3. **Optimal-view asset generation:** implemented with SAM3D Objects.
4. **Unified review and procedural asset replacement:** after furniture/structure mesh deduplication, `src/instance_review.py` runs one retryable DSH agent per scene with per-instance direct DeepSeek JSON fallback to review every candidate through real-image evidence. Only validated explicit rejections are removed consistently from meshes, masks, optimal frames and downstream scene data; uncertain/failed reviews retain objects, and raw SAM3D caches stay unchanged. Accepted instances get three independent Seedream 5.5 candidates (Volcengine Ark) from the same cutout/crop and occlusion-completion prompt. The same DSH-headless job inspects every candidate plus original evidence, records its choice and builds the sand3d program with named parts; aspect ratio no longer preselects an image. The replacement GLB is baked into the SAM3D mesh-local frame while `T` is kept. Per-instance failures fall back to the SAM3D mesh and are recorded.
5. **Iterative visual-spatial alignment:** implemented with PyTorch3D rendering, MASt3R correspondences, robust similarity Umeyama updates, and multi-view mask-IoU selection.
6. **Semantic-aware scene refinement:** DeepSeek produces instance-level relationships; floor/wall rules run first, then object support is processed in support-graph topological order. A support target is placed on an actual upward-facing *surface* extracted from the support object's named replacement parts (SAM3D mesh fallback), chosen by a DSH headless agent with geometric validation; only Z is moved, optionally with a bounded XY snap. Wall-attached and wall-embedded objects snap to the frozen floor perimeter, whose edges are the inner faces of the generated walls; candidate wall planes are retained only for future layout use.
7. **Independent room height and closed door/window reconstruction:** SAM3 ceiling masks provide robust horizontal-plane observations; consistent multiview ceiling height is used independently of furniture, otherwise `--default_room_height 2.8` is recorded as the fallback. Doors and windows each use one SAM3 prompt (`door` / `window`). Tracks are ray-projected onto frozen AABB walls and merged only with compatible same-wall evidence before shared SAM3D generation and mesh deduplication. Complete SAM3D geometry, not the visible mask, supplies asset dimensions; wall-constrained poses place door bottoms at z=0, retain window sill height and embed fronts along the wall inward normal. The public Seedream + DSH/sand3d entry, PBR/alpha preservation, structural fallbacks and real wall openings complete the room shell.
8. **Revisioned multi-agent optimization:** optional post-export `src/scene_agent/` converts metric scenes into auditable object hierarchies and revisioned sand3d assets. Parallel Critics, Placement Planners and isolated Modelers propose changes, while deterministic validators, actual-mesh physics, multiview captured-camera renders and independent Verifiers accept or roll back complete revisions. Defaults are 3 rounds and at most 6 objects per round (shared by asset/placement work), with 3 workers and a one-round failure cooldown. Physics uses AABB only as a broad phase, then surface samples, closed-mesh SDF and explicitly limited open-mesh estimates; support contact is exempted bidirectionally near the selected real surface. Door/window evidence uses complete-structure projection over all frames plus the original SAM best frame. Support-connected objects are reviewed together; flat artwork may add an audited front-reference texture while retaining sand3d geometry.

CUDA is effectively required. Although `main.py` computes a CPU/GPU `device` variable, model loaders and inference code contain hard-coded CUDA calls and CUDA autocast contexts. Runs are memory- and storage-intensive.

## Repository map and configuration

There is no root `pyproject.toml`, `setup.py`, `requirements.txt`, `package.json`, or other application package manifest. The important root files and directories are:

- `main.py`: CLI argument parsing and orchestration of the complete pipeline.
- `environments/default.yml`: explicit Linux Conda environment named `Vid2Scene`; pins Python 3.11.0, the CUDA 12.1 toolkit, and GCC/G++ 12.4 alongside system libraries.
- `assets/example/hallway.mp4`: example input video.
- `assets/example/hallway.json`: example category-to-relationship mapping.
- `models/`: ignored model weights. In this workstation checkout these are symlinks to external storage; portable setups only need the documented directory structure.
- `outputs/`: generated results remain ignored; direct `*.py` files are versioned utilities for rendering, adding materials, downloading public videos, and running resumable batches.
- `inputs/`: ignored downloaded videos, partial downloads, and local video manifests.
- `.env.example` provides placeholder DeepSeek API settings for relationship inference and agent jobs on the DeepSeek backend. Automatic category discovery uses an authenticated Codex CLI.
- `.gitignore`: excludes `.env`, model weights, output contents except direct Python tools, downloaded inputs, Python caches, build directories, and egg metadata.

The root `src/` modules have the following responsibilities:

- `src/models.py`: loads VGGT-Omega, the SAM3 image processor, and the SAM3 video predictor from local checkpoints; `unload_model` moves models to CPU and releases CUDA memory where possible.
- `src/utils.py`: uniformly samples video/image-directory frames, invokes VGGT-Omega preprocessing at `image_resolution=512`, and writes colored instance-mask videos. Video decoding and video writing require the `ffmpeg` executable.
- `src/vggt_predict.py`: runs VGGT-Omega, decodes cameras, unprojects depth into world points, builds a colored point cloud, and returns per-frame and mean intrinsics plus the arrays consumed by later stages.
- `src/deepseek_client.py`: sends OpenAI-compatible JSON-mode multimodal requests to `deepseek-flash` using `requests`; never logs the API key.
- `src/agent_backend.py` selects DeepSeek or Codex for multimodal JSON and local agent jobs. Codex uses `gpt-6.2-sol` at `xhigh`. Discovery always uses Codex. `--agent_backend codex` also selects it for review, replacement modeling, support selection, semantic inference and revision roles. Direct JSON jobs use per-task schemas. `src/replacement/codex_image_evidence.py` serves the job's hashed evidence images, with successful MCP tool receipts required by the asset-selection validator. Preserve the selected-image, bbox and revision acceptance gates when changing either backend.
- `src/object_discovery.py` stages the original video or frame directory in a temporary workspace outside the repository. Codex selects and inspects visual evidence with local tools and returns a schema-constrained category list. `is_structural_category()` rejects structural suggestions. The prompt also excludes floor coverings, small fixtures, object parts, and generic/subcategory duplicates.
- `src/object_segmentation.py`: segments walls, floors and ceilings in one SAM3 image pass per frame and performs text-prompted SAM3 video segmentation/tracking. Discontinuous tracklets are split into separate candidates.
- `src/sg_deduplication.py`: back-projects masks into 3D, filters by confidence and point count, computes Open3D point-cloud overlap, and merges instances with union-find within and across categories.
- `src/mesh_deduplication.py`: post-SAM3D same-category deduplication. Samples completed SAM3D meshes in world space, merges conservative overlapping pairs (normalized centroid distance, AABB overlap, convex-hull containment or surface proximity), keeps the instance with the most mask support, and writes `mesh_dedup_report.json`. It runs before Stage 3.5 so duplicates never reach the expensive replacement step; the raw `sam3d_results.pkl` is retained unchanged.
- `src/geometry_utils.py`: point-cloud conversion, Delaunay surface-area estimates, plane fitting, room-coordinate alignment, optimal-view selection, and wall extraction. If mask-based floor fitting fails, a camera-guided point-cloud RANSAC fallback estimates a sparse floor plane below the cameras; it does not force an unaligned scene to z=0.
- `src/instance_generation.py`: converts camera/world conventions for SAM3D, generates meshes and layout transforms, and runs all SAM3D instances in one spawned subprocess.
- `src/instance_review.py`: builds per-instance real-image evidence after mesh deduplication, runs one retryable DSH review per scene, then falls back to per-instance direct DeepSeek JSON review when the harness fails. Both paths validate complete decisions/evidence and filter furniture/structures consistently; incomplete fallback coverage cannot be marked applied. Uncertain or failed reviews retain candidates. Display content is neutralized only in review evidence; masks and generated assets are unchanged. Writes `instance_review/review_report.json` with reasons, fallback attempts and old/new IDs.
- `src/visual_spatial_alignment.py`: renders vertex-colored meshes with PyTorch3D, matches real/rendered images with MASt3R, lifts paired points to the room-aligned world frame, and applies robust Umeyama updates selected by mask IoU. The default `--alignment_rotation_mode yaw` constrains the Umeyama update to a rotation about world +Z (scale and translation are still estimated), so Stage 4 does not introduce pitch/roll; Stage 5 semantic rules correct inherited tilt afterwards. `full` restores the unconstrained rotation. Its scene-preview compositor additionally supports repeating UV base-color maps and simple directional lighting; alignment keeps the original unlit rendering behavior.
- `src/relation_utils.py`: canonicalizes relationship strings and constructs stable `category:index` instance IDs.
- `src/relation_inference.py` annotates optimal views with instance IDs and supplies the named parts from successful sand3d replacements. Codex can also inspect the corresponding programs and catalogs. Returned component IDs are checked against the owning asset. Proposed support components go to surface selection, and secondary contacts enter the graph after actual-mesh verification.
- `src/sp_refinement.py`: Stage 5 semantic orientation and placement. Floor-supported objects and object-supported targets are gravity-aligned (local +Y -> world +Z, heading preserved; floor objects then get their bottom on z=0). Wall objects rebuild a full orthonormal basis from the nearest final-floor-perimeter wall: local +Z (canonical front) points along the wall's inward normal and local +Y points up, then embedded objects snap their centre and attached objects snap their back face to that wall (1.0 m tolerance), not to `get_walls_info()` candidate planes. It also records per-instance tilt/metrics used by `orientation_metrics.json`. AABB-based object support is retained only as a fallback.
- `src/support_surfaces.py`: convex-hull/polygon helpers, upward horizontal surface extraction from named parts or a SAM3D mesh, footprint overlap scoring, and Z placement with optional bounded XY snap.
- `src/support_graph.py`: validates object-support edges and produces a deterministic topological order, breaking cycles by lowest confidence. This legacy object-level ordering is retained for Stage 5 placement.
- `src/scene_structure_graph.py`: builds the floor-rooted component graph with one primary `supported_by` or `attached_to` relation per resolved object. `src/room_wall_segments.py` binds wall attachments to finite wall spans and reads the offline shell's wall segment IDs. `src/physical_contacts.py` verifies optional `touching` and `leans_against` edges on actual GLB triangles. Secondary contacts do not drive propagation. Inferred contacts stay observed, and reviewed required contacts gate revision acceptance. The graph contains no world coordinates. `outputs/scene_structure_graph_tool.py` provides offline layout analysis, contact import, installation and per-object queries.
- `src/surface_relation.py`: builds the Stage 5 surface-candidate context, runs one DSH headless surface-selection task, validates the returned surface ids against the deterministic candidates, and leaves geometric ranking as fallback.
- `src/replacement/`: Stage 3.5 and structural assets. `front_view.py` (Seedream/Ark adapter; three independent candidates from the same cutout + original room-photo crop and occlusion-completion/canonical-front prompt; input/prompt/model/candidate hashes key the cache, with no aspect-based aesthetic retry). `instance_replacer.py` requires the same DSH job to `read_image` every candidate and original crop/cutout, write a validated `front_view_selection.json`, then build sand3d; the selected image becomes `front_view.png`. Modeling uses reasoning `max` and a 1320-second timeout, while review/support jobs retain 1200 seconds. `dsh_runner.py` owns the headless subprocess/env/permissions/NDJSON/timeout wrapper; `sand3d_asset.py` handles GLB parts, Y-up/Z-up, SAM3D-local baking and PBR/alpha. Furniture validation/yaw/fallback and structural complete-SAM3D-local sizing/wall-constrained `T` remain unchanged. The bbox is the **only machine-enforced geometric acceptance gate** (≤5% per axis, `bbox_ok: true`); candidate provenance/read-image evidence is also mandatory, while appearance remains qualitative with no PSNR/SSIM gate. Pilot tooling lives in `outputs/run_prompt_v2_pilot.py`.
- `src/sand3d_tools/`: deterministic helpers used by the DSH generation agent (and by the pipeline): `inspect_parts.py` (part/surface catalog), `render_views.py`/`build_asset.py` (build, catalog, GLB/OBJ export, preview renders, target-bbox report).
- `src/room_height.py`: independently estimates Z-up room height from SAM ceiling masks using horizontal-plane residuals, camera/room sanity checks and multiview agreement. It writes `room_height_estimate.json`; `--default_room_height 2.8` is used only when the estimate is unsupported or inconsistent. Reconstruction units are explicitly marked as not independently metric calibrated.
- `src/room_structure.py`: estimates the four AABB wall inner faces from the SAM3 `single wall` masks under the axis-aligned-rectangle assumption. It fits one vertical plane per wall mask, classifies observations into `x_min/x_max/y_min/y_max` (inward normal from the room interior), aggregates per side with weighted medians/MAD, refines accepted sides point-wise, and validates floor-point containment and rectangle sanity. Each side falls back independently to a footprint combining floor points with confidence-filtered pre-SAM3D furniture-mask bounds. Unsupported fallback sides are then moved outward, only as needed, to contain every captured camera with `camera_clearance` (0.01 current scene units by default); SAM-supported sides are never moved by this rule and conflicts are reported. Bounds are frozen from room geometry **before SAM3D**, then reused by structure placement, Stage 5 snapping, floor generation and wall generation. `outputs/estimate_room_bounds.py` replays the XY estimation offline from cached frames/depth/extrinsics without rerunning VGGT/SAM3D. `outputs/repair_room_camera_bounds.py` creates a staged, rollback-capable floor/wall-only revision for legacy scenes; it verifies unchanged object transforms/bounds, actual GLB floor/wall geometry and all camera clearances, and refuses attached structures on a moving fallback wall.
- `src/room_structure_generation.py`: explicit closed door/window SAM3 tracks using one `door` or `window` prompt per category. Depth-independent camera-ray/wall intersections drive same-wall association, robust visible `(u,z)` fusion, preliminary tracklet deduplication, furniture/wall-decoration exclusion and opening conflict checks. Only compatible groups merge masks per frame. Visible rectangles select walls/tracks but never determine final asset dimensions.
- `src/structure_sam3d.py`: maps unique structure tracks into the shared SAM3D subprocess, applies post-SAM3D mesh deduplication, restores initial SAM3D scale after Stage 4, and constrains complete meshes to known walls. A substantially closer SAM3D wall can override an erroneous ray assignment, with before/after distances recorded. Same-wall duplicates require normalized centroid distance <0.35, AABB overlap >=0.20 and either hull containment >=0.5 or smaller-mesh surface proximity >=0.75, allowing different-orientation duplicates to merge without merging spatially distinct doors. Door bottoms are z=0; window sill height is retained; local +Y is up and local +Z points along the wall inward normal. `outputs/estimate_room_structures.py` replays this placement from cached tracks plus `sam3d_results.pkl` into a separate directory; new runs also retain `raw_structure_tracks.pkl`.
- `src/floor_generation.py`: estimates a Z-up floor footprint, creates a solid slab with meter-scaled UVs, and loads base-color, OpenGL-normal, roughness, and AO maps. The pre-SAM3D frozen `xy_bounds` are reused for floor generation so wall snapping and generated wall inner faces agree. The GLB stores a packed metallic-roughness texture; displacement is not applied.
- `src/wall_generation.py`: creates four Z-up wall groups from the generated floor's XY perimeter, with inner faces exactly on the floor boundaries and thickness extending outward. Complete SAM3D-derived structure rectangles become real through-holes via deterministic wall grid partition; global meter-scaled UVs stay continuous across pieces. Height must be explicitly supplied by `room_height_estimate.json` (or the standalone tool's 2.8 fallback), never by the highest furniture mesh. It does not use `get_walls_info()` positions. `wall_count=4` denotes wall groups while `wall_mesh_count`, `pieces` and `openings` describe actual geometry. Wallpaper AO is optional and displacement is not applied.
- `src/room_layout.py`: fits separate wall protrusions and recesses, rectangular corner cuts and extensions that continue one adjacent wall. It uses multi-view SAM3 planes, observed floor and camera positions. `src/room_perimeter.py` combines non-overlapping edits into a single closed orthogonal boundary. The default `--room_layout_mode wall_step` runs before SAM3D and the same finite segments drive door/window projection, wall-mounted objects, the scene graph, export and revisions. `outputs/rebuild_room_layout.py` replays the geometry from cached RGB-D and exports held-out wall comparisons.
- `src/room_material_stage.py`: optional `--room_material_fit OPTIONS_JSON` runs the existing offline PBR fitter on the frozen shell before SAM3D. It estimates MoGe-3 scale early, fits in metric units and keeps the provisional GLB and capture cameras in reconstruction units. Stage 3.5 uses same-camera shell renders as extra evidence. The initial export binds selected materials to the final wall piece names by wall ID while keeping final openings. The JSON list accepts the offline tool's material flags. `room_material_fit/` contains the base and fitted shells, camera snapshot, and material report.

- `src/metric_scale.py` estimates an optional global scale with MoGe-3. It selects sharp, ceiling-rich frames, reuses packed SAM room-shell masks, runs the isolated MoGe interpreter, and checks intrinsics and horizontal metric planes before fitting corresponding camera rays. `--room_material_fit` requests the estimate before SAM3D. Metric scaling of scene outputs occurs after export.
- `src/scene_scale.py`: transactional uniform scaling of the final GLB, point cloud, uint16 depths, camera translations and explicitly typed world-space JSON fields. Camera rotations/intrinsics, local assets and UVs remain unchanged. Retains `metric_scale/pre_scale/`, keeps raw SAM3D/alignment caches in reconstruction units, and validates actual geometry/camera/depth/projection correspondence.
- `src/scene_agent/`: optional post-export revision system. `state.py` recovers stable object roots, world matrices, all three front-view candidates, selection evidence, asset paths and hashes. `revisions.py` applies validated transform, size, room, structure and asset patches, rebuilds from a clean baseline and repairs support chains. `physics.py` checks the actual world meshes with surface samples, closed-proxy SDF and limited open-mesh estimates. `placement.py` validates Planner proposals, `evaluate.py` checks revisions against their parent, and `workflow.py` coordinates Critics, Planners, Modelers and independent Verifiers. `evidence.py` selects multiview structure frames. `texturing.py` is restricted to flat artwork. Entry points are `outputs/run_scene_agents.py`, `outputs/scene_agent_tool.py` and `outputs/render_agent_views.py`.

Six upstream projects are checked in as source trees:

- `sam3/pyproject.toml`: setuptools package for SAM3 image/video segmentation; optional `dev`, `notebooks`, and `train` dependencies.
- `sam-3d-objects/pyproject.toml`: hatchling package for SAM3D Objects; dependencies are split across `requirements.txt`, `requirements.p3d.txt`, `requirements.inference.txt`, and `requirements.dev.txt`.
- `vggt-omega/pyproject.toml`: setuptools package for the active VGGT-Omega camera/depth model.
- `vggt/pyproject.toml`: setuptools package for the original, currently unused-by-`main.py` VGGT model.
- `mast3r/`: upstream MASt3R matcher with its `dust3r` and nested `croco` source dependencies; used only for local visual matching.
- `MoGe/`: official Microsoft MoGe source pinned at `74fbce054ebed49800de42d0ad0e83495065719a`; only used for optional final metric calibration through `MoGe/.venv/bin/python`, never imported into the root Conda environment. Its official `uv sync` environment owns the separate PyTorch/CUDA, NumPy, `utils3d-moge` and FlexGEMM stack.

The root `.gitmodules` registers `mast3r/` and `MoGe/` at their pinned upstream commits; MASt3R's own `.gitmodules` registers dust3r, whose metadata in turn registers croco. The other upstream projects remain ordinary vendored source trees. Standalone upstream requirements can differ from the integrated root environment, so use the root Conda environment for the full pipeline and the isolated MoGe environment only for its inference subprocess.

## Build, setup, and run

### Environment and native dependencies

There is no compile step for the root orchestration code. Setup consists of creating the Conda environment, installing the bundled Python packages and their CUDA/native dependencies, and downloading checkpoints. The detailed, authoritative instructions are in `README.md`; the main commands are:

```bash
conda env create -f environments/default.yml
conda activate Vid2Scene

cd sam-3d-objects
export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"
pip install -e '.[dev]'
pip install -e '.[p3d]'
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
pip install -e '.[inference]'
./patching/hydra
cd ..

cd sam3
pip install '.[dev,notebooks,train]'
cd ..

# Required by the active local VGGT-Omega adaptation.
cd vggt-omega
pip install -e .
cd ..

pip install colorcet requests python-dotenv
```

The original `vggt/` package is only needed for its own standalone examples, not for the active root pipeline. Avoid upgrading or replacing the integrated PyTorch/CUDA stack merely to satisfy an upstream standalone quick-start without checking SAM3D compatibility.

Local deployment notes in `README.md` also record these platform-specific requirements:

- Install `setuptools<81` if SAM3 fails because `pkg_resources` is unavailable.
- Install ffmpeg, for example with `conda install -c conda-forge ffmpeg`.
- PyTorch3D and gsplat source builds may need the Conda CUDA headers linked into `$CONDA_PREFIX/include`.
- Activate the Conda environment before running. SAM3D's `notebook/inference.py` derives `CUDA_HOME` from `CONDA_PREFIX`; direct interpreter invocation without activation must set the environment explicitly as shown in the README.
- `main.py` sets `LIDRA_SKIP_INIT=true` before importing SAM3D-related modules. Preserve this initialization ordering unless its effect has been verified.

### Checkpoints

Run from the repository root because checkpoint and BPE paths are repository-relative. The active pipeline expects:

- `models/VGGT-OMEGA/vggt_omega_1b_512.pt`
- `models/SAM3/sam3.pt`
- `models/SAM3D/checkpoints/pipeline.yaml` and the checkpoint files referenced by that configuration
- `models/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth`
- `sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz` from the bundled SAM3 source
- An authenticated Codex CLI for automatic category discovery. Check the login with `codex login status` and use `--codex_bin` to select a different executable.
- A valid `DEEPSEEK_API_KEY` in `.env` for relationship inference and agent jobs that use DeepSeek. `DEEPSEEK_BASE_URL` defaults to `https://api.deepseek.com`.
- `ARK_API_KEY` (and optional `ARK_BASE_URL`, `ARK_IMAGE_MODEL`) in `.env` for Stage 3.5 Seedream front-view generation. The current default endpoint is `https://ark.cn-beijing.volces.com/api/plan/v3/images/generations` and the model is `doubao-seedream-5.5`; `src/replacement/front_view.py` also accepts a base prefix and appends `/images/generations` only when needed. Keep credentials only in the ignored `.env`, never in source or request/response logs. DSH headless must use `DEEPSEEK_BASE_URL=https://api.deepseek.com/anthropic`; `src/replacement/dsh_runner.py` sets this in the child environment.
- `/mnt/d/sand3d/s3d` is the sand3d launcher (Python 3.13 + bpy 5.2); the pipeline runs it as a subprocess and never imports bpy in its own environment.

The Meta model repositories are gated on Hugging Face; authenticate with the Hugging Face CLI and obtain access before downloading. The active Meta downloads are `facebook/VGGT-Omega`, `facebook/sam3`, and `facebook/sam-3d-objects`. The README's original `facebook/VGGT-1B` download belongs to the old geometry path. MASt3R is downloaded from the official NAVER checkpoint URL documented in `README.md`.

### CLI

From the repository root:

```bash
python main.py \
  --input_video ./assets/example/hallway.mp4 \
  --output_path ./outputs/hallway_full \
  --max_frames 200 \
  --alignment_radius 2 \
  --alignment_iterations 3
```

- `--input_video` accepts a video file or a directory containing lowercase `.jpg`, `.jpeg`, or `.png` frames.
- `--max_frames` uniformly subsamples the input for reconstruction. The default is 160. Codex chooses its own samples from the original input during category discovery. Reduce the reconstruction limit when memory is limited and validate the effect on tracking and reconstruction quality.
- Without `--category_path`, an authenticated Codex CLI discovers categories from the original input. `--agent_backend` selects the backend for subsequent inference. A category JSON supplies categories and category-level relationships. An object-level support target can still require relationship inference.
- `--alignment_radius` selects the temporal neighborhood around each optimal frame; `--alignment_iterations` controls render-match-optimize iterations; `--alignment_rotation_mode {yaw,full}` constrains the Stage 4 Umeyama rotation to world +Z yaw-only (default) or the original full rotation.
- `--disable_mesh_dedup` keeps same-category duplicate SAM3D instances; post-SAM3D mesh-overlap deduplication is enabled by default and runs before Stage 3.5 replacement.
- `--replacement_timeout` controls unified review and Stage 5 surface-selection jobs (default 1200 seconds); `--replacement_model_timeout` controls each three-candidate selection + sand3d modeling job (default 1320 seconds / 22 minutes). `--dsh_reasoning_effort {off,low,high,max}` defaults to `max` for modeling; `--dsh_review_reasoning_effort` defaults to `high`; `--dsh_support_reasoning_effort` defaults to `low`. Modeling timeouts lower effort (`max -> high -> low`, clamped at `off`); review retries transient/API failures without changing evidence. Both use at most `--replacement_max_attempts 3`.
- `--floor_material` optionally selects a material directory containing `Color`, `NormalGL`, `Roughness`, and `AmbientOcclusion` PNG maps, for example `materials/WoodFloor007_2K-PNG`. `--floor_tile_size`, `--floor_margin`, and `--floor_thickness` control meter-scaled UV repetition and the slab footprint/thickness. Floor generation happens after all instance alignment and refinement.
- `--wall_material` selects a directory with `Color`, `NormalGL`, and `Roughness` maps, such as `materials/Wallpaper001A_2K-PNG`; AO is optional. `--wall_tile_size` and `--wall_thickness` control UV repetition and wall thickness. It requires `--floor_material` because all four walls align their inner faces and spans to the generated floor perimeter.
- With textured walls and replacement enabled, closed door/window reconstruction is on by default. `--disable_room_structures` skips it. Complete SAM3D local extents determine width/height/depth; `--door_depth` and `--window_depth` are only degenerate-depth fallbacks. Camera rays select the wall and visible evidence, not the final completed size.
- `--default_room_height` defaults to 2.8 and is used only when no consistent SAM-ceiling horizontal-plane estimate exists. `room_height_estimate.json` records the source, candidates and fallback reason; walls consume this explicit height rather than furniture bounds.
- `--room_bounds_mode {hybrid,floor_footprint}` selects how the AABB wall inner faces are frozen before SAM3D: `hybrid` (default) estimates them from SAM wall masks with a per-side floor-footprint fallback; `floor_footprint` keeps the floor-geometry rectangle. The chosen bounds and fallback warnings are written to `room_bounds_estimate.json`.
- `--room_layout_mode {rectangular,wall_step}` defaults to `wall_step` for textured rooms. The shell uses floor and wall materials and `mapbox-earcut`. `room_layout.json` records the geometry or the reason for rectangular fallback. `rectangular` selects the AABB perimeter explicitly.
- `--output_path` is created automatically but is not cleaned. Use a fresh directory for validation to avoid confusing stale and newly generated artifacts.

The README records a successful local 200-frame VGGT-Omega run of the earlier partial pipeline on an RTX 4090 D 24GB. That is a hardware-specific data point, not a universal memory guarantee.

## Runtime architecture and data contracts

`main.py` executes the following sequence:

1. Load manual categories or run Codex category discovery from the source media. Record accepted categories in `discovered_categories.json` and preserve the run logs under `agent_calls/discovery_*/`.
2. Load and preprocess frames, run VGGT-Omega, and immediately release the model and frame tensors to reduce GPU memory pressure.
3. Segment walls, floors and ceilings with one SAM3 image-model pass per frame. Fit floor/wall planes and align the reconstruction to the Z-up room frame, preserving the camera-guided sparse-floor fallback and camera-based normal/yaw disambiguation. Freeze the AABB XY walls from room geometry, independently estimate multiview ceiling height or use the explicit 2.8 fallback, and write `room_bounds_estimate.json` plus `room_height_estimate.json` before asset generation.
4. Save per-frame cameras, colors, depths, and point-cloud outputs. Start one SAM3 video session on the saved color-frame directory.
5. Track and deduplicate furniture masks; run one door/window prompt per category plus wall-decoration exclusion tracks. Ray-project structure contours onto frozen walls, associate only compatible same-wall tracks and fuse their masks. Save `structure_generation_map.json`, the furniture visualization and initial structure reports, then unload SAM3.
6. Select furniture optimal views from estimated visible surface area and select structure generation views from their deduplicated tracks.
7. With `--room_material_fit`, estimate metric scale and fit the frozen provisional shell before SAM3D. Generate furniture and unique structure meshes in one `spawn` subprocess. SAM3D loads once with `compile_model=False`, a 7200-second result timeout, atomic pickle handoff, path-only queue notification and child-liveness checks. Preserve this IPC behavior. Run same-category mesh-overlap deduplication for furniture and structures while keeping each candidate/mask/frame mapping synchronized. Write both dedup reports and retain raw `sam3d_results.pkl`.
8. Build per-instance real-image evidence and run one retryable DSH review for all furniture/structure candidates. Apply only fully validated explicit rejections, synchronously filter all active collections and write `instance_review/review_report.json`; uncertain/failed outcomes retain objects, and validation must not call a failed review successful.
9. Run furniture Stage 3.5 replacement only for retained instances. Align retained furniture and structures with MASt3R; final structure placement restores initial SAM3D scale so visible masks cannot shrink completed assets. Apply wall-constrained structure poses: complete geometry supplies dimensions, doors touch z=0, windows retain sill height, and local +Z follows the wall inward normal.
10. Replace each retained complete structure with the shared Seedream/DSH/sand3d entry, preserving its constrained `T` and PBR/alpha; failures use a recorded simple structural fallback. Final openings come from constrained complete meshes. Furniture retains its front-view, yaw-search, local-bake and SAM3D-mesh fallback behavior.
11. Infer retained-furniture relationships and run semantic orientation/support refinement against frozen room XY bounds. Structures do not use furniture support rules. Write `orientation_metrics.json`, then assemble furniture nodes and separately placed structural parts.
12. When `--floor_material` is provided, reuse frozen XY bounds to add the textured slab after refinement.
13. When `--wall_material` is provided (which requires `--floor_material`), create four wall groups with inner faces matching the floor perimeter. Use independently estimated/default room height, never furniture maximum Z. Cut accepted complete-structure rectangles into real openings, then add structural parts. Record settings and geometry in `wall_material.json`.
14. Convert internal Z-up to Y-up and export `final_scene.glb` with one explicit root per object and one child per named part; final furniture parts retain PBR while Stage 4 used their vertex-color merge. Floor settings are recorded in `floor_material.json`. Always build `scene_structure_graph.json` from the final component/support assignments. With `--metric_scale`, apply MoGe-3 calibration and then initialize the metric `scene_state.json` / `scene_revisions/r000000/`; graph topology is unchanged by uniform scaling. The batch `--agent-optimize` stage runs only afterward, before formal video rendering.

Important contracts to preserve when editing:

- VGGT-Omega input is an `S x 3 x H x W` float tensor. Returned colors are `S x H x W x 3` uint8 RGB, depths are `S x H x W`, confidence is `S x H x W`, world points are `S x H x W x 3`, and per-frame intrinsics are `S x 3 x 3`.
- Camera extrinsics originate as OpenCV-style world-to-camera matrices, are padded to `4 x 4`, and must remain consistent with world points, SAM3D conversion, and PyTorch3D rendering. PyTorch3D's camera X/Y axes are flipped relative to OpenCV.
- The room-aligned internal scene is Z-up with the floor near `z=0`; exported GLB is Y-up. Mesh generation returns `original_mesh` plus a 4x4 local-to-world transform `T` rather than an already transformed mesh. Umeyama computes a world-space delta, so update with `T_new = delta @ T_previous`.
- An instance track is a list of `{frame_id, mask}` dictionaries, where `mask` is a boolean `H x W` array. Deduplicated data is grouped as category -> instances -> per-frame records. Relationship outputs use stable `category:index` IDs within a run.
- Depth images are saved as uint16 after multiplication by 1000 (millimeter scaling). The mean intrinsic is saved in `intrinsic.txt`; exact per-frame intrinsics are saved in `intrinsics/{frame}.txt` and used by alignment.
- SAM3 image segmentation intentionally runs under CUDA bfloat16 autocast. SAM3 video predictors enter a process-lifetime BF16 autocast context that remains after model unloading; PyTorch3D rendering and MASt3R matching therefore explicitly disable the outer autocast locally. VGGT-Omega owns its internal autocast behavior; do not add a conflicting outer precision context without testing.
- Relationship parsing normalizes spaces/punctuation to underscore-form predicates. `supported_by_other_objects` requires a valid, distinct support instance ID and is applied only after the support object's floor/wall refinement.

Expected artifacts written directly by the root pipeline are:

```text
OUTPUT/
├── color/{frame}.jpg
├── depth/{frame}.png
├── extrinsics/{frame}.txt
├── intrinsics/{frame}.txt
├── intrinsic.txt
├── point_cloud.ply
├── discovered_categories.json          # automatic category mode
├── instance_masks.mp4                    # pre-dedup visualization
├── mesh_dedup_report.json                # post-SAM3D mesh-overlap dedup decisions and id mapping
├── instance_review/                      # one-scene DSH review, per-object evidence, retries and id mapping
│   ├── review_index.json
│   ├── review_report.json
│   ├── evidence/{instance}/evidence_sheet.jpg, metadata.json, ...
│   └── agent/decisions.json, instance_review_attempt*_outputs/
├── room_bounds_estimate.json             # pre-SAM3D AABB wall inner faces, per-side fallback/warnings
├── room_bounds_estimate.png              # top-down wall/floor points with old and new rectangles
├── room_height_estimate.json             # ceiling-derived/default height, candidates and fallback reason
├── structure_generation_map.json         # unique structure tracks entering the shared SAM3D subprocess
├── raw_structure_tracks.pkl              # retained SAM3 structure tracks for offline replay
├── alignment/{instance}/history.json
├── alignment/{instance}/iteration_*.jpg
├── instance_relationships.json
├── wall_candidates.json                    # candidate wall planes retained for future use
├── relations/{instance}.jpg
├── sam3d_results.pkl                       # retained raw SAM3D output (large)
├── replacements/
│   ├── replacement_manifest.json           # per-instance status, paths, dims, yaw, DSH logs
│   ├── object_images_index.json           # retained SAM3 / generated image paths per instance
│   └── {instance}/sam3_optimal_view.jpg, sam3_mask.png, sam3_mask_overlay.jpg,
│                  reference_crop.jpg, reference_cutout.jpg, front_view_candidate_*.png,
│                  front_view_candidates.json, front_view_selection.json, front_view.png,
│                  front_view_meta.json, object_review_sheet.jpg,
│                  model_program.py, out/asset/{slug}.glb, {slug}_catalog.json,
│                  dsh_attempt*/events.jsonl
├── room_structures.json                   # accepted wall-local door/window rectangles and placements
├── structure_dedup_report.json            # tracklet pair metrics, merges, conflicts and id mapping
├── room_structures_preview.png            # four wall elevations with deduplicated structure ids
├── structures/
│   ├── structure_manifest.json            # asset/fallback status, target, parts, alpha audit, world bounds
│   └── {structure}/sam3_optimal_view.jpg, sam3_mask.png, sam3_mask_overlay.jpg,
│                   reference_crop.jpg, reference_cutout.jpg, front_view_candidate_*.png,
│                   front_view_candidates.json, front_view_selection.json, front_view.png,
│                   model_program.py, out/asset/{slug}.glb, dsh_attempt*/events.jsonl
├── support_graph.json                      # legacy object-support edges, topo order, broken cycles
├── scene_structure_graph.json             # floor-rooted component graph with secondary contacts
├── support_placements.json                 # chosen component surface / fallback and Z placement per target
├── orientation_metrics.json                 # per-instance up tilt / forward elevation / final T
├── floor_material.json                    # when --floor_material is set
├── wall_material.json                     # when --wall_material is set
└── final_scene.glb
```

## Code style and development conventions

- Root code is plain Python with 4-space indentation, `snake_case` functions, NumPy/Torch array operations, and docstrings that document tensor shapes and geometry. Match the surrounding module rather than imposing a new formatter or architecture.
- Keep changes scoped. The vendored projects are large upstream codebases; do not reformat, upgrade, or refactor them when making a root pipeline change.
- Preserve sequential model loading/unloading and explicit CUDA cleanup unless a memory-aware alternative has been tested end to end.
- Preserve subprocess startup, atomic result-file writing, small-queue notification, child-liveness checks, and timeout behavior in `src/instance_generation.py`; these address observed CUDA, queue-loss, and multiprocessing failure modes.
- Be explicit about coordinate systems, matrix direction, color order, depth units, and mask shapes in any geometry-related change.
- For SAM3 changes, its project uses `ufmt` with Black 24.2.0 and usort 1.0.2; configured Black line length is 88. From `sam3/`, the documented formatting command is `ufmt format .`.
- SAM3D Objects' `CONTRIBUTING.md` specifies 2-space indentation and 80-character lines. When editing an existing vendored file, follow that file's local conventions and its upstream contribution guidance.
- Update `README.md` and this guide when changing setup, active checkpoints, pipeline stages, outputs, or runtime constraints.

## Optional scene rendering

- `outputs/render_glb_orbit.py` is the lightweight PyTorch3D preview path. It simplifies only in-memory preview meshes and supports repeated base-color UV textures with simple directional lighting; it is not a PBR renderer. On this workstation preload `$CONDA_PREFIX/lib/libgomp.so.1` for Open3D, rather than putting the entire Conda library directory on `LD_LIBRARY_PATH`.
- `outputs/render_cycles_orbit.py` is the preferred final-render path. It uses the installed `bpy 4.3.0` (Python 3.11), full GLB geometry, imported PBR floor/wall maps, explicit vertex-color materials only for `COLOR_0` meshes without usable texture/optical materials, preserved glass alpha/transmission, Cycles area/world lighting, AgX, and denoising. For each orbit frame it hides the camera-facing wall group and all its `wall_*_piece_*` objects, keeping far walls visible; this never changes the exported GLB. It logs `hidden_walls` per frame and writes 120-frame, 10-fps MP4s by default plus a first-frame PNG.
- `outputs/render_cycles_trajectory.py` replays the captured camera trajectory: it imports the same GLB with bpy, reads `extrinsics/{frame}.txt` and `intrinsics/{frame}.txt`, converts OpenCV world-to-camera poses to Blender camera matrices, and renders one frame per sampled input frame. Blender's glTF import maps the exported Y-up GLB back to the internal Z-up frame, so no extra world conversion is needed. It defaults to 1184x896, 32 samples, and 10 fps; the runner uses 5 fps for hallway and 4 fps for the ICL scene to approximate capture duration. When an estimated wall contains the captured camera, only that wall group is hidden in the affected render to avoid an all-black frame; source frames, times and hidden pieces are recorded in `capture_trajectory_camera_wall_visibility.json`. This presentation fallback never edits the GLB, wall positions or camera trajectory, and other frames retain all walls.
- `outputs/make_trajectory_comparison.py` builds the synchronized side-by-side video: the left pane is the input video sampled with the same uniform indices as `load_video_frames()`, the right pane is `capture_trajectory.mp4`, and ffmpeg/PIL compose and encode a 1776x704 H.264 MP4. It decodes both sources with `ffmpeg -vsync 0`, so pane i always corresponds to the same sampled frame.
- For this bpy-only script, use `LD_LIBRARY_PATH=$CONDA_PREFIX/lib` so its X11/SM/ICE and OpenMP runtime dependencies resolve. On WSL (`/dev/dxg`), `--device auto` selects CUDA only: the WSL `libnvoptix.so.1` may be a small stub that leaves rendering on CPU despite `Cycles device: GPU`, so it must not be preferred or used as the OptiX denoiser. Explicit `--device optix` is only for a separately verified full OptiX runtime. On native Linux, automatic selection still tries OptiX then CUDA, with CPU as the fallback. `--device cpu --threads 16` avoids GPU memory contention. Denoising selects OptiX only on non-WSL builds exposing it, otherwise OpenImageDenoise; CUDA Cycles + OpenImageDenoise has been verified on this workstation. PyPI's latest bpy may require a newer Python, so install a wheel matching Python 3.11 rather than assuming the newest release is compatible.
- Cycles cannot repair geometry overlaps or poor generated shapes. Avoid simultaneous rendering and model inference when their GPU memory use approaches the 24GB workstation limit.

## Testing and validation

The root `tests/` directory contains focused checks. Run them with `python -m unittest discover -s tests`. Full pipeline verification uses the scene runs below. The only checked-in GitHub Actions workflow is `sam3/.github/workflows/format.yml`, which checks SAM3 formatting on pull requests.

For lightweight syntax validation after Python edits:

```bash
python -m compileall -q main.py src
```

Stage 3.5 / Stage 5 artifacts can be audited without reloading models:

```bash
python outputs/validate_stage35.py outputs/<scene_dir>
```

It reports replacement/fallback counts, per-instance part counts, the support graph/order, selected surfaces, Z-placement error, post-placement footprint overlap, Stage 5 orientation metrics (max up tilt, instances over 2/5 degrees, wall-plane deviation, support-surface normal tilt), retained object images (missing files listed), the post-SAM3D mesh-dedup decisions recorded in `mesh_dedup_report.json`, and the room-bounds estimation summary in `room_bounds_estimate.json`. `outputs/run_prompt_v2_pilot.py --pilots bench_0 desk_0 --workers 2` runs the appearance-focused prompt pilot (bbox hard gate + visual comparison sheets); it deliberately does not use an image-similarity pass gate. `outputs/repair_support_placement.py` can re-evaluate one already-exported support placement (it rebuilds target/support parts from `final_scene.glb`, applies the same surface placement, and rewrites the affected nodes) without rerunning the GPU stages. `outputs/run_stage35_batch.py --output_root <dir>` runs the two-scene batch into a chosen output root; the default batch configuration now uses `--dsh_reasoning_effort max --replacement_timeout 1200 --replacement_model_timeout 1320 --alignment_rotation_mode yaw`, with 3 Agent rounds × 6 objects when optimization is enabled. Replacement GLBs are validated again with `trimesh` (bbox against the SAM3D local extents); exported GLBs always carry the sample-wise filenames used by the cycle of `outputs/render_cycles_*.py` tools.

When `instance_review/review_report.json` exists, the validator also checks review completion, decision/evidence coverage, old/new ID mappings and agreement with final furniture/structure manifests. A failed enabled review is an acceptance error even though its candidates were safely retained.

Structural validation additionally checks `room_height_estimate.json`, `room_structures.json`, `structure_dedup_report.json` and `structures/structure_manifest.json`: ceiling/default height consistency, complete-SAM3D size and wall-constraint sources, door-bottom/window placement, unique IDs, exported world bounds, transparent window parts, retained images, wall-minus-opening area, opening containment/conflicts and wall-piece intrusion are reported; height or enabled structural errors make the validator fail. `outputs/estimate_room_structures.py` provides the cached-scene SAM3D-placement smoke path. The two-scene batch runner also uses ffprobe plus full ffmpeg decoding to verify its 120-frame orbit, 200-frame trajectory and 200-frame synchronized comparison videos and writes `videos/video_validation.json`.


For behavioral changes, run the real hallway example in a fresh output directory with all checkpoints and CUDA dependencies available:

```bash
python main.py \
  --input_video ./assets/example/hallway.mp4 \
  --output_path ./outputs/hallway_full_check \
  --max_frames 200 \
  --alignment_radius 2 \
  --alignment_iterations 3
```

Check for a zero exit status and inspect the point cloud, mask video, depth/camera outputs, and final GLB; compilation alone does not exercise model APIs, coordinate transforms, segmentation, or SAM3D subprocess IPC. Generated outputs are large and ignored by Git.

The floor-enabled automatic hallway run in `outputs/hallway_wood_floor` completed successfully on 2026-11-06: 200 frames, 9 discovered categories, and 14 deduplicated instances. Its GLB was reloaded and validated as 14 object meshes plus one textured floor (2,599,164 vertices and 5,198,078 triangles), with four embedded floor maps and a floor top at Y=0. Mean best alignment IoU increased from 0.546 to 0.733; this is not a guarantee of correct physical layout. Both the existing-scene preview and the new full-pipeline result have Cycles-rendered, full-geometry 960x720 videos at 120 frames/10 fps/12 seconds, and both passed full ffmpeg decoding checks. The Cycles path supports explicit `--device cuda` and `--device optix` as well as automatic selection.

The final floor-aligned wall run is `outputs/hallway_textured_room_v2` (2026-11-07): 200 frames, 10 discovered categories, 15 instances, and a validated GLB with 15 objects plus one floor and four walls (2,795,474 vertices, 5,590,452 triangles). Every wall's inner plane and span match the floor perimeter; no interior plane candidates are used for this presentation geometry. Its Cycles video is 960x720, 120 frames, 10 fps, and 12 seconds, with per-frame foreground-wall hiding verified across all four sides and full ffmpeg decoding. The earlier `hallway_textured_room` attempt was stopped because its wall-plane-derived positions were incorrect and is not a validated result.

The first closed-structure batch is `outputs/new_batch_room_structures_v1` (2026-11-17). Hallway completed end to end and, after repairing an IoU=0.2403 window-opening conflict recorded in `structure_conflict_repair.json`, contains 2 doors + 2 windows with 4 real openings and 35 wall pieces; all 4 structural assets are generated (0 fallback), transparency and GLB bounds validate, and there are no overlap errors/warnings. Its 120-frame 960x720 orbit, 200-frame 888x672 trajectory at 5 fps and 200-frame 1776x704 synchronized comparison all pass ffprobe and full ffmpeg decoding; `batch_summary.json` marks hallway `ok=true`. The ICL attempt is **not complete**: DeepSeek returned 402 Payment Required during Stage 5 relation inference, so its intermediate directory has no validated final GLB/videos and must not be counted as a completed scene or replaced with stale relationship data.

The independent-height/SAM3D-structure batch is `outputs/new_batch_room_structures_v2` (2026-11-18). Both scenes completed all pipeline and rendering steps with `batch_summary.json` reporting `ok=true` and every step exit=0. Ceiling-derived heights are 0.820820 (hallway) and 0.874063 (ICL) in reconstruction units, not independently calibrated physical metres; the 2.8 fallback was not needed. Hallway has 8/8 furniture replacements including painting, 1 door + 1 window, 15 wall pieces and 2 openings. A second SAM3D door is explicitly rejected because its complete height 0.8304 exceeds the ceiling 0.8208, not silently shortened. ICL has 14/15 furniture replacements plus the original SAM3D television fallback and both paintings. Its two same-door candidates were merged using same-wall centroid/AABB/surface-proximity evidence and reassigned to `y_max`; the final scene has 1 door, 8 wall pieces and 1 opening, with recovery details in `structure_repair.json`. Both scenes have 120-frame 960x720 orbit videos, 200-frame 888x672 trajectory videos and 200-frame 1776x704 synchronized comparisons (5 fps hallway, 4 fps ICL); all six pass ffprobe and full ffmpeg decoding. Latest four-timepoint contact sheets were inspected, and both `stage35_validation.json` files have empty room-height/structure error lists.

For public-video batches, `outputs/download_indoor_videos.py` validates and downloads explicit manifest entries under ignored `inputs/`, records provenance and checksums, and writes six-timepoint previews. `outputs/run_indoor_batch.py` serially runs the current textured-room pipeline and Cycles renderer under `outputs/batch/`, validates scene/texture/wall-floor contracts and the 120-frame video, and records per-scene reports plus `batch_status.json`. It supports validated-artifact reuse, isolated retry directories, and per-scene failure reporting; never count a partial output as a completed scene. No downloaded video or generated batch output is committed to Git.

For research-dataset inputs, `outputs/prepare_reconstruction_inputs.py` converts official TUM RGB AVI or ICL-NUIM TUM-compatible RGB archives to CRF-12 MP4 without resizing, safely extracts only ICL RGB frames, preserves trajectory order, and writes provenance, checksums, and six-timepoint previews. Use a separate `--output_root` for a new batch and pass `--expected` matching the selected number of videos. Do not describe synthetic ICL trajectories as real recordings.

The vendored trees have very limited test coverage. A focused SAM3 mask utility test can be run explicitly when relevant:

```bash
cd sam3
pytest sam3/perflib/tests/tests.py
```

`sam3/scripts/qualitative_test.py` is a separate checkpoint-dependent qualitative inference script, not a root integration test. No root Dockerfile, release workflow, deployment script, or hosted-service configuration exists; deployment is currently a manual local Conda/GPU installation followed by CLI execution.

## Security and licensing

- Never commit `.env`, API keys, Hugging Face tokens, model checkpoints, or generated outputs. Keep secrets in the ignored `.env` file and use authenticated CLI tooling for gated model downloads.
- `.env.example` contains placeholders only. Automatic modes send selected video frames and annotated instance images to the configured DeepSeek API. Never print authorization headers, API keys, or request bodies containing credentials.
- Only load trusted checkpoints. Model loading uses `torch.load`, MASt3R dynamically constructs its checkpoint architecture, and SAM3D dynamically instantiates its local Hydra configuration.
- The root project is MIT-licensed, but bundled SAM3, SAM3D Objects, VGGT, VGGT-Omega, and MASt3R components and checkpoints have their own licenses and access terms. MASt3R code is CC BY-NC-SA 4.0 and its checkpoints have additional dataset terms. Preserve license files and check terms before redistribution or commercial use.


## Optional MoGe-3 metric-scale calibration (2026-11-18)

- `main.py --metric_scale` applies scale after the initial final GLB export. With `--room_material_fit`, the pipeline also estimates scale before SAM3D to fit the provisional shell in metric units. Generation runs in reconstruction units. Calibration requires `models/MoGe3/moge-3-vitg/model.pt` and `MoGe/.venv/bin/python`. Configure it with `--moge_checkpoint`, `--moge_python`, `--metric_scale_candidates`, `--metric_scale_resolution_level` and `--metric_scale_num_tokens`. Keep MoGe-3 in its isolated environment and pass its `.venv/bin/python` symlink to preserve access to the virtual environment's packages. Triton refinement needs a C/C++ compiler. The subprocess chooses `CC/CXX` from system or Conda compilers (GCC 12.4 on this workstation) when they are not explicitly set.
- Official setup is `conda create -n Vid2Scene-MoGe -c conda-forge python=3.11 uv`, then `conda run -n Vid2Scene-MoGe uv sync --directory "$PWD/MoGe"`. Download the public `Ruicheng/moge-3-vitg` `model.pt` with `MoGe/.venv/bin/hf download ... --local-dir models/MoGe3/moge-3-vitg`; `HF_XET_HIGH_PERFORMANCE=1` enables the official parallel Xet transport. For slow networks, `python outputs/download_moge_model.py --workers 32 --chunk-mib 32` uses resumable parallel ranges against the official pinned revision and verifies the full official SHA-256 before creating `model.pt`. Preserve MoGe's MIT license, its DINOv2 Apache-2.0 notice and dependency/model terms.
- `src/metric_scale.py` preselects frames using existing VGGT ceiling-plane support, image sharpness/exposure and coverage. Legacy scenes need SAM3 image segmentation only for shortlisted room-shell frames; new `--metric_scale` runs save `metric_scale/room_shell_masks.npz`. `outputs/infer_moge_metric.py` runs in the isolated interpreter with the exact saved horizontal FOV and original image dimensions. It writes float32 camera-space point/depth/normal arrays and a pixel-aligned mask without resizing the output.
- Scale fitting uses eroded ceiling pixels whose saved uint16 VGGT depth lies near the original ceiling plane. MoGe metric points are transformed with the inverse of the saved OpenCV world-to-camera extrinsic, then filtered by horizontal-plane RANSAC, residuals, normal, camera clearance and valid correspondences. The factor is the robust median of corresponding camera-ray lengths. One frame is selected by geometric quality, never by closeness to an assumed 2.8 m height and never by averaging per-frame scales. Failed checks leave the scene unscaled and record reasons; do not silently replace a failed MoGe estimate with `2.8 / old_height`.
- `src/scene_scale.py` applies `S=diag(s,s,s,1)` to final world geometry and point cloud, `t_new=s*t` to world-to-camera extrinsics and `depth_new=s*depth`; `R` and `K` are unchanged. Local replacement/SAM3D meshes and texture UVs are unchanged. World-space JSON fields are updated by explicit schemas, not recursive multiplication of arbitrary numbers; angles, normals, confidence, area ratios and historical config thresholds stay fixed. Areas multiply by `s^2`, and effective physical texture periods by `s` because UVs do not change. `structure_manifest.json` local target dimensions remain SAM3D-local.
- The original final files and videos are moved to `metric_scale/pre_scale/`; staged output is then installed. Normal repeated application is idempotent. Raw `sam3d_results.pkl`, alignment history and dedup reports remain in reconstruction units and are labelled as such. `outputs/estimate_room_structures.py` divides calibrated camera translations/wall bounds/height by the applied factor before replaying raw SAM3D data. Never mix calibrated world units with those caches.
- `metric_scale/metric_scale_report.json` records model/checkpoint SHA-256, selected frame, per-frame fit/rejection diagnostics, factor, before/after room dimensions and the estimate-not-measurement limitation. `metric_scale/scale_validation.json` compares real GLB node world vertices, faces, UVs, point cloud, every camera/depth frame and reprojection; it must pass before a calibrated scene is accepted. `outputs/validate_stage35.py` requires these checks when a scale report exists.
- Resume an old output without rerunning VGGT/SAM3D/DeepSeek/Seedream/DSH:

  ```bash
  python outputs/calibrate_metric_scale.py outputs/<unscaled_scene> --output_dir outputs/<new_scene>
  python outputs/run_stage35_batch.py --scene all \
    --scale-from-root outputs/new_batch_room_structures_v2 \
    --output_root outputs/new_batch_metric_scale
  ```

  Resume output must be a separate directory and the source is never overwritten. The batch runner then re-renders the standard 120-frame orbit, 200-frame captured trajectory and synchronized input comparison, plus `videos/scale_orbit_comparison.mp4` (1920x720, 120 frames, 10 fps) and before/after previews. It fully decodes every video. MoGe supplies an estimated metric scale, not a measurement guarantee; uniform geometry+camera scaling preserves ideal projections, so similar before/after videos are expected and do not alone validate the absolute factor.


## MoGe-3 metric results and WSL CUDA validation (2026-11-18)

- `outputs/new_batch_metric_scale/` is an **offline resume** of `new_batch_room_structures_v2`, not another from-scratch full-pipeline run. The original scenes are unchanged. MoGe-3 ViTG was deployed in its isolated environment and the official checkpoint passed size/SHA-256 verification. A real 592x448 frame at resolution level 9 with three refinement steps used about 6.86 GiB peak CUDA memory.
- hallway selects frame 49 with factor `3.042366982`; estimated room W×L×H is `4.495 × 7.424 × 2.497 m`. Ceiling scale MAD is 1.26%, and floor/wall auxiliary factors differ by about 1%–3%. Door/window openings are about `1.150 × 2.227 m` and `1.162 × 0.769 m` (width×height), with a 0.934 m sill; the bag support is 0.461 m high. ICL selects frame 8 with factor `2.792170412`; room size is `4.764 × 4.673 × 2.441 m`, ceiling MAD 0.74%, and its door is about `1.069 × 2.041 m`. These are MoGe estimates, not physical measurements or proof that the pre-existing AABB bounds are correct.
- `metric_scale/metric_scale_report.json`, `scale_evidence.jpg` and `scale_validation.json` audit candidate rejection, inliers, model metadata, room sizes and actual scene/camera/depth consistency. Both Stage 3.5 validations and all eight H.264 videos pass. Every scene has the 120-frame orbit, 200-frame captured trajectory, 200-frame input comparison and 120-frame before/after orbit comparison; contact sheets were inspected. The latest `batch_summary.json` has `ok=true` for both scenes.
- WSL device warning was verified empirically: the stock `/usr/lib/wsl/lib/libnvoptix.so.1` is only about 14 KB. The previous OptiX-first `auto` logged GPU but behaved like CPU rendering. Forcing CUDA allocated about 2.7 GiB and reduced a 64-sample 480x360 frame from about 1.85 s to 0.4 s. `outputs/render_cycles_orbit.py` now selects only CUDA for automatic WSL rendering and avoids the OptiX denoiser there; native Linux retains OptiX→CUDA→CPU. The shared trajectory renderer uses the same configuration. The final CUDA batch took 335.9 seconds versus 2276.5 seconds for the previous backend, with all video and scene validations passing. The batch timings exclude model downloads, cached preparation and ICL scale application performed separately.


## Unified review batch validation (2026-11-19)

- The multi-prompt window experiment had limited benefit and was reverted after this batch; current code again uses one `window` prompt. The following measurements remain historical results of that experimental batch.
- `outputs/new_batch_instance_review_v1/` contains fresh full-pipeline runs, not old-asset resumes. Hallway reviewed 11 post-dedup candidates, rejected the wall-shell `whiteboard:0`, retained painting and replaced all 7 remaining furniture assets. Three window prompts produced 42 raw tracks; seven compatible tracks merged across prompts, with one final window and one door passing structure/video validation.
- ICL initially hit repeated DSH `MALFORMED_RESPONSE` refusal errors. The review now retries and uses content-neutral display evidence without changing source images or assets. Its offline evidence-only retry completed on attempt 3 with 17 accept, 1 uncertain and 0 reject, so existing geometry remained unchanged; the validator and all original videos were rechecked. ICL has 17 reviewed furniture instances (16 replacements plus television SAM3D fallback) and one door.
- `outputs/new_batch_instance_review_metric_v1/` is the MoGe resume of those new scenes. Hallway uses frame 49, factor `3.042366982`, estimated W×L×H `4.645 × 7.424 × 2.497 m`; ICL uses frame 11, factor `2.814382308`, `4.802 × 3.423 × 2.461 m`. These are estimates, not measurements. Both actual scale validations, review/structure reports and all eight final videos pass; four-timepoint contact sheets were inspected.
- Scale-batch logs are written as `{scene}_metric_scale.log` outside the destination scene. Do not create `destination/metric_scale.log` before `calibrate_metric_scale.py`: a nonempty destination without its source marker is intentionally rejected.
- The reader-facing concise technical briefing is `docs/workflow_at_a_glance.md`, with a deliberately simple six-stage SVG/PNG diagram retaining the principal models and Agent roles; the fuller current pipeline is in `docs/system_overview.md`, and key contracts are in `docs/implementation_details.md`. SVG and PNG diagrams are synchronized.


## Current post-export Agent stage

The optional `src/scene_agent/` stage runs after MoGe-3 calibration and before final batch rendering. Use `outputs/run_scene_agents.py <metric_scene> --max-rounds N` to optimize an existing export or `outputs/run_stage35_batch.py --agent-optimize --agent-rounds N` for the integrated batch. The cap defaults to three, and the coordinator can stop early when no actionable candidates are available outside cooldown. In the batch runner, `--skip-pipeline --agent-optimize --agent-rounds 0` renders an existing export without optimization attempts. `agent_optimization/<run_id>/run_report.json` records the effective cap, rounds and final revision. Round indices in the JSON start at zero.

Optional `--routing swarm` lets role Agents request handoffs for a scoped object and base revision. The runtime validates destinations, resolves original-track evidence through the review ID mapping, and keeps candidate acceptance in the serial revision workflow. Use a fresh run ID. `handoffs.json` audits routing and evidence provenance. `agent_budget.json` records job starts and reported usage. Swarm defaults to at most 100 job starts, 60 handoffs per run, and 4 per object per round. The optional metered-token threshold stops new jobs once reported uncached input plus output reaches the threshold. In-flight work may finish above the threshold. The batch equivalent is `--agent-routing swarm` with the corresponding `--agent-max-*` flags.

Important contracts:

- `scene_state.json` is the current authoritative editable state; original Stage 3.5/5 JSON remains historical provenance. `outputs/validate_stage35.py` overlays current structure bounds/openings when validating an accepted revision.
- `scene_structure_graph.json` mirrors the state's floor-rooted component graph. Every resolved object has one outgoing primary `supported_by` or `attached_to` edge. Components have one `attachment_kind=assembly` owner edge. Keep unresolved relations and object-level fallbacks labelled. `touching` and `leans_against` are checked separately against GLB geometry and are excluded from the primary DAG. Only reviewed `required` secondary edges gate acceptance. Legacy v1 primary graphs remain readable.
- Every object has a stable UUID, explicit GLB root, `canonical_to_world`, permanent `baseline_node_names`, sand3d source/GLB/catalog hashes, all candidate/selection evidence and support/structure records.
- Every patch requires `base_revision`; accepting also requires the current revision to equal the candidate parent. Each revision retains its GLB, state, patch, validation and `physics_report.json` for rollback.
- Rebuilds start from `scene_revisions/r000000/final_scene.glb`. Exclude both permanent baseline nodes and current replacement nodes; never allow renamed old/new parts to coexist. `unexpected_glb_part` is a hard validation error.
- Physics uses AABB only for broad-phase rejection, then actual-mesh surface samples and room points. Closed, consistently oriented proxies use SDF; open proxies use nearest-surface/ray-parity estimates and must be labelled limited. Query failures never count as passes. Selected support-surface contact is exempted in both query directions. New/worse high-confidence issues block; inherited baseline issues stay visible for repair.
- Placement Planner distinguishes pose, size, canonical-axis and room causes. `update_transform` accepts finite XYZ translation and roll, pitch and yaw about world X, Y and Z. It applies those rotations in that order about the object center. `set_asset_dimensions` uses positive absolute canonical dimensions and a matching sand3d rebuild. The size operation preserves world scale and the XY/bottom anchor. Support chains are reseated and candidates go through physics and visual review. For axis-permuted pillows and cushions, `set_asset_axis_permutation` exchanges depth and height so a rebuilt broad face can stand upright. Significant open-mesh pair estimates are reviewed for both participants. Original `floor_fallback` walls may expand with reviewed evidence. Attached structures require explicit wall-normal relocation and rebuilt openings.
- `evidence.py` selects structure candidate views across all frames using complete projected model boxes, frontality, image extent and temporal diversity, then adds the original SAM best frame. `set_structure_geometry` retains cited captured frames in `structure.evidence_frame_ids`; later revisions prioritize these external views rather than letting a revised model's own projection score discard them. Model-box completeness is not proof that the real structure is unclipped. Rebuilding updates legacy pose depth/sill metadata from actual GLB bounds.
- Critic/Planner/Modeler/Verifier jobs for structures receive the same multiview evidence. Furniture normally retains the single optimal captured frame plus all three generated candidates and original crop/cutout.
- Support repairs and their support object form one review group. A same-surface recomputation whose matrix changes by at most 1e-5 m is a no-op and must not mark the target changed; genuine support/surface changes still require review. Mask-IoU regressions from asset rebuilds, size/room/opening corrections or support relocation require explicit independent visual review. A transform with real evidence, a stated reason and a blocking parent physics issue also enters `physics_placement_review`; do not let an incomplete mask mechanically block collision repair. Ordinary free-transform regressions without those prerequisites remain hard failures.
- Door and window repairs use the assigned wall and captured views. `set_structure_geometry` combines the opening, depth and projection with a matching sand3d rebuild. The opening must fit inside the wall and the assembly must extend through it. The rebuild supplies the canonical width and height, and the standalone opening operation can scale an existing asset. Occluded-window completion requires explicit top geometry and two distinct captured frames. Independent multiview review precedes acceptance.
- `add_object` adds furniture/decor only through a new revision: require a new `category:index`, isolated sand3d asset with matching target, finite pose, explicit wall/floor relation, and retained real-image mask/review metadata. Never invent missing objects from text alone. The workflow renders the parent scene at the new object's evidence frame and supports an empty before-object brief; independent verification must confirm existence, placement and non-duplication before acceptance.
- For furniture, `segmentation_review` proposes a staged `remove_object` revision. The independent removal Verifier compares matched before/after captured views and original mask evidence. Confirmed duplicates must cite evidence for the retained instance. Uncertain cases keep the object, and removals are checked individually against the latest accepted scene.
- `texturing.py` is restricted to flat artwork; do not apply it to furniture or glazing.
- Blocking physics cannot be downgraded by a visual Critic. `_merge_assessment()` preserves the physical severity/action/`physics` payload and maxes severity while retaining visual evidence; `_assessment_priority()` schedules all blocking room/interpenetration issues before appearance work, descending by `max_depth` (room violations win ties). Each round records `priority_order` and `deferred_by_budget`, so a severe issue such as `sofa:1` cannot disappear merely because the visual critic recommends `none`. Focused `--instances` runs filter both visual and scene-wide physical assessments after merging; never allow an unselected physical issue back into the focused queue.
- In a metric scene, the Planner can change an unresolved primary relation to floor support using captured images of the object's base. `set_floor_support` seats the mesh on the floor, updates the primary relation and records the source images and measured placement. The patch can include a sand3d size correction to keep visible parts at their observed height. An independent Verifier reviews the cited views and before/after renders. Leaning hypotheses remain available for planning and are checked against the actual side or back component. Only verified contacts enter the graph. Required contacts gate acceptance.
- `validation.json` records the comparison against the parent for each physics issue. Physics samples use a stable geometric order for vertices and triangles so a GLB re-export can preserve the same sample locations. Parent reports from older sampling versions are recalculated before comparison. New or worsened high-confidence penetrations, newly encroached room boundaries and failed physics queries block a revision. An inherited problem can remain visible in a verified, improved revision. The Verifier should record residual depth and area as remaining work and judge the visual and physical change as a whole.
- Defaults are 3 rounds × 6 shared asset/placement objects with 3 workers and one-round failure cooldown. DSH Critics use at most three objects per group and two attempts; direct per-object DeepSeek JSON remains the fallback. Modeler timeout is 1320 seconds and timeout artifacts require fresh deterministic/independent audit.
- API evaluation/modeling may parallelize. Captured-view rendering, revision merge and acceptance are serialized; avoid overlapping GPU evidence rendering with a near-memory-limit pipeline run.

Additional ignored artifacts: `agent_optimization/`, `scene_revisions/`, `scene_state.json`, `videos/agent_baseline_orbit.mp4`, and `videos/agent_orbit_comparison.mp4`. Direct Python utilities under `outputs/` remain versioned; generated scenes, Agent workspaces, logs and videos do not.


## End-to-end validation record (2026-11-20)

`outputs/new_batch_agent_pipeline_v1/` contains the final fresh 200-frame hallway and ICL runs with MoGe-3 and post-export Agents. Final revisions are hallway `r000004` (9 objects) and ICL `r000005` (11 objects). Hallway uses multiview window frames 8/10/147/159; ICL has two audited artwork textures and one retained television SAM3D fallback. Rejected plant/window candidates and the timed-out geometry Planner were not applied.

Both `batch_summary.json` entries are `ok=true`; all pipeline/render/validation steps used for the final serial pass exited zero. Each scene has five fully decoded H.264 videos, and four-timepoint contact sheets were inspected. Current revision validation reports have empty error lists, original `validate_stage35.py` passes, accepted root GLBs hash-match their revision GLBs, and `python -m compileall -q main.py src` passes. Generated contact sheets, scenes, logs and videos remain ignored by Git.

This is evidence of a working, materially improved pipeline, not a claim of photorealism or complete segmentation. Glass/exterior foliage, sparse plants and incomplete SAM3 evidence remain limitations; metric room sizes remain MoGe-3 estimates rather than measurements.

Follow-up validation on 2026-11-20: Seedream's default is now `doubao-seedream-5.5`, with the same two-image occlusion-completion/canonical-front prompt. An actual ICL `sofa:0` request produced a continuous complete backrest rather than the old model's central gap; inputs, result and comparison are retained under `replacements/sofa_0/seedream_55_test/`. This is an image-generation test, not a rebuilt 3D sofa. ICL's original 10.5–12.5-second trajectory black frames were caused by the captured camera entering fallback-estimated `wall_2` (source frames 41–49). The trajectory renderer now hides only the intersecting wall group in those nine render frames and writes `capture_trajectory_camera_wall_visibility.json`; geometry, cameras and current revision `r000005` remain unchanged. Both replacement videos were regenerated, the near-black scan is clean, and all five ICL videos pass full decoding and their frame/format contracts.

## Fresh ICL Seedream 5.5 run (2026-11-22)

`outputs/icl_living_room_seedream55_full_20261122/icl_living_room/` is a new full 200-frame run, not a resume or an overwrite. `ARK_IMAGE_MODEL=doubao-seedream-5.5` was explicitly set for the batch because the local `.env` still overrides the code default with the old model; all 11 front-view metadata files confirm 5.5. The complete run took 11664.2 seconds. `batch_summary.json` is `ok=true`, and pipeline, two Agent rounds, MoGe-3, rendering and validation all exited zero.

Final `r000002` has 10 furniture objects plus one door; all initial furniture and structural replacements succeeded without SAM3D/simple-structure fallback. Agent round 0 accepted the door and picture frame 0; round 1 accepted the door and both picture frames. Television Agent modeling failed, so its existing valid replacement was retained. Current revision validation has empty errors and warnings, and the root GLB hash matches `r000002`. MoGe-3 estimated factor 2.814766996 and room W×L×H approximately 4.802 × 3.105 × 2.462 m, not a physical measurement.

All five videos pass format/frame-count/full-decode checks and their four-timepoint contact sheets were inspected. Only source frame 62 required the recorded render-only `wall_2` hiding rule; the old 11-second black interval did not recur and the full near-black scan is clean. This is a complete engineering output, not a claim of visual correctness: this run's Seedream 5.5 sofa front view still has an incompletely reconstructed central backrest, showing generation variability, and television refinement/local room-camera geometry can remain imperfect.

Subsequent captured-view diagnosis showed that the first-20-second wall views were not camera-orientation errors: all 200 extrinsic/intrinsic files match the older correct-view run exactly. The unsupported `y_min` floor fallback at -0.849890 m placed source frames 0–62 outside the room shell, so the wall occluded the interior despite valid object mask projections. Current final revision **`r000003`** moves only that unsupported side outward to -1.253759 m and rebuilds the floor/walls; the three SAM-supported walls, every object transform/asset and all cameras remain unchanged. The revised room length is approximately 3.509 m, still an estimate rather than a measurement. `r000002` remains available for rollback.

`r000003` passes all 11 object-mask comparisons, support/provenance checks and actual GLB floor/wall/camera-containment checks with no errors or warnings. All five videos were regenerated and fully decoded; `videos/first_20_seconds_contact_sheet.jpg` covers every two seconds through 20 seconds, and the full near-black scan is clean. `capture_trajectory_camera_wall_visibility.json` now has **zero hidden-wall corrections**, so the final video does not depend on the renderer hiding the erroneous wall. Generated `room_bounds_camera_containment.json` and the revision-local `room_camera_repair.json` retain the diagnosis, old/new bounds and final validation.


## Three-candidate and physics-aware ICL validation (2026-11-23)

The current asset path generates three independent Seedream 5.5 candidates with the same prompt and cutout/crop inputs. One DSH job reads every candidate and original evidence, records the choice, then builds sand3d within a 1320-second budget. The post-export Agent defaults are 3 rounds × 6 shared asset/placement objects with 3 workers. `src/scene_agent/physics.py` adds actual-world-mesh room/pair checks, and `placement.py` adds bounded transform, sand3d-size and fallback-room operations.

`outputs/icl_living_room_seedream55_candidates_physics_20261123/icl_living_room/` is a fresh 200-frame run. Final `r000004` contains 15 furniture objects and one door: 14 furniture replacements plus one recorded SAM3D television fallback, and one replaced door. Every successful replacement has three retained candidates, a validated selection and Seedream 5.5 metadata.

The original unified review repeatedly failed with `unsupported stop reason refusal`. `run_direct_review()` now provides per-instance direct DeepSeek JSON fallback with the same complete evidence validation. The offline retry completed 11 accept, 5 uncertain and 0 reject decisions without changing the GLB; incomplete fallback coverage would not be marked applied. A subsequent zero-modification batch render completed with `batch_summary.json` `ok=true`. All five videos pass full decoding and format/frame checks, the trajectory near-black scan has no hits, no render-only wall hiding is recorded, and the root GLB hash matches `r000004`. Contact sheets are `videos/final_comparison_contact_sheet.jpg` and `videos/final_orbit_contact_sheet.jpg`.

This is engineering completion, not a claim of photorealism or full physical correctness. The final physics report still records 5 high-confidence and 2 estimated/minor issues, including sofa/plant/door room violations and local furniture interpenetration, plus an inherited support-surface warning. Pillow orientation, foliage and some materials remain visibly procedural. See `scene_revisions/r000004/physics_report.json`, `stage35_validation.json` and `instance_review/review_report.json` before treating the scene as physically resolved.


## Physical-priority follow-up to r000004 (2026-11-23)

The physical-priority Agent rerun continued from the previous ICL `r000004` without rerunning video reconstruction. Physical assessments can no longer be downgraded by visual Critics; blocking room/pair issues are scheduled before appearance work by descending depth, and focused instance filters also apply to scene-wide physics. Accepted revisions were `r000005`, `r000007` and `r000008`.

- `r000005` expanded only the unsupported `y_min` fallback wall from -1.2538 to -1.7213 m, rebuilding floor/walls. The 41.7 cm `sofa:1` room violation was removed; SAM-supported walls and the door stayed unchanged.
- `r000007` accepted picture-frame 1 and floor-lamp asset/size revisions; `r000008` accepted throw-pillow 0 appearance and support improvements.

A focused follow-up addressed `throw pillow:2` on `sofa:1`. Pillow/cushion-only `set_asset_axis_permutation` swaps depth/height without changing dimension magnitudes and requires upright rebuilt sand3d geometry plus support reseating. Rejected `r000009`/`r000010` exposed double scaling and residual arm contact respectively. The dimension tool now keeps canonical-to-world scale unchanged because the rebuilt GLB already has the new target size. A bounded -0.12 m Y contact correction and support reseat produced accepted `r000011`.

Final `sofa:1` has no physics issue; pillow 2 is about 0.421 m high and mask IoU improves from 0.315 to 0.447. Physics totals changed from 5 high-confidence + 2 estimated/minor issues to 4 + 1; other objects' plant/door/sofa-pillow/TV-stand issues remain. All old and rejected revisions are retained.

The final zero-modification batch is `ok=true`; root GLB hash matches `r000011`, all five videos fully decode, the trajectory near-black scan is clean and no render-only wall hiding is used. Updated contact sheets are `videos/final_comparison_contact_sheet.jpg` and `videos/final_orbit_contact_sheet.jpg`.


## Sofa back-panel and pillow joint repair (2026-11-23)

A visible white bar across `sofa:0` was traced to its internal `back_panel`, not an extra scene object. The assembly omitted Y placement, leaving the rear structural panel at local Y=-22..22 mm through the seat. A focused Modeler moved it behind the back pads (center Y=198 mm, rear Y=220 mm) while preserving bbox and named seat surfaces.

The geometrically valid `r000012` was not accepted because independent review found throw-pillow 1 still flat and intersecting the back pads. A joint revision reused the panel correction, rebuilt pillow 1 upright with the pillow-only depth/height permutation, and reseated it. Accepted `r000013` removes all physics issues attributed to `sofa:0` and its two pillows. Pillow-1 mask IoU improves from 0.390 to 0.593; the sofa projection is essentially unchanged. Scene totals are now 3 high-confidence and 0 estimated/minor issues, with plant/door/TV-stand issues remaining.

Support-chain recomputation now skips same-surface matrix no-ops within 1e-5 m so numerical micro-snaps do not trigger irrelevant visual review; genuine support changes remain grouped. The final zero-modification batch is `ok=true`, the root GLB hash matches `r000013`, all five videos fully decode, no near-black trajectory frames or hidden-wall corrections are present, and the final contact sheets have been visually inspected.


## User-directed pillow appearance override (2026-11-23)

This follow-up ended at **`r000014`**, based on `r000013`. The user explicitly requested appearance-only correction without another complete Agent acceptance cycle. The burgundy pillow retains its dimensions but uses square (not round/oval) upright sand3d panels; the blue pillow uses the pillow-only depth/height permutation and is reseated on `seat_cushion_right_body#0`; the green pillow has an exact +90 degree world-Z yaw about its unchanged bounds centre. The latter uses `allow_pillow_quarter_turn`, which permits no translation and is rejected for non-pillow/cushion objects or non-right angles.

Captured-camera frames 16/89/170 and four orbit views were inspected before acceptance. Deterministic geometry/support/physics validation used `mask_iou=False` as requested, has no new/changed-object errors or blocking physical regressions, and is not represented as a complete independent visual review. The three inherited plant/door/TV-stand issues remain. The root GLB hash matches `r000014`; the zero-modification batch is `ok=true`, all five videos fully decode, near-black scanning has no hits and no camera-wall hiding corrections are used. Final contact sheets are `videos/final_comparison_contact_sheet.jpg` and `videos/final_orbit_contact_sheet.jpg`.

## Ten-round ICL living-room validation (2026-12-05)

`outputs/icl_agent_10round_rerun_20261205/` contains a fresh 200-frame run on `icl_living_room_kt0.mp4` with a manual category list, Seedream 5.5, the Codex backend and MoGe-3 calibration. The batch used `--agent-rounds 10` and completed all ten rounds in about 2 h 19 min of Agent time. The full run took about 3 h 41 min. Round 9 accepted the final revision `r000016`, which contains 12 furniture instances and one door. Round 10 proposed a removal that the independent Verifier rejected. The root GLB matches the accepted revision, the scene validator passed and all five videos fully decoded.

High-confidence physics issues fell from six in `r000000` to zero in round 3's `r000007` and stayed at zero in the final revision. The early rounds moved the fallback `y_min` wall outward, stood the pillows upright, corrected the door geometry and seated the planter on the floor. The remaining room warning is a 3.4 cm overlap between `sofa:1` and the SAM-supported `x_max` wall. Rounds 4–10 took about 78 minutes and mainly refined appearance. Across the same 13 instances, object-only mask IoU with the evidence frame corrected rose from 0.636 at baseline to 0.742 at round 3 and 0.747 at the end. The plant's partially visible leaf silhouette still differs from the capture.

Frames 197–199 show a dark furniture corner at the bottom edge in front of the sofa with the green pillow. Its full shape and category remain uncertain. The model retains a small reconstructed fragment under `tv stand:1` after five unsuccessful removal proposals. Instance review renumbered the original `tv stand:2` to `tv stand:1`, and the scene state's metadata lookup by final ID picked up the rejected track's frame 98. The stored IoU from that frame is zero. Replaying the same mask evaluation at the original track's frame 199 gives IoU 0.290. When reviewing a renumbered object, trace its original ID through `instance_review/review_report.json` before using the stored IoU.

Local audit artifacts include `batch_summary.json`, `captured_view_comparison.jpg`, `revision_comparison.json`, `renumbered_instance_mask_iou_replay.json` and the scene's `run_report.json` under `agent_optimization/`.
