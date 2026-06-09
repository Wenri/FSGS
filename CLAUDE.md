# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

FSGS (Few-Shot View Synthesis using Gaussian Splatting) — a research codebase forked from Inria's 3D Gaussian Splatting. It adds three things on top of vanilla 3DGS to make sparse-view (e.g. 3-view) reconstruction work: **pseudo-views** (rendering unseen viewpoints), **monocular-depth regularization** (MiDaS), and a **confidence-weighted rasterizer** with proximity-based densification. There is no test suite or linter — this is academic code.

## Environment & build

```bash
conda env create --file environment.yml   # python 3.8, pytorch 1.12.1, cudatoolkit 11.6
conda activate FSGS                        # CUDA 11.7 recommended for the toolchain
```

`environment.yml` pip-installs the two CUDA extensions from local paths:
- `submodules/diff-gaussian-rasterization-confidence` — **the confidence variant is the one used**, not the plain `diff-gaussian-rasterization` git submodule (that submodule is present via `.gitmodules` but unused).
- `submodules/simple-knn` — KNN used by densification/pruning.

To rebuild the rasterizer after touching its C++/CUDA:
```bash
pip install submodules/diff-gaussian-rasterization-confidence
```
Its `setup.py` passes `-I .../third_party/glm/` to nvcc — that GLM include path is required to compile. If a build fails with missing `glm/...`, that flag (or the `third_party/glm` checkout) is the cause.

## Data prep

**This fork ships the curated COLMAP outputs for all 8 LLFF scenes via Git LFS** (`dataset/nerf_llff_data/<scene>/3_views/`: `dense/fused.ply` + cameras, triangulated sparse model, SIFT `database.db`). Clone with `git lfs` installed. To train, you only need to re-download the raw LLFF images into `dataset/` (see README); the expensive MVS step is already done. An archived trained model lives at `output/horns/` (with trimmed training logs in `output/horns/logs/`).

```bash
# only needed to REGENERATE the artifacts; run from repo root (raw dataset/ is git-ignored)
python tools/colmap_llff.py     # SfM + dense MVS on LLFF, writes {n}_views/dense/fused.ply per scene
python tools/colmap_360.py      # same for MipNeRF-360 (edit its hardcoded base_path first)
```
`tools/colmap_llff.py` was locally modified to process scenes in parallel (`multiprocessing.Pool`) and use a **relative** `dataset/` path; run it from the repo root. Training consumes the **dense** fused point cloud by default. Note the MVS intermediates (depth/normal maps, ~0.5 GB/scene) are deliberately not kept — only the final products.

## Train / render / evaluate

```bash
# LLFF, 3 input views
python train.py --source_path dataset/nerf_llff_data/horns --model_path output/horns \
    --eval --n_views 3 --sample_pseudo_interval 1

# MipNeRF-360, 24 input views
python train.py --source_path dataset/mipnerf360/garden --model_path output/garden \
    --eval --n_views 24 --depth_pseudo_weight 0.03

# Render a trained model (add --video --fps 30 for a fly-through; --render_depth to dump depth)
python render.py --source_path dataset/nerf_llff_data/horns/ --model_path output/horns --iteration 10000

# Metrics (PSNR/SSIM/LPIPS) over rendered test views
python metrics.py --source_path dataset/nerf_llff_data/horns/ --model_path output/horns --iteration 10000
```

- `full_eval.py` is the **inherited vanilla-3DGS** benchmark driver (Tanks&Temples / Deep Blending / 360 at 7k & 30k iters). It does *not* use FSGS few-shot settings — the per-scene `train.py` commands above are the canonical FSGS path.
- There is no single test you can run; to sanity-check a change, train a short run on one LLFF scene and check the periodic `[ITER n] Evaluating test:` lines.

## Architecture (the parts that span files)

**Config flows through `arguments/__init__.py`** (`ModelParams` / `PipelineParams` / `OptimizationParams`). At train time the full arg set is serialized to `<model_path>/cfg_args`; `render.py` and `metrics.py` reload it via `get_combined_args`, so `--model_path` must point at a trained output and **CLI flags override the saved config**. FSGS-specific knobs live in `OptimizationParams`: `start/end_sample_pseudo`, `sample_pseudo_interval`, `depth_weight`, `depth_pseudo_weight`, `dist_thres`.

**Training loop — `train.py::training`.** Each iteration:
1. Render a random *train* camera → RGB loss = `(1-λ)·L1 + λ·(1-SSIM)`.
2. Depth loss on that view: Pearson correlation between rendered depth and the camera's **precomputed** MiDaS depth (two forms — negative and inverse — `min` of the two), weighted by `depth_weight`.
3. Between `start_sample_pseudo` and `end_sample_pseudo`, additionally render a **pseudo-camera**, estimate its depth with MiDaS *on the fly*, and apply a ramped Pearson depth loss (`depth_pseudo_weight`).
4. Standard 3DGS densify/prune + opacity reset. Note default `iterations = 10_000` (not 30k), saves/checkpoints at 5k & 10k.

**Depth — `utils/depth_utils.py`.** Loads **MiDaS `DPT_Hybrid` via `torch.hub` at import time** (module-level side effect). Any script that imports it (e.g. `train.py`) will download the model on first run and needs a GPU. Real-camera depth is computed once at scene load (`utils/camera_utils.py::loadCam` → stored on `Camera.depth_image`); pseudo-view depth is computed per-iteration during training.

**Pseudo-views — `scene/__init__.py` + `utils/pose_utils.py`.** `Scene` generates a large pool of unseen poses (`generate_random_poses_llff` / `generate_random_poses_360`) wrapped as `PseudoCamera` objects, served via `scene.getPseudoCameras()`. `pose_utils.py` also holds the spiral/ellipse path generators used by `render.py --video` (it picks spiral vs ellipse by substring-matching `'llff'`/`'360'` in `source_path`).

**Gaussians — `scene/gaussian_model.py`.** Adds a per-Gaussian **confidence** field (passed into the rasterizer to scale gradients), **proximity densification** that clones outlier points toward neighbors in early iterations to fill sparse regions, and **distance-based pruning** that removes points drifting too far from the initial cloud.

**Rendering — `gaussian_renderer/__init__.py`.** Wraps the confidence rasterizer; its output dict includes a `"depth"` map (used by both the depth losses and `render.py --render_depth`), unlike vanilla 3DGS which returns RGB only.

## Conventions / gotchas

- `ModelParams._images` defaults to `images_8` (8× downsampled LLFF images). Override with `-i images_4`, etc.
- COLMAP scripts and some paths assume execution from the repo root.
- `git add` specific files when committing — never `git add -A`. `dataset/` is ignored: raw downloads stay local, and adding new curated artifacts there requires `git add -f` (they're LFS-tracked via `.gitattributes`).
