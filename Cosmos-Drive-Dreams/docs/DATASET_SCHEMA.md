# Dataset Schema (Target Format for Prepared Data)

This document defines the **target layout and manifest format** for datasets used by Cosmos-Drive-Dreams env-inference and fire dataset generation. Another machine can prepare data to this schema; this repo consumes it via config paths and manifest files.

---

## 1. Env-Inference Input Dataset (Multi-Input for Fire / Any Scene)

Use this when you have **multiple input videos** (e.g. 20 synthetic RGB clips) and want to run env-inference (e.g. fire) on each with its own depth/edge.

### 1.1 Directory Layout

```
<dataset_root>/
├── manifest.json          # Required: list of samples (see 1.2)
├── videos/                # RGB input videos
│   ├── <sample_id>.mp4    # e.g. clip_001.mp4, or <clip_id>_0_sun.mp4
│   ├── ...
├── depth/                 # Precomputed depth (one per video, same basename)
│   ├── <sample_id>_depth.mp4
│   ├── ...
└── edge/                  # Precomputed edge (Canny, one per video)
    ├── <sample_id>_edge.mp4
    ├── ...
```

- **sample_id**: Unique per sample (e.g. `clip_001`, or RDS-HQ `clip_id`). Same ID is used in `videos/<id>.mp4`, `depth/<id>_depth.mp4`, `edge/<id>_edge.mp4` (or exactly as in manifest paths).
- Paths in `manifest.json` can be **relative to dataset_root** or **absolute**; consumers should resolve relative paths against the manifest's directory (or a configured `dataset_root`).

### 1.2 Manifest Format: `manifest.json`

Single JSON file at `<dataset_root>/manifest.json`. Root is an **array of objects**, one per sample.

Each object must include:

| Field          | Type   | Required | Description |
|----------------|--------|----------|-------------|
| `sample_id`    | string | Yes      | Unique ID (e.g. clip_id). Used for matching outputs. |
| `video_path`   | string | Yes      | Path to RGB video (relative to dataset_root or absolute). |
| `depth_path`   | string | Yes      | Path to depth video (same length/resolution as video). |
| `edge_path`    | string | Yes      | Path to edge (Canny) video. |
| `clip_id`      | string | No       | Original clip ID if from RDS-HQ / cosmos_synthetic. |
| `lidar_path`   | string | No       | Path to lidar data (e.g. .tar or folder) for eval. |
| `notes`        | string | No       | Free-form note. |

**Example `manifest.json`:**

```json
[
  {
    "sample_id": "clip_001",
    "clip_id": "0001_abc",
    "video_path": "videos/clip_001.mp4",
    "depth_path": "depth/clip_001_depth.mp4",
    "edge_path": "edge/clip_001_edge.mp4"
  },
  {
    "sample_id": "clip_002",
    "clip_id": "0002_def",
    "video_path": "videos/clip_002.mp4",
    "depth_path": "depth/clip_002_depth.mp4",
    "edge_path": "edge/clip_002_edge.mp4",
    "lidar_path": "lidar/0002_def.tar"
  }
]
```

### 1.3 Video Conventions

- **Resolution / FPS**: All three (RGB, depth, edge) for a sample should have the same frame count and resolution (e.g. 121 frames, same H×W). Cosmos env-inference expects this.
- **Depth**: Single-channel or 3-channel replicated; normalized to 0–255. Same as produced by Depth-Anything (e.g. `cosmos-transfer1` `DepthAnythingModel` output).
- **Edge**: Canny-style edge map (e.g. from `AddControlInputEdge` / `generate_control_input` with `control_input_edge`).

---

## 2. Synthetic RGB + Lidar Pairs (Raw Pairs for 20 Samples)

Use this when the **other computer** only prepares **synthetic RGB + lidar** (no depth/edge yet). Depth/edge can be generated later from RGB on this repo.

### 2.1 Directory Layout

```
<pair_dataset_root>/
├── pairs_manifest.json    # List of (clip_id, rgb_path, lidar_path)
├── rgb/
│   ├── <clip_id>_<chunk>_<weather>.mp4   # or <clip_id>.mp4
│   ├── ...
└── lidar/                 # Optional: if lidar is stored per clip
    ├── <clip_id>.tar      # RDS-HQ lidar_raw tar
    ├── ...
```

### 2.2 Pairs Manifest: `pairs_manifest.json`

Root is an **array of objects**:

| Field         | Type   | Required | Description |
|---------------|--------|----------|-------------|
| `clip_id`     | string | Yes      | Unique clip ID (matches RDS-HQ / cosmos_synthetic). |
| `rgb_path`    | string | Yes      | Path to synthetic RGB video (relative to root or absolute). |
| `lidar_path`  | string | No       | Path to **lidar .tar archive file** (not a directory). Read with `get_sample(tar_path)` or extract with `tar -xf`. Do not `cd` into it. |
| `sample_id`   | string | No       | Alias for downstream (default: clip_id). |

**Example:**

```json
[
  {
    "clip_id": "0001_abc",
    "rgb_path": "rgb/0001_abc_0_sun.mp4",
    "lidar_path": "lidar/0001_abc.tar"
  },
  {
    "clip_id": "0002_def",
    "rgb_path": "rgb/0002_def_0_rain.mp4",
    "lidar_path": "lidar/0002_def.tar"
  }
]
```

After depth/edge are generated (e.g. by this repo), the other computer (or this repo) can produce the **Env-Inference Input Dataset** (Section 1) from this by adding `depth_path` and `edge_path` to each row and writing `manifest.json`.

---

## 3. Generated Output Dataset (After Batch Env-Inference)

After running `--dataset-gen` (or single env-inference), outputs live under `batch_<id>/0/`, `batch_<id>/1/`, … with a **manifest per batch**.

### 3.1 Per-Batch Layout (Modal / Local)

```
<outputs_root>/
├── batch_0/
│   ├── manifest.json      # List of { index, scene, env, intensity, seed }
│   ├── 0/
│   │   └── *.mp4          # Generated video(s)
│   ├── 1/
│   │   └── *.mp4
│   └── ...
├── batch_1/
│   ├── manifest.json
│   ├── 0/
│   └── ...
```

### 3.2 Batch Manifest Entry (Current Repo Behavior)

Each `manifest.json` is an array of objects:

| Field       | Type   | Description |
|-------------|--------|-------------|
| `index`     | int    | Subfolder index (0, 1, …). |
| `scene`     | string | e.g. "fire", "default". |
| `env`       | string | e.g. "rain", "sun". |
| `intensity` | int    | 1–10. |
| `seed`      | int    | Random seed. |

The actual video file is the first `.mp4` found under `batch_<id>/<index>/` (see `scripts/organize_batch_outputs.py`).

### 3.3 Organized Output (After `organize_batch_outputs.py`)

After running:

```bash
python scripts/organize_batch_outputs.py --outputs <outputs_root> --out-dir <out_dir>
```

you get:

```
<out_dir>/
├── index.json             # List of { file, scene, env, intensity, seed }
├── fire_rain_5_12345.mp4
├── fire_sun_3_67890.mp4
└── ...
```

**index.json** format:

```json
[
  { "file": "fire_rain_5_12345.mp4", "scene": "fire", "env": "rain", "intensity": 5, "seed": 12345 },
  { "file": "fire_sun_3_67890.mp4",  "scene": "fire", "env": "sun",  "intensity": 3, "seed": 67890 }
]
```

Downstream (e.g. `scripts/filter_dataset_for_eval.py`) can use `--index <out_dir>/index.json` to build splits.

---

## 4. Summary: What the Other Computer Should Produce

| Goal                         | Deliverable |
|-----------------------------|-------------|
| **20 synthetic RGB + lidar pairs** | A folder with `pairs_manifest.json` + `rgb/*.mp4` (+ optional `lidar/*`). Section 2. |
| **Ready for multi-input fire run** | A folder with `manifest.json` + `videos/`, `depth/`, `edge/` per sample. Section 1. |

- From **Section 2** → **Section 1**: generate depth and edge from each `rgb_path`, then fill `video_path`, `depth_path`, `edge_path` and write Section 1's `manifest.json`.
- This repo's batch inference (once extended to read per-row paths) will consume **Section 1** `manifest.json` and dataset_root.

---

## 5. File Naming Conventions (Recommended)

- **Sample ID**: `[a-zA-Z0-9_-]+` (no spaces). Prefer one-to-one with `clip_id` when from RDS-HQ/synthetic.
- **Depth**: `<sample_id>_depth.mp4` or `depth/<sample_id>.mp4`.
- **Edge**: `<sample_id>_edge.mp4` or `edge/<sample_id>.mp4`.
- **Generated output**: `{scene}_{env}_{intensity}_{seed}.mp4` (handled by `organize_batch_outputs.py`).

All paths in manifests may be relative to the manifest's directory; the consuming script will take a `dataset_root` and resolve them.
