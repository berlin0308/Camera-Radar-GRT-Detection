"""Cosmos-Transfer2.5-2B on Modal for the I/Q-1M camera trial (decision page, Notion 2026-09-30).

Image recipe = Spring's Cosmos-Drive-Dreams/modal_app.py (cosmos-transfer2.5 + `uv sync --extra=cu128`).
Needs a Modal secret `huggingface-secret` with HF_TOKEN of an account that accepted the
nvidia/Cosmos-Transfer2.5-2B licence (gated):  modal secret create huggingface-secret HF_TOKEN=hf_...
(Set COSMOS_WITH_HF_SECRET=0 to build the image in a workspace without the secret.) Guardrails stay on (NVIDIA Open Model Licence).

  modal deploy augment/modal_cosmos.py                      # build the image (CPU only, once)
  modal volume put capstone-cosmos-io <local trial dir> /inputs/trial
  modal run augment/modal_cosmos.py::download_checkpoints   # once, into the cache volume
  modal run augment/modal_cosmos.py::run_trial --clips church --configs A,B,C --prompts clean,night,rain
  modal volume get capstone-cosmos-io /outputs ./data/cosmos/out
Every (clip, prompt, config) is one output folder; existing outputs are skipped (resumable).
"""
import json
import os

import modal

# Spring's workspace already holds nvidia/Cosmos-Transfer2.5-2B in `cosmos-hf-cache`; mounted read-only
# (HF_HOME=/cache/huggingface). Our own inputs / outputs live in a new volume, `capstone-cosmos-io`.
cache_volume = modal.Volume.from_name("cosmos-hf-cache", create_if_missing=True).read_only()
io_volume = modal.Volume.from_name("capstone-cosmos-io", create_if_missing=True)
WORK_DIR = "/opt/cosmos-transfer2.5"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ffmpeg", "git", "git-lfs", "wget", "libx11-dev", "libegl1-mesa-dev",
                 "libgl1-mesa-dri", "unzip")
    .run_commands("git lfs install")
    .run_commands("curl -LsSf https://astral.sh/uv/install.sh | sh",
                  "ln -sf /root/.local/bin/uv /usr/local/bin/uv")
    .run_commands("cd /opt && git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git",
                  "cd /opt/cosmos-transfer2.5 && git lfs pull || true")
    # cosmos-dependencies ship flash-attn wheels for cp310 only: pin the venv to Python 3.10
    .run_commands("cd /opt/cosmos-transfer2.5 && uv python install 3.10 && uv sync --extra=cu128 --python 3.10")
    .env({"PATH": f"{WORK_DIR}/.venv/bin:/usr/local/bin:/usr/bin:/bin",
          "VIRTUAL_ENV": f"{WORK_DIR}/.venv", "HF_HOME": "/cache/huggingface"})
)
app = modal.App("capstone-cosmos-transfer25", image=image)
# The HF secret is attached only when it exists (Po-Lin creates it: see the docstring); without it the
# image can still be built.  COSMOS_WITH_HF_SECRET=1 modal run ...
SECRETS = [modal.Secret.from_name("huggingface-secret")] if os.environ.get("COSMOS_WITH_HF_SECRET", "1") != "0" else []

PROMPTS = {
    "clean": ("Daytime video of a city sidewalk and street in overcast light. Buildings, parked cars, "
              "trees and pedestrians stay exactly where they are. Photorealistic, natural colours."),
    "night": ("The same city sidewalk and street at night. Dark sky, street lamps and lit shop windows, "
              "car headlights and tail lights, deep shadows, camera noise in dark areas. Every building, "
              "car, tree and pedestrian stays exactly in place."),
    "rain": ("The same city street in steady heavy rain. Overcast grey sky, wet reflective road and "
             "pavement, rain streaks, water drops on the lens, reduced visibility in the distance. Every "
             "building, car, tree and pedestrian stays exactly in place."),
    "snow": ("The same city street in heavy falling snow. Dense snowflakes fill the air and reduce "
             "visibility, snow on the ground and on parked cars, white haze in the distance. Every "
             "building, car, tree and pedestrian stays exactly in place."),
}
# control configs (weights ASSUMED from Spring's smoke/snow specs and the Cosmos cookbook)
CONFIGS = {
    "A": {"guidance": 5, "depth": {"control_weight": 1.0,
                                   "mask_prompt": "road . sidewalk . cars . buildings . pedestrians . trees"},
          "edge": {"control_weight": 0.3}},
    "B": {"guidance": 7, "edge": {"control_weight": 1.0}, "depth": {"control_weight": 0.9},
          "seg": {"control_weight": 0.9}},
    "C": {"guidance": 3, "edge": {"control_weight": 1.0}, "depth": {"control_weight": 0.9},
          "vis": {"control_weight": 0.3}},
}


@app.function(volumes={"/cache": modal.Volume.from_name("cosmos-hf-cache", create_if_missing=True)},
              secrets=SECRETS, timeout=7200, memory=32768)
def download_checkpoints():
    """Only needed in a workspace whose cache lacks the checkpoints (Spring's already has them)."""
    import subprocess
    env = {**os.environ, "HF_TOKEN": os.environ.get("HF_TOKEN", os.environ.get("HUGGING_FACE_HUB_TOKEN", ""))}
    for repo in ["nvidia/Cosmos-Transfer2.5-2B", "nvidia/Cosmos-Predict2-2B"]:
        print("downloading", repo, flush=True)
        r = subprocess.run(["hf", "download", repo], env=env)
        if r.returncode != 0:
            print("WARNING: failed", repo, "(licence accepted? token?)", flush=True)
    return "done"


@app.function(gpu="A100-80GB", volumes={"/cache": cache_volume, "/outputs": io_volume},
              secrets=SECRETS, timeout=3600 * 3, memory=65536)
def run_job(clip: str, prompt_key: str, config_key: str, use_distilled: bool = False,
            inputs_dir: str = "/outputs/inputs/trial") -> str:
    import subprocess
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", os.environ.get("HUGGING_FACE_HUB_TOKEN", ""))
    io_volume.reload()
    # Writable HF cache: Spring's cache is read-only, but the pipeline downloads Cosmos-Guardrail1 at
    # start (Spring ran without guardrails). Existing models are symlinked from the read-only cache;
    # anything new lands in our own volume (/outputs/hfcache) and is reused by later runs.
    hub, ro_hub, rw_hub = "/root/hfcache/hub", "/cache/huggingface/hub", "/outputs/hfcache/hub"
    os.makedirs(hub, exist_ok=True)
    os.makedirs(rw_hub, exist_ok=True)
    # `cp -rs`: real directories, per-file symlinks -> hf can add files / revisions next to the cached ones
    for d in os.listdir(ro_hub):
        if d.startswith("models--") and d != "models--nvidia--Cosmos-Guardrail1" and not os.path.exists(f"{hub}/{d}"):
            subprocess.run(["cp", "-rs", f"{ro_hub}/{d}", f"{hub}/{d}"], check=True)
    for d in ["models--nvidia--Cosmos-Guardrail1"]:
        os.makedirs(f"{rw_hub}/{d}", exist_ok=True)
        if not os.path.exists(f"{hub}/{d}"):
            os.symlink(f"{rw_hub}/{d}", f"{hub}/{d}")
    os.environ["HF_HOME"] = "/root/hfcache"
    os.environ["HF_HUB_CACHE"] = hub
    name = f"{clip}_{prompt_key}_{config_key}" + ("_distilled" if use_distilled else "")
    out_dir = f"/outputs/outputs/trial/{name}"
    if os.path.isdir(out_dir) and any(f.endswith(".mp4") for f in os.listdir(out_dir)):
        return f"{name}: exists, skipped"
    spec = {"name": name, "prompt": PROMPTS[prompt_key], "video_path": f"{inputs_dir}/{clip}_rgb.mp4",
            **CONFIGS[config_key]}
    if use_distilled:  # distilled model = edge control only, 4 steps (docs/inference.md)
        spec = {k: v for k, v in spec.items() if k not in ("depth", "seg", "vis")}
        spec.update({"num_steps": 4, "guidance": 3, "edge": {"control_weight": 1.0}})
    spec_path = f"/tmp/{name}.json"
    json.dump(spec, open(spec_path, "w"), indent=2)
    cmd = ["python", "examples/inference.py", "-i", spec_path, "-o", out_dir]
    if use_distilled:
        cmd.append("--model=edge/distilled")
    print("running:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=WORK_DIR)
    io_volume.commit()
    if r.returncode != 0:
        raise RuntimeError(f"{name}: inference failed ({r.returncode})")
    return f"{name}: ok"


@app.local_entrypoint()
def run_trial(clips: str = "church", prompts: str = "clean,night,rain", configs: str = "A",
              distilled: bool = False):
    jobs = [(c, p, k, distilled) for c in clips.split(",") for p in prompts.split(",") for k in configs.split(",")]
    for res in run_job.starmap(jobs):
        print(res, flush=True)
