"""Wan2.2-VACE-Fun-A14B (Apache-2.0, ungated) on Modal: the no-token fallback for the camera trial.

Same inputs as augment/modal_cosmos.py (clips on the `capstone-cosmos-io` volume). Control = the
canny video of the clip (structure); the first RGB frame is the VACE reference image (appearance).
  modal run augment/modal_wan_vace.py --clips church --prompts night,rain
Weights (81 GB) are fetched once from Hugging Face into `capstone-wan-cache`.
"""
import os

import modal

cache_volume = modal.Volume.from_name("capstone-wan-cache", create_if_missing=True)
io_volume = modal.Volume.from_name("capstone-cosmos-io", create_if_missing=True)
REPO_ID = "alibaba-pai/Wan2.2-VACE-Fun-A14B"
ROOT = "/cache/wan/Wan2.2-VACE-Fun-A14B"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "huggingface_hub[hf_transfer]", "imageio[ffmpeg]",
                 "opencv-python-headless", "pillow", "numpy<2.3")
    .pip_install("git+https://github.com/modelscope/DiffSynth-Studio.git@d393669")
    .env({"HF_HOME": "/cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1",
          "DIFFSYNTH_SKIP_DOWNLOAD": "true"})
)
app = modal.App("capstone-wan-vace", image=image)

PROMPTS = {
    "clean": "Daytime video of a city sidewalk and street in overcast light. Buildings, parked cars, trees and pedestrians stay exactly where they are. Photorealistic, natural colours.",
    "night": "The same city sidewalk and street at night. Dark sky, street lamps and lit shop windows, car headlights and tail lights, deep shadows, camera noise in dark areas. Every building, car, tree and pedestrian stays exactly in place.",
    "rain": "The same city street in steady heavy rain. Overcast grey sky, wet reflective road and pavement, rain streaks, water drops on the lens, reduced visibility in the distance. Every building, car, tree and pedestrian stays exactly in place.",
    "snow": "The same city street in heavy falling snow. Dense snowflakes fill the air and reduce visibility, snow on the ground and on parked cars, white haze in the distance. Every building, car, tree and pedestrian stays exactly in place.",
}
NEG = ("bright colours, overexposed, static, blurry details, subtitles, style, artwork, painting, still image, "
       "overall grey, worst quality, low quality, JPEG artefacts, ugly, incomplete, deformed, extra limbs, "
       "cluttered background, walking backwards")


@app.function(volumes={"/cache": cache_volume}, timeout=7200, memory=16384, cpu=8)
def download_weights() -> str:
    from huggingface_hub import snapshot_download
    snapshot_download(REPO_ID, local_dir=ROOT)
    cache_volume.commit()
    return "weights ready"


@app.function(gpu="A100-80GB", volumes={"/cache": cache_volume, "/io": io_volume}, timeout=3600 * 2,
              memory=160 * 1024, cpu=8)
def run_jobs(jobs: list, num_frames: int = 81, height: int = 480, width: int = 832, steps: int = 40,
             cfg: float = 5.0, control: str = "canny") -> list:
    import time
    import torch
    from PIL import Image
    from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
    from diffsynth.utils.data import save_video, VideoData
    io_volume.reload()
    vram = {"offload_dtype": torch.bfloat16, "offload_device": "cpu", "onload_dtype": torch.bfloat16,
            "onload_device": "cpu", "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
            "computation_dtype": torch.bfloat16, "computation_device": "cuda"}
    t0 = time.time()
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[
            ModelConfig(path=f"{ROOT}/high_noise_model/diffusion_pytorch_model.safetensors", **vram),
            ModelConfig(path=f"{ROOT}/low_noise_model/diffusion_pytorch_model.safetensors", **vram),
            ModelConfig(path=f"{ROOT}/models_t5_umt5-xxl-enc-bf16.pth", **vram),
            ModelConfig(path=f"{ROOT}/Wan2.1_VAE.pth", **vram)],
        tokenizer_config=ModelConfig(path=f"{ROOT}/google/umt5-xxl/"),
        vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 2)
    print(f"pipeline loaded in {time.time() - t0:.0f}s", flush=True)
    results = []
    for clip, prompt_key in jobs:
        name = f"{clip}_{prompt_key}_wan_{control}"
        out = f"/io/outputs/wan/{name}.mp4"
        if os.path.exists(out):
            results.append(f"{name}: exists")
            continue
        ctrl = VideoData(f"/io/inputs/trial/{clip}_{control}.mp4", height=height, width=width)
        ctrl.set_length(num_frames)
        ref = Image.open(f"/io/inputs/trial/{clip}_frame0.png").convert("RGB").resize((width, height))
        t1 = time.time()
        video = pipe(prompt=PROMPTS[prompt_key], negative_prompt=NEG, vace_video=ctrl, vace_reference_image=ref,
                     seed=1, tiled=True, height=height, width=width, num_frames=num_frames,
                     cfg_scale=cfg, num_inference_steps=steps)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save_video(video, out, fps=16, quality=6)
        io_volume.commit()
        msg = f"{name}: {len(video)} frames in {time.time() - t1:.0f}s"
        print(msg, flush=True)
        results.append(msg)
    return results


@app.local_entrypoint()
def main(clips: str = "church", prompts: str = "night,rain", steps: int = 40):
    print(download_weights.remote(), flush=True)
    jobs = [[c, p] for c in clips.split(",") for p in prompts.split(",")]
    for r in run_jobs.remote(jobs, steps=steps):
        print(r, flush=True)
