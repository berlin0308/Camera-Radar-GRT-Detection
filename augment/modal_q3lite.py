"""Q3-lite on Modal: does a generated clip keep the geometry of its input clip?

Proxy for the trial's Q3 (which needs the LiDAR GT on the server): run Depth Pro on the same frames
of the input clip and of each generated clip, align scale by the median, and report the median
relative depth error; plus the overlap of Canny edges (dilated 3 px). A config that invents a new
scene (config A) should score far worse than one that keeps it (config B).
  modal run augment/modal_q3lite.py --clip church --names church_clean_B,church_night_B,church_clean_A
Reads the `capstone-cosmos-io` volume, writes /outputs/q3lite/<clip>.json.
"""
import json
import os

import modal

io_volume = modal.Volume.from_name("capstone-cosmos-io", create_if_missing=True)
hf_volume = modal.Volume.from_name("capstone-q3-hf", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
         .pip_install("torch==2.7.1", "torchvision==0.22.1", "transformers>=4.51", "opencv-python-headless",
                      "numpy<2.3", "pillow", "huggingface_hub[hf_transfer]")
         .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"}))
app = modal.App("capstone-q3lite", image=image)


def frames_of(path: str, idx: list[int]):
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None)
    return out


@app.function(gpu="L4", volumes={"/io": io_volume, "/hf": hf_volume}, timeout=3600, memory=32768)
def score(clip: str, names: list[str], every: int = 3) -> dict:
    import cv2
    import numpy as np
    import torch
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor
    io_volume.reload()
    proc = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
    model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", torch_dtype=torch.float16).cuda().eval()
    hf_volume.commit()

    @torch.inference_mode()
    def depth(img):
        x = proc(images=[img], return_tensors="pt")["pixel_values"].cuda().half()
        d = model(pixel_values=x).predicted_depth[:, None].float()
        d = torch.nn.functional.interpolate(d, size=(352, 640), mode="bilinear", align_corners=False)[0, 0]
        return d.clamp(min=1e-3).cpu().numpy()  # canonical inverse depth -> treated as depth-like after 1/x

    def edges(img):
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, (640, 352)), cv2.COLOR_RGB2GRAY), (0, 0), 1.2)
        e = cv2.Canny(g, 60, 140) > 0
        return e, cv2.dilate(e.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    inp = f"/io/inputs/trial/{clip}_rgb.mp4"
    n = int(cv2.VideoCapture(inp).get(cv2.CAP_PROP_FRAME_COUNT))
    idx = list(range(1, n, every))  # skip frame 0 (first-frame artefact)
    fin = frames_of(inp, idx)
    din = [1.0 / depth(f) for f in fin]
    ein = [edges(f) for f in fin]
    report = {"clip": clip, "frames": idx, "results": {}}
    for name in names:
        path = f"/io/outputs/trial/{name}/{name}.mp4"
        if not os.path.exists(path):
            report["results"][name] = "missing"
            continue
        fo = frames_of(path, idx)
        rel, iou_in, iou_out = [], [], []
        for a, b, ea in zip(din, fo, ein):
            if b is None:
                continue
            db = 1.0 / depth(b)
            s = np.median(a) / np.median(db)  # scale alignment (monocular scale is arbitrary)
            rel.append(np.median(np.abs(db * s - a) / a))
            eb, ebd = edges(b)
            iou_in.append((ea[0] & ebd).sum() / max(ea[0].sum(), 1))   # input edges found in the output
            iou_out.append((eb & ea[1]).sum() / max(eb.sum(), 1))      # output edges explained by the input
        report["results"][name] = {"median_rel_depth_err": float(np.median(rel)), "p90_rel_depth_err": float(np.percentile(rel, 90)),
                                   "input_edges_recalled": float(np.mean(iou_in)), "output_edges_precise": float(np.mean(iou_out)),
                                   "n": len(rel)}
        print(name, report["results"][name], flush=True)
    # self-consistency reference: input vs its own next frame (how much the walk changes the geometry)
    rel = [float(np.median(np.abs(din[k + 1] * (np.median(din[k]) / np.median(din[k + 1])) - din[k]) / din[k])) for k in range(len(din) - 1)]
    report["reference_input_vs_next_sampled_frame"] = {"median_rel_depth_err": float(np.median(rel))}
    os.makedirs("/io/outputs/q3lite", exist_ok=True)
    json.dump(report, open(f"/io/outputs/q3lite/{clip}.json", "w"), indent=2)
    io_volume.commit()
    return report


@app.local_entrypoint()
def main(clip: str = "church", names: str = "church_clean_B,church_night_B,church_rain_B,church_snow_B,church_clean_A,church_night_A,church_clean_C"):
    r = score.remote(clip, names.split(","))
    print(json.dumps(r["results"], indent=1))
    print("reference (input vs next sampled frame):", r["reference_input_vs_next_sampled_frame"])
