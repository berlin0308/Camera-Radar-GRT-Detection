# Memory bound for every v5r GPU process on shared GPUs (docs/designs/v5-robust-train.md section 7; never be the cause of another tenant's OOM).
# On PYTHONPATH only for scripts/run_v5r.sh's GPU stages; active only when V5R_MEM_GB is set. As the v5x chains' memcap (data_s4/scoreboard_v5/v5x/logs/memcap):
# the cap is queued with torch.cuda._lazy_call and applied when the process first uses CUDA. Forwards (sbev.forward_v5r) use V5R_FWD_MEM_GB (45) and start
# only if the card keeps >= 25 GB free beside the bound; training and the build use V5R_MEM_GB (35 training; the driver sets a smaller one for the build).
import os


def bound_gb(cmdline: list, env: dict) -> float | None:
    if not env.get("V5R_MEM_GB"):
        return None
    if env.get("V5R_FWD_MEM_GB") and "sbev.forward_v5r" in cmdline:
        return float(env["V5R_FWD_MEM_GB"])
    return float(env["V5R_MEM_GB"])


def _cmdline() -> list:
    try:
        with open("/proc/self/cmdline", "rb") as f:
            return f.read().decode(errors="replace").split("\0")
    except OSError:
        return []


_gb = bound_gb(_cmdline(), os.environ)
if _gb:
    import sys
    try:
        import torch

        def _cap():
            dev = torch.cuda.current_device()
            total = torch.cuda.get_device_properties(dev).total_memory
            if _gb > float(os.environ["V5R_MEM_GB"]):
                free = torch.cuda.mem_get_info(dev)[0]
                if free - _gb * 2**30 < 25 * 2**30:
                    raise SystemExit(f"v5r memcap: {_gb} GB would leave {(free - _gb * 2**30) / 2**30:.1f} GB free (< 25): not started")
            frac = min(1.0, _gb * 2**30 / total)
            torch.cuda.set_per_process_memory_fraction(frac, dev)
            print(f"v5r memcap: {_gb:g} GB of {total / 2**30:.1f} GB (fraction {frac:.3f})", file=sys.stderr, flush=True)

        torch.cuda._lazy_call(_cap)
    except Exception as e:  # never stop a helper process over this
        print(f"v5r memcap not set: {e!r}", file=sys.stderr, flush=True)
