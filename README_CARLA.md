# CARLA 0.9.16 Remote Server Quick Guide

## Environment Info

| Item | Detail |
|------|--------|
| Server | `b09611007_berlin6@140.112.183.104` (SSH port 9898) |
| CARLA Path | `/home/nas/polin/cmu-berlin/MSCV-Capstone/carla_packed_linux/` |
| CARLA Version | 0.9.16 (UE4 4.26) |
| Python Virtualenv | `carla_packed_linux/carla/bin/activate` |
| GPU | 3x NVIDIA TITAN RTX |
| CARLA RPC Port | 2000 |

---

## Quick Start (3 Steps)

### Step 1: SSH into the remote server

```bash
ssh -p 9898 b09611007_berlin6@140.112.183.104
```

### Step 2: Start CARLA server (inside tmux)

```bash
cd /home/nas/polin/cmu-berlin/MSCV-Capstone

# Option A: Use the script with auto tmux
./start_server.sh tmux

# Option B: Manual tmux + foreground
tmux new -s carla
./start_server.sh
# Detach: Ctrl+B, then D
```

Wait ~15 seconds for the server to fully start.

### Step 3: Run the client

Open a new terminal / tmux window, then:

```bash
cd /home/nas/polin/cmu-berlin/MSCV-Capstone

# Option A: Use the script
./start_client.sh

# Option B: Run a custom script
./start_client.sh my_custom_script.py

# Option C: Manual
source carla_packed_linux/carla/bin/activate
python3 test.py
```

---

## Verification Commands

```bash
# Check if CARLA server is listening on port 2000
lsof -i :2000

# Check GPU usage
nvidia-smi

# Check CARLA processes
ps aux | grep CarlaUE4
```

---

## Shutdown

```bash
# If running in tmux, attach and press Ctrl+C
tmux attach -t carla
# Then Ctrl+C

# Or kill directly
pkill -f CarlaUE4

# Verify it's stopped
lsof -i :2000
```

---

## Important Notes

- **Always use `-RenderOffScreen`**: This server has no display. Using `xvfb-run` with `-opengl` will hang because the NVIDIA Vulkan ICD is not configured. `-RenderOffScreen` uses NVIDIA EGL directly and works correctly.
- **Always use tmux/screen**: If your SSH session drops, CARLA will be killed unless it's inside tmux or screen.
- **ALSA errors are normal**: Audio errors like `ALSA lib conf.c:... cannot find card '0'` are harmless on a headless server.
- **Port conflict**: If port 2000 is occupied, either kill the existing process or use a different port: `./CarlaUE4.sh -RenderOffScreen -carla-server -carla-rpc-port=3000`

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Port 2000 already in use | `pkill -f CarlaUE4` or use `-carla-rpc-port=3000` |
| Server starts but port not listening | Make sure you're using `-RenderOffScreen`, NOT `xvfb-run -opengl` |
| `import carla` fails | Activate venv first: `source carla_packed_linux/carla/bin/activate` |
| SSH disconnected, server died | Use `tmux` or `./start_server.sh tmux` |
| GPU not being used | Check `nvidia-smi`; `-RenderOffScreen` should use GPU automatically |
