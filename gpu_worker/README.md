# Wan2.2-TI2V-5B Split Inference Architecture

This repository splits **Wan2.2-TI2V-5B** across two tiers so `cloud.mysrver.top` (CPU-only cPanel) stays well under 100 MB RAM while actual diffusion inference runs on a 24 GB+ VRAM NVIDIA GPU (`RTX 3090/4090`, `L40S`, or `A100`).

## Architecture Overview

1. **Control Plane & Weight Mirror (`cloud.mysrver.top`, `~/Wan2.2/control_plane/`)**
   - Uses existing `~/Wan2.2/venv` (Python 3.11 + `aiohttp`), zero `torch` imports, `< 100 MB` RAM.
   - Exposes `/home/dgopvzhj/Wan2.2/Wan2.2-TI2V-5B` over authenticated resumable HTTP Range requests (`/api/wan/weights/manifest` and `/api/wan/weights/files/...`) as well as standard SSH/`rsync`.
   - Manages a persistent SQLite job queue (`POST /api/wan/jobs`, `POST /api/wan/generate`), stores completed `.mp4` clips (`GET /api/wan/outputs/<job_id>.mp4`), and dispatches jobs to live GPU workers (`POST /api/wan/worker/claim`).

2. **GPU Worker (`gpu_worker/`)**
   - Connects outbound over HTTPS to `https://platform.demuregram.org/api/wan` (no inbound firewall ports required on the GPU box).
   - Syncs `Wan2.2-TI2V-5B` directly from `cloud.mysrver.top` (via chunked HTTPS or `rsync`) without re-downloading from Hugging Face.
   - Runs inference via:
     ```bash
     python generate.py --task ti2v-5B --size 1280*704 --ckpt_dir ./Wan2.2-TI2V-5B --offload_model True --convert_model_dtype --t5_cpu --prompt "..."
     ```
   - Uploads the resulting `.mp4` back to `cloud.mysrver.top`.

## Quick Start on Any NVIDIA GPU Machine (>= 24 GB VRAM)

### Option 1: Docker Compose (Recommended)
```bash
git clone -b feat/wan22-gpu-worker https://github.com/demuregramusa/Wan2.2.git
cd Wan2.2/gpu_worker
cp .env.example .env
# Edit .env with WAN_API_TOKEN from cloud.mysrver.top ~/Wan2.2/control_plane/.env
docker compose up -d --build
docker compose logs -f wan-gpu-worker
```

### Option 2: Direct Python Environment + `rsync` Weight Sync
```bash
# 1. Fast weight sync over SSH/rsync from cPanel mirror (no Hugging Face):
python gpu_worker/sync_weights.py --rsync-from dgopvzhj@cloud.mysrver.top:/home/dgopvzhj/Wan2.2/Wan2.2-TI2V-5B/

# Or over authenticated chunked HTTPS (no SSH key required):
WAN_API_TOKEN="<token>" python gpu_worker/sync_weights.py

# 2. Start GPU worker loop:
WAN_API_TOKEN="<token>" python gpu_worker/worker.py
```

### Option 3: Remote Wan2GP MCP or Serverless API Routing (Zero Idle GPU Cost)
If you do not want a dedicated worker polling `cloud.mysrver.top`, configure **any** of the following in `cloud.mysrver.top:~/apps/platform/.env` (or `~/Wan2.2/control_plane/.env`) and restart the control plane via `~/Wan2.2/control_plane/start_control_plane.sh`:

- **Wan2GP Streamable-HTTP MCP (`WAN2GP_MCP_URL`)** *(from `Open-Generative-AI`)*:
  Run `python wgp.py --mcp --mcp-api-version 1 --mcp-transport streamable-http --mcp-host 0.0.0.0 --mcp-port 7866` on any GPU host and set `WAN2GP_MCP_URL=http://<gpu-host>:7866/mcp`.
- **Muapi.ai (`MUAPI_API_KEY`)** *(from `Open-Generative-AI`)*:
  Routes `wan2.2-text-to-video` / `wan2.2-image-to-video` via `api.muapi.ai` and downloads `.mp4` outputs locally onto `cloud.mysrver.top`.
- **Fal.ai (`FAL_KEY`)** or **RunPod Serverless (`RUNPOD_API_KEY` + `RUNPOD_ENDPOINT_ID`)**:
  Spins up serverless H100/A100 GPUs per clip and streams `.mp4` outputs directly to `cloud.mysrver.top` for white-labeled `.org` delivery.

