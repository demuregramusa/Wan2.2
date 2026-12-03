"""Wan2.2-TI2V-5B GPU Inference Worker.

Runs on an NVIDIA GPU machine (>= 24 GB VRAM recommended, e.g. RTX 3090/4090,
L40S, or A100). Pulls T2V/I2V jobs from the cPanel control plane over HTTPS,
runs Wan2.2/generate.py locally on CUDA with memory-safe flags, and uploads the
completed .mp4 clip back to cloud.mysrver.top.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from sync_weights import sync_via_https

CONTROL_URL = os.environ.get("WAN_CONTROL_PLANE_URL", "https://platform.demuregram.org/api/wan").rstrip("/")
API_TOKEN = os.environ.get("WAN_API_TOKEN", "").strip()
WAN_DIR = Path(os.environ.get("WAN_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
CKPT_DIR = Path(os.environ.get("WAN_CKPT_DIR", str(WAN_DIR / "Wan2.2-TI2V-5B"))).resolve()
WORKER_ID = os.environ.get("WAN_WORKER_ID", f"gpu-{socket.gethostname()}").strip()
AUTO_SYNC = os.environ.get("WAN_AUTO_SYNC", "1").lower() in {"1", "true", "yes"}
JOB_TIMEOUT_SEC = int(os.environ.get("WAN_JOB_TIMEOUT_SEC", "1800"))


def _detect_gpu() -> tuple[bool, str, float]:
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return False, "cpu-only", 0.0
        name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        return True, name, vram_gb
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            name = parts[0]
            vram_gb = round(float(parts[1]) / 1024.0, 2) if len(parts) > 1 else 0.0
            return True, name, vram_gb
    except Exception:
        pass

    return False, "none", 0.0


def _http_json(method: str, path: str, body: dict | None = None, timeout: int = 35) -> dict:
    url = f"{CONTROL_URL}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Wan2.2-GPU-Worker/1.0",
    }
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_input_image(path: str, dest: Path) -> None:
    url = path if path.startswith("http") else f"{CONTROL_URL.removesuffix('/api/wan')}{path}"
    headers = {"User-Agent": "Wan2.2-GPU-Worker/1.0"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def _upload_mp4(job_id: str, mp4_path: Path) -> dict:
    url = f"{CONTROL_URL}/worker/jobs/{job_id}/complete"
    data = mp4_path.read_bytes()
    headers = {
        "Content-Type": "video/mp4",
        "Content-Length": str(len(data)),
        "User-Agent": "Wan2.2-GPU-Worker/1.0",
    }
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"

    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == 4:
                raise
            print(f"[worker] Upload retry {attempt}/4 for {job_id} ({exc})", flush=True)
            time.sleep(2 ** attempt)
    return {}


def _run_wan_job(job: dict, wan_args: dict, dry_run: bool = False) -> Path:
    job_id = job["id"]
    work_dir = Path(tempfile.mkdtemp(prefix=f"wan-job-{job_id[:8]}-"))
    out_file = work_dir / f"{job_id}.mp4"

    cmd = [
        sys.executable,
        str(WAN_DIR / "generate.py"),
        "--task",
        str(wan_args.get("task", "ti2v-5B")),
        "--size",
        str(wan_args.get("size", "1280*704")),
        "--ckpt_dir",
        str(CKPT_DIR),
        "--offload_model",
        "True",
        "--convert_model_dtype",
        "--t5_cpu",
        "--save_file",
        str(out_file),
        "--prompt",
        str(wan_args["prompt"]),
    ]
    if wan_args.get("frame_num") is not None:
        cmd += ["--frame_num", str(wan_args["frame_num"])]
    if wan_args.get("sample_steps") is not None:
        cmd += ["--sample_steps", str(wan_args["sample_steps"])]
    if wan_args.get("base_seed") is not None:
        cmd += ["--base_seed", str(wan_args["base_seed"])]

    if wan_args.get("input_image_path"):
        img_file = work_dir / "input.png"
        _download_input_image(str(wan_args["input_image_path"]), img_file)
        cmd += ["--image", str(img_file)]

    print(f"[worker] Starting job={job_id} mode={job.get('mode')} size={wan_args.get('size')}", flush=True)
    if dry_run:
        # Dry-run creates a tiny dummy MP4 header to validate control-plane roundtrip without GPU
        out_file.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
        return out_file

    proc = subprocess.run(
        cmd,
        cwd=str(WAN_DIR),
        capture_output=True,
        text=True,
        timeout=JOB_TIMEOUT_SEC,
    )
    if proc.returncode != 0 or not out_file.is_file():
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        shutil.rmtree(work_dir, ignore_errors=True)
        raise RuntimeError(f"generate.py exited with {proc.returncode}: {tail}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Wan2.2-TI2V-5B GPU Inference Worker")
    parser.add_argument("--dry-run", action="store_true", help="Validate control-plane polling & upload without CUDA")
    parser.add_argument("--allow-low-vram", action="store_true", help="Proceed even if detected VRAM < 22 GB")
    parser.add_argument("--skip-sync", action="store_true", help="Skip automatic weight check/sync on startup")
    args = parser.parse_args()

    has_gpu, gpu_name, vram_gb = _detect_gpu()
    print(f"[worker] id={WORKER_ID} gpu={gpu_name} vram={vram_gb}GB control_url={CONTROL_URL}", flush=True)

    if not has_gpu and not args.dry_run:
        print(
            "ERROR: No CUDA GPU detected. Never run Wan2.2 inference on CPU-only servers. "
            "Run on an NVIDIA GPU machine (>= 24 GB VRAM) or pass --dry-run only for pipeline testing.",
            file=sys.stderr,
        )
        sys.exit(1)

    if has_gpu and vram_gb > 0 and vram_gb < 22.0 and not args.allow_low_vram:
        print(
            f"ERROR: Detected {vram_gb} GB VRAM ({gpu_name}), below 24 GB recommended minimum for Wan2.2-TI2V-5B. "
            "Pass --allow-low-vram to override.",
            file=sys.stderr,
        )
        sys.exit(1)

    if AUTO_SYNC and not args.skip_sync and not args.dry_run:
        sync_via_https(CONTROL_URL, API_TOKEN, CKPT_DIR, verify_hash=False)

    stop_event = threading.Event()
    current_state = {"status": "idle"}

    def _heartbeat_loop() -> None:
        while not stop_event.is_set():
            try:
                _http_json(
                    "POST",
                    "/worker/heartbeat",
                    {
                        "worker_id": WORKER_ID,
                        "gpu_name": gpu_name,
                        "vram_gb": vram_gb,
                        "status": current_state["status"],
                    },
                    timeout=10,
                )
            except Exception as exc:
                print(f"[heartbeat] warn: {exc}", flush=True)
            stop_event.wait(25.0)

    hb = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb.start()

    try:
        while True:
            try:
                res = _http_json(
                    "POST",
                    "/worker/claim",
                    {
                        "worker_id": WORKER_ID,
                        "gpu_name": gpu_name,
                        "vram_gb": vram_gb,
                        "status": "idle",
                        "wait_sec": 20,
                    },
                    timeout=35,
                )
            except Exception as exc:
                print(f"[worker] claim error: {exc} (retrying in 5s)", flush=True)
                time.sleep(5)
                continue

            job = res.get("job")
            if not job:
                continue

            job_id = job["id"]
            wan_args = res.get("wan_args") or {}
            current_state["status"] = f"running:{job_id[:8]}"
            out_file: Path | None = None
            try:
                out_file = _run_wan_job(job, wan_args, dry_run=args.dry_run)
                size_mb = out_file.stat().st_size / (1024 * 1024)
                print(f"[worker] Rendered {job_id}.mp4 ({size_mb:.2f} MB), uploading...", flush=True)
                _upload_mp4(job_id, out_file)
                print(f"[worker] Job {job_id} completed and uploaded.", flush=True)
            except Exception as exc:
                err_msg = str(exc)
                print(f"[worker] Job {job_id} failed: {err_msg}", file=sys.stderr, flush=True)
                try:
                    _http_json("POST", f"/worker/jobs/{job_id}/fail", {"error": err_msg})
                except Exception as rep_exc:
                    print(f"[worker] Could not report failure for {job_id}: {rep_exc}", flush=True)
            finally:
                current_state["status"] = "idle"
                if out_file is not None:
                    shutil.rmtree(out_file.parent, ignore_errors=True)
    except KeyboardInterrupt:
        print("[worker] Shutting down...", flush=True)
        stop_event.set()


if __name__ == "__main__":
    main()
