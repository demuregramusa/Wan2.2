"""Lightweight Wan2.2-TI2V-5B Control Plane, Job Queue, Output Store, and Weight Mirror.

Runs on cloud.mysrver.top using the existing ~/Wan2.2/venv (Python 3.11 + aiohttp)
with < 100 MB RAM. NEVER imports torch or wan and NEVER runs generate.py locally.
All inference is delegated to remote GPU workers (>= 24 GB VRAM) that sync
Wan2.2-TI2V-5B weights, claim T2V/I2V jobs, run generate.py --task ti2v-5B, and
upload finished .mp4 clips back to this server.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import resource
import signal
import sqlite3
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from serverless_router import (
    configured_provider,
    execute_serverless_job,
    probe_serverless_health,
)

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent

HOST = os.environ.get("WAN_CONTROL_HOST", "127.0.0.1")
PORT = int(os.environ.get("WAN_CONTROL_PORT", "8790"))
API_TOKEN = os.environ.get("WAN_API_TOKEN", "").strip()
CKPT_DIR = Path(
    os.environ.get("WAN_CKPT_DIR", str(REPO_ROOT / "Wan2.2-TI2V-5B"))
).resolve()
DATA_DIR = Path(os.environ.get("WAN_DATA_DIR", str(BASE_DIR))).resolve()
INPUTS_DIR = DATA_DIR / "inputs"
OUTPUTS_DIR = DATA_DIR / "outputs"
DB_PATH = DATA_DIR / "jobs.db"
WORKER_TTL_SEC = int(os.environ.get("WAN_WORKER_TTL_SEC", "90"))
STALE_JOB_SEC = int(os.environ.get("WAN_STALE_JOB_SEC", "1800"))
MAX_UPLOAD_BYTES = int(os.environ.get("WAN_MAX_UPLOAD_MB", "256")) * 1024 * 1024

SUPPORTED_TI2V_SIZES = {"1280*704", "704*1280"}

_manifest_cache: dict[str, Any] = {"ts": 0.0, "data": None}
_job_available_event = asyncio.Event()
_job_waiters: dict[str, asyncio.Event] = {}


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KB
    return round(usage / 1024.0, 2)


def _normalize_size(raw: str | None) -> str:
    if not raw:
        return "1280*704"
    val = raw.strip().lower().replace("x", "*")
    if val in SUPPORTED_TI2V_SIZES:
        return val
    if val in {"720*1280", "480*832", "704*1024", "832*1040", "9:16", "4:5"}:
        return "704*1280"
    return "1280*704"


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=15000;")
    return conn


def _init_db() -> None:
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with _db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                mode TEXT NOT NULL,
                prompt TEXT NOT NULL,
                size TEXT NOT NULL,
                frame_num INTEGER,
                sample_steps INTEGER,
                seed INTEGER,
                has_image INTEGER NOT NULL DEFAULT 0,
                image_path TEXT,
                output_path TEXT,
                output_bytes INTEGER,
                webhook_url TEXT,
                worker_id TEXT,
                error TEXT,
                created_at REAL NOT NULL,
                started_at REAL,
                completed_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_status_created
                ON jobs(status, created_at);

            CREATE TABLE IF NOT EXISTS workers (
                worker_id TEXT PRIMARY KEY,
                gpu_name TEXT,
                vram_gb REAL,
                status TEXT,
                last_seen REAL NOT NULL,
                jobs_completed INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS weight_hashes (
                relpath TEXT PRIMARY KEY,
                size INTEGER NOT NULL,
                mtime REAL NOT NULL,
                sha256 TEXT NOT NULL
            );
            """
        )
        existing_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        for col, col_type in (
            ("requested_model", "TEXT"),
            ("audio_url", "TEXT"),
            ("source_video_url", "TEXT"),
            ("duration_sec", "INTEGER"),
        ):
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {col_type}")


def _extract_token(req: web.Request) -> str:
    auth = req.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    hdr = req.headers.get("X-Wan-Token", "").strip()
    if hdr:
        return hdr
    return req.query.get("token", "").strip()


def _require_auth(req: web.Request) -> None:
    if not API_TOKEN:
        return
    token = _extract_token(req)
    if not token or not hmac.compare_digest(token, API_TOKEN):
        raise web.HTTPUnauthorized(
            text=json.dumps({"error": "Invalid or missing WAN API token."}),
            content_type="application/json",
        )


def _active_workers(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    cutoff = time.time() - WORKER_TTL_SEC
    rows = conn.execute(
        "SELECT worker_id, gpu_name, vram_gb, status, last_seen, jobs_completed "
        "FROM workers WHERE last_seen >= ? ORDER BY last_seen DESC",
        (cutoff,),
    ).fetchall()
    return [dict(r) for r in rows]


def _scan_weights_manifest() -> dict[str, Any]:
    now = time.time()
    cached = _manifest_cache["data"]
    if cached is not None and (now - _manifest_cache["ts"]) < 60.0:
        return cached

    if not CKPT_DIR.is_dir():
        data = {"ckpt_dir": str(CKPT_DIR), "ready": False, "file_count": 0, "total_bytes": 0, "files": []}
        _manifest_cache["ts"] = now
        _manifest_cache["data"] = data
        return data

    files: list[dict[str, Any]] = []
    total_bytes = 0
    for root, _, names in os.walk(CKPT_DIR):
        root_path = Path(root)
        for name in sorted(names):
            fpath = root_path / name
            if not fpath.is_file():
                continue
            st = fpath.stat()
            rel = fpath.relative_to(CKPT_DIR).as_posix()
            total_bytes += st.st_size
            files.append(
                {
                    "relpath": rel,
                    "size": st.st_size,
                    "mtime": round(st.st_mtime, 3),
                }
            )

    files.sort(key=lambda item: item["relpath"])
    has_vae = any(f["relpath"] == "Wan2.2_VAE.pth" and f["size"] > 100_000_000 for f in files)
    has_t5 = any(f["relpath"].startswith("models_t5_") and f["size"] > 1_000_000_000 for f in files)
    has_dit = sum(1 for f in files if f["relpath"].endswith(".safetensors") and f["size"] > 100_000_000) >= 3

    data = {
        "ckpt_dir": str(CKPT_DIR),
        "ready": bool(has_vae and has_t5 and has_dit),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 2),
        "files": files,
    }
    _manifest_cache["ts"] = now
    _manifest_cache["data"] = data
    return data


def _job_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["has_image"] = bool(d.get("has_image"))
    job_id = d["id"]
    if d.get("status") == "completed" and d.get("output_path") and Path(d["output_path"]).is_file():
        d["output_url"] = f"/api/wan/outputs/{job_id}.mp4"
    else:
        d["output_url"] = None
    d.pop("image_path", None)
    d.pop("output_path", None)
    return d


def _create_job_record(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "A non-empty 'prompt' field is required."}),
            content_type="application/json",
        )

    size = _normalize_size(payload.get("size"))
    raw_frame = payload.get("frame_num")
    frame_num = int(raw_frame) if raw_frame is not None else None
    raw_steps = payload.get("sample_steps")
    sample_steps = int(raw_steps) if raw_steps is not None else None
    raw_seed = payload.get("seed")
    seed = int(raw_seed) if raw_seed is not None else None
    raw_dur = payload.get("duration_sec") or payload.get("duration")
    duration_sec = int(raw_dur) if raw_dur is not None else None
    requested_model = str(payload.get("model") or "").strip() or None
    audio_url = str(payload.get("audio_url") or "").strip() or None
    source_video_url = str(payload.get("video_url") or payload.get("source_video_url") or "").strip() or None
    webhook_url = str(payload.get("webhook_url") or "").strip() or None

    raw_image = payload.get("image_b64") or payload.get("image")
    job_id = uuid.uuid4().hex
    image_path: str | None = None
    has_image = 0

    if isinstance(raw_image, str) and raw_image.strip():
        b64_str = raw_image.strip()
        if "," in b64_str and b64_str.lower().startswith("data:"):
            b64_str = b64_str.split(",", 1)[1]
        try:
            img_bytes = base64.b64decode(b64_str, validate=False)
        except Exception as exc:
            raise web.HTTPBadRequest(
                text=json.dumps({"error": f"Invalid base64 image input: {exc}"}),
                content_type="application/json",
            ) from exc
        if len(img_bytes) > 25 * 1024 * 1024:
            raise web.HTTPBadRequest(
                text=json.dumps({"error": "Input image exceeds 25 MB limit."}),
                content_type="application/json",
            )
        img_file = INPUTS_DIR / f"{job_id}.png"
        img_file.write_bytes(img_bytes)
        image_path = str(img_file)
        has_image = 1

    mode = "a2v" if audio_url else ("i2v" if has_image else "t2v")
    now = time.time()
    with _db() as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                id, status, mode, prompt, size, frame_num, sample_steps, seed,
                has_image, image_path, webhook_url, requested_model, audio_url,
                source_video_url, duration_sec, created_at
            ) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                mode,
                prompt,
                size,
                frame_num,
                sample_steps,
                seed,
                has_image,
                image_path,
                webhook_url,
                requested_model,
                audio_url,
                source_video_url,
                duration_sec,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()

    _job_available_event.set()
    return _job_to_dict(row)


async def _run_serverless_job_bg(app: web.Application, job_id: str, provider: str) -> None:
    now = time.time()
    with _db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM jobs WHERE id = ? AND status = 'queued'", (job_id,)).fetchone()
        if not row:
            conn.commit()
            return
        req_model = row["requested_model"] if "requested_model" in row.keys() else None
        worker_id = f"serverless-{provider}:{req_model}" if req_model else f"serverless-{provider}"
        conn.execute(
            "UPDATE jobs SET status = 'running', worker_id = ?, started_at = ? WHERE id = ?",
            (worker_id, now, job_id),
        )
        conn.commit()

    out_path = OUTPUTS_DIR / f"{job_id}.mp4"
    img_path = Path(row["image_path"]) if row["image_path"] else None
    req_model = row["requested_model"] if "requested_model" in row.keys() else None
    aud_url = row["audio_url"] if "audio_url" in row.keys() else None
    src_vid = row["source_video_url"] if "source_video_url" in row.keys() else None
    dur_sec = row["duration_sec"] if "duration_sec" in row.keys() else None

    try:
        written = await execute_serverless_job(
            app["http_client"],
            job_id=job_id,
            provider=provider,
            prompt=row["prompt"],
            size=row["size"],
            frame_num=row["frame_num"],
            seed=row["seed"],
            image_path=img_path,
            dest_path=out_path,
            max_bytes=MAX_UPLOAD_BYTES,
            requested_model=req_model,
            audio_url=aud_url,
            source_video_url=src_vid,
            duration_sec=dur_sec,
        )
        done_at = time.time()
        with _db() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'completed', output_path = ?, output_bytes = ?, completed_at = ? WHERE id = ?",
                (str(out_path), written, done_at, job_id),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        job_dict = _job_to_dict(updated)
        if row["webhook_url"]:
            asyncio.get_running_loop().run_in_executor(
                None, _fire_webhook_bg, row["webhook_url"], {"event": "job.completed", "job": job_dict}
            )
    except Exception as exc:
        err_msg = str(exc)[:2000]
        done_at = time.time()
        with _db() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'failed', error = ?, completed_at = ? WHERE id = ?",
                (err_msg, done_at, job_id),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        job_dict = _job_to_dict(updated)
        if row["webhook_url"]:
            asyncio.get_running_loop().run_in_executor(
                None, _fire_webhook_bg, row["webhook_url"], {"event": "job.failed", "job": job_dict}
            )
    finally:
        waiter = _job_waiters.get(job_id)
        if waiter:
            waiter.set()


async def handle_health(req: web.Request) -> web.Response:
    manifest = _scan_weights_manifest()
    with _db() as conn:
        workers = _active_workers(conn)
        counts = {
            r["status"]: r["cnt"]
            for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status").fetchall()
        }
    serverless = await probe_serverless_health(req.app["http_client"])
    has_dedicated = len(workers) > 0
    has_serverless = bool(serverless.get("ready"))
    backend = (
        "dedicated-gpu"
        if has_dedicated
        else f"serverless-{serverless['provider']}"
        if has_serverless
        else "offline"
    )
    return web.json_response(
        {
            "ok": True,
            "service": "wan2.2-control-plane",
            "inference_local": False,
            "backend": backend,
            "rss_mb": _rss_mb(),
            "ckpt_dir": manifest["ckpt_dir"],
            "ckpt_ready": manifest["ready"],
            "ckpt_file_count": manifest["file_count"],
            "ckpt_total_bytes": manifest["total_bytes"],
            "ckpt_total_gb": manifest["total_gb"],
            "worker_online": has_dedicated or has_serverless,
            "worker_count": len(workers) + (1 if has_serverless else 0),
            "workers": workers,
            "serverless": serverless,
            "queue": {
                "queued": counts.get("queued", 0),
                "running": counts.get("running", 0),
                "completed": counts.get("completed", 0),
                "failed": counts.get("failed", 0),
            },
        }
    )


async def handle_create_job(req: web.Request) -> web.Response:
    _require_auth(req)
    try:
        payload = await req.json()
    except Exception as exc:
        raise web.HTTPBadRequest(
            text=json.dumps({"error": f"Invalid JSON body: {exc}"}),
            content_type="application/json",
        ) from exc
    if not isinstance(payload, dict):
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "JSON object body expected."}),
            content_type="application/json",
        )

    job = _create_job_record(payload)
    with _db() as conn:
        workers = _active_workers(conn)

    serverless_provider = configured_provider()
    dispatched_serverless = False
    if not workers and serverless_provider:
        asyncio.create_task(_run_serverless_job_bg(req.app, job["id"], serverless_provider))
        dispatched_serverless = True

    return web.json_response(
        {
            "ok": True,
            "job": job,
            "worker_online": len(workers) > 0 or dispatched_serverless,
            "backend": "dedicated-gpu" if workers else (f"serverless-{serverless_provider}" if dispatched_serverless else "queued"),
            "status_url": f"/api/wan/jobs/{job['id']}",
        },
        status=202,
    )


async def handle_generate_sync(req: web.Request) -> web.Response:
    """Synchronous compatibility endpoint called by ChatDPI-Platform (src/lib/media.ts)."""
    _require_auth(req)
    try:
        payload = await req.json()
    except Exception as exc:
        raise web.HTTPBadRequest(
            text=json.dumps({"error": f"Invalid JSON body: {exc}"}),
            content_type="application/json",
        ) from exc
    if not isinstance(payload, dict):
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "JSON object body expected."}),
            content_type="application/json",
        )

    keep_queued = bool(payload.get("keep_queued", False))
    offline_grace_sec = float(payload.get("offline_grace_sec", 2.0))
    wait_timeout_sec = min(1800.0, max(5.0, float(payload.get("wait_timeout_sec", 280.0))))

    with _db() as conn:
        workers_now = _active_workers(conn)
    serverless_provider = configured_provider()

    if not workers_now and not serverless_provider and not keep_queued:
        # Brief wait only if caller wants offline grace, otherwise fail fast so ChatDPI
        # doesn't stall interactive browser requests for 120+ seconds when GPU worker is off.
        if offline_grace_sec <= 0:
            return web.json_response(
                {
                    "error": (
                        "Wan2.2-TI2V-5B control plane is online, but no dedicated GPU worker "
                        "or serverless key (FAL_KEY / RUNPOD_API_KEY) is configured."
                    ),
                    "code": "gpu_worker_offline",
                    "worker_online": False,
                },
                status=503,
            )

    job = _create_job_record(payload)
    job_id = job["id"]
    waiter = asyncio.Event()
    _job_waiters[job_id] = waiter

    try:
        if not workers_now and serverless_provider:
            asyncio.create_task(_run_serverless_job_bg(req.app, job_id, serverless_provider))
        elif not workers_now:
            # Give a worker up to offline_grace_sec to claim before failing fast
            try:
                await asyncio.wait_for(waiter.wait(), timeout=min(offline_grace_sec, 5.0))
            except asyncio.TimeoutError:
                with _db() as conn:
                    row = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
                    if row and row["status"] == "queued" and not keep_queued:
                        conn.execute(
                            "UPDATE jobs SET status = 'failed', error = ?, completed_at = ? WHERE id = ? AND status = 'queued'",
                            ("No active GPU worker or serverless GPU key configured.", time.time(), job_id),
                        )
                        return web.json_response(
                            {
                                "error": (
                                    "Wan2.2-TI2V-5B control plane is online, but no dedicated GPU worker "
                                    "is connected and neither FAL_KEY nor RUNPOD_API_KEY is configured."
                                ),
                                "code": "gpu_worker_offline",
                                "worker_online": False,
                            },
                            status=503,
                        )

        deadline = time.time() + wait_timeout_sec
        while True:
            with _db() as conn:
                row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                raise web.HTTPInternalServerError(text=json.dumps({"error": "Job disappeared."}))
            if row["status"] == "completed":
                out_path = Path(row["output_path"])
                if not out_path.is_file():
                    raise web.HTTPInternalServerError(text=json.dumps({"error": "Output MP4 missing on disk."}))
                mp4_bytes = out_path.read_bytes()
                b64_mp4 = base64.b64encode(mp4_bytes).decode("ascii")
                return web.json_response(
                    {
                        "job_id": job_id,
                        "task": "ti2v-5B",
                        "size": row["size"],
                        "mode": row["mode"],
                        "worker_id": row["worker_id"],
                        "videos": [
                            {
                                "b64_mp4": b64_mp4,
                                "mime_type": "video/mp4",
                                "url": f"/api/wan/outputs/{job_id}.mp4",
                            }
                        ],
                    }
                )
            if row["status"] == "failed":
                return web.json_response(
                    {"error": row["error"] or "Wan2.2 GPU worker failed.", "job_id": job_id},
                    status=502,
                )

            remaining = deadline - time.time()
            if remaining <= 0:
                return web.json_response(
                    {
                        "error": "GPU worker is still rendering this video clip; poll /api/wan/jobs/{id}.",
                        "job_id": job_id,
                        "status": row["status"],
                        "status_url": f"/api/wan/jobs/{job_id}",
                    },
                    status=504,
                )

            waiter.clear()
            try:
                await asyncio.wait_for(waiter.wait(), timeout=min(5.0, remaining))
            except asyncio.TimeoutError:
                pass
    finally:
        _job_waiters.pop(job_id, None)


async def handle_list_jobs(req: web.Request) -> web.Response:
    _require_auth(req)
    limit = min(100, max(1, int(req.query.get("limit", "25"))))
    status_filter = req.query.get("status", "").strip()
    with _db() as conn:
        if status_filter:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status_filter, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return web.json_response({"jobs": [_job_to_dict(r) for r in rows]})


async def handle_get_job(req: web.Request) -> web.Response:
    _require_auth(req)
    job_id = req.match_info["job_id"]
    with _db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        raise web.HTTPNotFound(text=json.dumps({"error": "Job not found."}), content_type="application/json")
    return web.json_response({"job": _job_to_dict(row)})


async def handle_get_job_input(req: web.Request) -> web.Response:
    job_id = req.match_info["job_id"]
    sig = req.query.get("sig", "").strip()
    if sig and API_TOKEN and hmac.compare_digest(sig, sign_job_input(job_id, API_TOKEN)):
        pass
    else:
        _require_auth(req)
    with _db() as conn:
        row = conn.execute("SELECT image_path FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row or not row["image_path"]:
        raise web.HTTPNotFound(text=json.dumps({"error": "Job input image not found."}), content_type="application/json")
    fpath = Path(row["image_path"])
    if not fpath.is_file():
        raise web.HTTPNotFound(text=json.dumps({"error": "Image file missing on disk."}), content_type="application/json")
    return web.FileResponse(fpath)


async def handle_get_output(req: web.Request) -> web.Response:
    raw_name = req.match_info["filename"]
    if not raw_name.endswith(".mp4"):
        raw_name = f"{raw_name}.mp4"
    safe_name = Path(raw_name).name
    if not safe_name.endswith(".mp4") or len(safe_name) < 8:
        raise web.HTTPBadRequest(text=json.dumps({"error": "Invalid output filename."}), content_type="application/json")
    fpath = (OUTPUTS_DIR / safe_name).resolve()
    if fpath.parent != OUTPUTS_DIR or not fpath.is_file():
        raise web.HTTPNotFound(text=json.dumps({"error": "Video output not found."}), content_type="application/json")
    return web.FileResponse(
        fpath,
        headers={
            "Content-Type": "video/mp4",
            "Cache-Control": "public, max-age=86400",
        },
    )


def _upsert_worker(conn: sqlite3.Connection, payload: dict[str, Any]) -> str:
    worker_id = str(payload.get("worker_id") or "").strip() or "gpu-worker-1"
    gpu_name = str(payload.get("gpu_name") or "unknown").strip()
    vram_gb = float(payload.get("vram_gb") or 0.0)
    status = str(payload.get("status") or "idle").strip()
    conn.execute(
        """
        INSERT INTO workers (worker_id, gpu_name, vram_gb, status, last_seen)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(worker_id) DO UPDATE SET
            gpu_name = excluded.gpu_name,
            vram_gb = excluded.vram_gb,
            status = excluded.status,
            last_seen = excluded.last_seen
        """,
        (worker_id, gpu_name, vram_gb, status, time.time()),
    )
    return worker_id


async def handle_worker_heartbeat(req: web.Request) -> web.Response:
    _require_auth(req)
    payload = await req.json() if req.can_read_body else {}
    if not isinstance(payload, dict):
        payload = {}
    with _db() as conn:
        worker_id = _upsert_worker(conn, payload)
        workers = _active_workers(conn)
    return web.json_response({"ok": True, "worker_id": worker_id, "active_workers": len(workers)})


def _claim_oldest_queued(worker_id: str) -> sqlite3.Row | None:
    now = time.time()
    with _db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        # Recover stale running jobs only if worker died past STALE_JOB_SEC
        conn.execute(
            "UPDATE jobs SET status = 'queued', worker_id = NULL, started_at = NULL "
            "WHERE status = 'running' AND started_at < ?",
            (now - STALE_JOB_SEC,),
        )
        row = conn.execute(
            "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
        if not row:
            conn.commit()
            return None
        conn.execute(
            "UPDATE jobs SET status = 'running', worker_id = ?, started_at = ? WHERE id = ?",
            (worker_id, now, row["id"]),
        )
        updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
        conn.commit()
        return updated


async def handle_worker_claim(req: web.Request) -> web.Response:
    _require_auth(req)
    payload = await req.json() if req.can_read_body else {}
    if not isinstance(payload, dict):
        payload = {}
    wait_sec = min(30.0, max(0.0, float(payload.get("wait_sec", 20.0))))

    with _db() as conn:
        worker_id = _upsert_worker(conn, payload)

    row = _claim_oldest_queued(worker_id)
    if row is None and wait_sec > 0:
        deadline = time.time() + wait_sec
        while row is None:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            _job_available_event.clear()
            row = _claim_oldest_queued(worker_id)
            if row is not None:
                break
            try:
                await asyncio.wait_for(_job_available_event.wait(), timeout=min(5.0, remaining))
            except asyncio.TimeoutError:
                with _db() as conn:
                    _upsert_worker(conn, payload)
            row = _claim_oldest_queued(worker_id)

    if row is None:
        return web.json_response({"job": None})

    job_dict = _job_to_dict(row)
    wan_args: dict[str, Any] = {
        "task": "ti2v-5B",
        "size": row["size"],
        "offload_model": True,
        "convert_model_dtype": True,
        "t5_cpu": True,
        "prompt": row["prompt"],
    }
    if row["frame_num"] is not None:
        wan_args["frame_num"] = row["frame_num"]
    if row["sample_steps"] is not None:
        wan_args["sample_steps"] = row["sample_steps"]
    if row["seed"] is not None:
        wan_args["base_seed"] = row["seed"]
    if row["has_image"]:
        wan_args["input_image_path"] = f"/api/wan/jobs/{row['id']}/input"

    waiter = _job_waiters.get(row["id"])
    if waiter:
        waiter.set()

    return web.json_response({"job": job_dict, "wan_args": wan_args})


def _fire_webhook_bg(url: str, payload: dict[str, Any]) -> None:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "Wan2.2-ControlPlane/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except Exception:
        pass


async def handle_worker_complete(req: web.Request) -> web.Response:
    _require_auth(req)
    job_id = req.match_info["job_id"]
    with _db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        raise web.HTTPNotFound(text=json.dumps({"error": "Job not found."}), content_type="application/json")

    tmp_path = OUTPUTS_DIR / f".tmp-{job_id}.mp4"
    final_path = OUTPUTS_DIR / f"{job_id}.mp4"
    ctype = (req.headers.get("Content-Type") or "").lower()

    written = 0
    if "application/json" in ctype:
        body = await req.json()
        b64_mp4 = body.get("b64_mp4") if isinstance(body, dict) else None
        if not isinstance(b64_mp4, str) or not b64_mp4:
            raise web.HTTPBadRequest(text=json.dumps({"error": "Missing b64_mp4 in JSON body."}), content_type="application/json")
        raw_bytes = base64.b64decode(b64_mp4)
        tmp_path.write_bytes(raw_bytes)
        written = len(raw_bytes)
    elif "multipart/form-data" in ctype:
        reader = await req.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name in {"file", "video"}:
                with open(tmp_path, "wb") as fh:
                    while True:
                        chunk = await part.read_chunk(65536)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > MAX_UPLOAD_BYTES:
                            raise web.HTTPRequestEntityTooLarge(max_size=MAX_UPLOAD_BYTES, actual_size=written)
                        fh.write(chunk)
                break
    else:
        with open(tmp_path, "wb") as fh:
            async for chunk in req.content.iter_chunked(65536):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise web.HTTPRequestEntityTooLarge(max_size=MAX_UPLOAD_BYTES, actual_size=written)
                fh.write(chunk)

    if written <= 0 or not tmp_path.is_file():
        tmp_path.unlink(missing_ok=True)
        raise web.HTTPBadRequest(text=json.dumps({"error": "Empty video upload."}), content_type="application/json")

    os.replace(tmp_path, final_path)
    now = time.time()
    with _db() as conn:
        conn.execute(
            "UPDATE jobs SET status = 'completed', output_path = ?, output_bytes = ?, completed_at = ? WHERE id = ?",
            (str(final_path), written, now, job_id),
        )
        if row["worker_id"]:
            conn.execute(
                "UPDATE workers SET status = 'idle', last_seen = ?, jobs_completed = jobs_completed + 1 WHERE worker_id = ?",
                (now, row["worker_id"]),
            )
        updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()

    waiter = _job_waiters.get(job_id)
    if waiter:
        waiter.set()

    job_dict = _job_to_dict(updated)
    if row["webhook_url"]:
        asyncio.get_running_loop().run_in_executor(None, _fire_webhook_bg, row["webhook_url"], {"event": "job.completed", "job": job_dict})

    return web.json_response({"ok": True, "job": job_dict})


async def handle_worker_fail(req: web.Request) -> web.Response:
    _require_auth(req)
    job_id = req.match_info["job_id"]
    payload = await req.json() if req.can_read_body else {}
    err_msg = str(payload.get("error") or "Worker execution failed.")[:2000]
    now = time.time()
    with _db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            raise web.HTTPNotFound(text=json.dumps({"error": "Job not found."}), content_type="application/json")
        conn.execute(
            "UPDATE jobs SET status = 'failed', error = ?, completed_at = ? WHERE id = ?",
            (err_msg, now, job_id),
        )
        if row["worker_id"]:
            conn.execute(
                "UPDATE workers SET status = 'idle', last_seen = ? WHERE worker_id = ?",
                (now, row["worker_id"]),
            )
        updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()

    waiter = _job_waiters.get(job_id)
    if waiter:
        waiter.set()

    job_dict = _job_to_dict(updated)
    if row["webhook_url"]:
        asyncio.get_running_loop().run_in_executor(None, _fire_webhook_bg, row["webhook_url"], {"event": "job.failed", "job": job_dict})

    return web.json_response({"ok": True, "job": job_dict})


async def handle_weights_manifest(req: web.Request) -> web.Response:
    _require_auth(req)
    return web.json_response(_scan_weights_manifest())


def _resolve_weight_path(relpath: str) -> Path:
    clean = relpath.lstrip("/")
    if not clean or ".." in Path(clean).parts:
        raise web.HTTPForbidden(text=json.dumps({"error": "Invalid path."}), content_type="application/json")
    candidate = (CKPT_DIR / clean).resolve()
    try:
        candidate.relative_to(CKPT_DIR)
    except ValueError as exc:
        raise web.HTTPForbidden(text=json.dumps({"error": "Path escapes checkpoint root."}), content_type="application/json") from exc
    if not candidate.is_file():
        raise web.HTTPNotFound(text=json.dumps({"error": "Checkpoint file not found."}), content_type="application/json")
    return candidate


async def handle_weights_file(req: web.Request) -> web.Response:
    _require_auth(req)
    relpath = req.match_info["relpath"]
    fpath = _resolve_weight_path(relpath)
    return web.FileResponse(fpath)


def _compute_sha256_cached(relpath: str, fpath: Path) -> str:
    st = fpath.stat()
    with _db() as conn:
        cached = conn.execute(
            "SELECT size, mtime, sha256 FROM weight_hashes WHERE relpath = ?",
            (relpath,),
        ).fetchone()
        if cached and cached["size"] == st.st_size and abs(cached["mtime"] - st.st_mtime) < 0.01:
            return cached["sha256"]

    h = hashlib.sha256()
    with open(fpath, "rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()

    with _db() as conn:
        conn.execute(
            """
            INSERT INTO weight_hashes (relpath, size, mtime, sha256)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(relpath) DO UPDATE SET
                size = excluded.size,
                mtime = excluded.mtime,
                sha256 = excluded.sha256
            """,
            (relpath, st.st_size, st.st_mtime, digest),
        )
    return digest


async def handle_weights_sha256(req: web.Request) -> web.Response:
    _require_auth(req)
    relpath = req.match_info["relpath"]
    fpath = _resolve_weight_path(relpath)
    digest = await asyncio.get_running_loop().run_in_executor(None, _compute_sha256_cached, relpath, fpath)
    return web.json_response({"relpath": relpath, "size": fpath.stat().st_size, "sha256": digest})


async def _on_startup(app: web.Application) -> None:
    app["http_client"] = aiohttp.ClientSession()


async def _on_cleanup(app: web.Application) -> None:
    client = app.get("http_client")
    if client is not None:
        await client.close()


def build_app() -> web.Application:
    _init_db()
    app = web.Application(client_max_size=MAX_UPLOAD_BYTES)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    app.router.add_get("/health", handle_health)
    app.router.add_post("/generate", handle_generate_sync)
    app.router.add_post("/jobs", handle_create_job)
    app.router.add_get("/jobs", handle_list_jobs)
    app.router.add_get("/jobs/{job_id}", handle_get_job)
    app.router.add_get("/jobs/{job_id}/input", handle_get_job_input)
    app.router.add_get("/outputs/{filename}", handle_get_output)
    app.router.add_post("/worker/heartbeat", handle_worker_heartbeat)
    app.router.add_post("/worker/claim", handle_worker_claim)
    app.router.add_post("/worker/jobs/{job_id}/complete", handle_worker_complete)
    app.router.add_post("/worker/jobs/{job_id}/fail", handle_worker_fail)
    app.router.add_get("/weights/manifest", handle_weights_manifest)
    app.router.add_get("/weights/files/{relpath:.*}", handle_weights_file)
    app.router.add_get("/weights/sha256/{relpath:.*}", handle_weights_sha256)
    return app


def main() -> None:
    app = build_app()
    print(
        f"[wan2.2-control-plane] listening on http://{HOST}:{PORT} | ckpt_dir={CKPT_DIR} | rss={_rss_mb()}MB",
        flush=True,
    )
    web.run_app(app, host=HOST, port=PORT, print=None)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    main()
