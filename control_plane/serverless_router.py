"""Lightweight Async Serverless GPU Router for Wan2.2-TI2V-5B (Fal.ai & RunPod).

Runs strictly via HTTP APIs inside aiohttp (< 5 MB extra RAM overhead).
Submits T2V / I2V prompts to remote serverless H100/A100 GPUs, polls until
completion, and streams finished .mp4 clips directly to local disk so all URLs
served to end users remain 100% white-labeled on demuregram.org.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from pathlib import Path
from typing import Any

import aiohttp

DEFAULT_FAL_T2V_MODEL = "fal-ai/wan/v2.2-5b/text-to-video"
DEFAULT_FAL_I2V_MODEL = "fal-ai/wan/v2.2-5b/image-to-video"
FAL_QUEUE_BASE = "https://queue.fal.run"
RUNPOD_API_BASE = "https://api.runpod.ai/v2"

_probe_cache: dict[str, Any] = {"ts": 0.0, "provider": None, "data": None}


def configured_provider() -> str | None:
    mode = os.environ.get("WAN_SERVERLESS_PROVIDER", "auto").strip().lower()
    if mode == "off":
        return None
    has_fal = bool(os.environ.get("FAL_KEY", "").strip())
    has_runpod = bool(
        os.environ.get("RUNPOD_API_KEY", "").strip()
        and os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()
    )
    if mode == "fal":
        return "fal" if has_fal else None
    if mode == "runpod":
        return "runpod" if has_runpod else None
    if has_fal:
        return "fal"
    if has_runpod:
        return "runpod"
    return None


async def probe_serverless_health(session: aiohttp.ClientSession) -> dict[str, Any]:
    provider = configured_provider()
    if not provider:
        return {
            "configured": False,
            "provider": None,
            "ready": False,
            "detail": "Set FAL_KEY or RUNPOD_API_KEY + RUNPOD_ENDPOINT_ID to enable serverless GPU routing.",
        }

    now = time.time()
    if (
        _probe_cache["data"] is not None
        and _probe_cache["provider"] == provider
        and (now - _probe_cache["ts"]) < 60.0
    ):
        return _probe_cache["data"]

    result: dict[str, Any]
    try:
        if provider == "fal":
            model = os.environ.get("FAL_WAN_T2V_MODEL", DEFAULT_FAL_T2V_MODEL).strip() or DEFAULT_FAL_T2V_MODEL
            fal_key = os.environ.get("FAL_KEY", "").strip()
            url = f"{FAL_QUEUE_BASE}/{model}"
            async with session.options(
                url,
                headers={"Authorization": f"Key {fal_key}"},
                timeout=aiohttp.ClientTimeout(total=8),
            ) as resp:
                ok = resp.status in (200, 204, 404, 405)
                result = {
                    "configured": True,
                    "provider": "fal",
                    "model": model,
                    "ready": ok,
                    "http_status": resp.status,
                }
        else:
            api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
            endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()
            url = f"{RUNPOD_API_BASE}/{endpoint_id}/health"
            async with session.get(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=aiohttp.ClientTimeout(total=8),
            ) as resp:
                body = await resp.json(content_type=None) if resp.status == 200 else None
                result = {
                    "configured": True,
                    "provider": "runpod",
                    "endpoint_id": endpoint_id,
                    "ready": resp.status == 200,
                    "http_status": resp.status,
                    **(
                        {"workers": body["workers"]}
                        if isinstance(body, dict) and "workers" in body
                        else {}
                    ),
                }
    except Exception as exc:
        result = {
            "configured": True,
            "provider": provider,
            "ready": False,
            "error": str(exc)[:200],
        }

    _probe_cache["ts"] = now
    _probe_cache["provider"] = provider
    _probe_cache["data"] = result
    return result


def _aspect_from_size(size: str) -> str:
    return "9:16" if size.startswith("704*") or size.startswith("720*") else "16:9"


async def _stream_download_mp4(
    session: aiohttp.ClientSession,
    video_url: str,
    dest_path: Path,
    max_bytes: int,
) -> int:
    tmp_path = dest_path.with_name(f".tmp-{dest_path.name}")
    written = 0
    async with session.get(
        video_url,
        timeout=aiohttp.ClientTimeout(total=180),
    ) as resp:
        if resp.status >= 400:
            detail = (await resp.text())[:300]
            raise RuntimeError(f"Video download failed HTTP {resp.status}: {detail}")
        with open(tmp_path, "wb") as fh:
            async for chunk in resp.content.iter_chunked(65536):
                written += len(chunk)
                if written > max_bytes:
                    raise RuntimeError("Downloaded video exceeds MAX_UPLOAD_BYTES limit.")
                fh.write(chunk)
    os.replace(tmp_path, dest_path)
    return written


async def _run_fal(
    session: aiohttp.ClientSession,
    *,
    prompt: str,
    size: str,
    frame_num: int | None,
    seed: int | None,
    image_path: Path | None,
    dest_path: Path,
    max_bytes: int,
) -> int:
    fal_key = os.environ.get("FAL_KEY", "").strip()
    if not fal_key:
        raise RuntimeError("FAL_KEY is not configured.")

    if image_path and image_path.is_file():
        model = os.environ.get("FAL_WAN_I2V_MODEL", DEFAULT_FAL_I2V_MODEL).strip() or DEFAULT_FAL_I2V_MODEL
        b64_img = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload: dict[str, Any] = {
            "prompt": prompt,
            "image_url": f"data:image/png;base64,{b64_img}",
            "num_frames": frame_num or 121,
            "frames_per_second": 24,
            "resolution": "720p",
            "aspect_ratio": _aspect_from_size(size),
        }
    else:
        model = os.environ.get("FAL_WAN_T2V_MODEL", DEFAULT_FAL_T2V_MODEL).strip() or DEFAULT_FAL_T2V_MODEL
        payload = {
            "prompt": prompt,
            "num_frames": frame_num or 121,
            "frames_per_second": 24,
            "resolution": "720p",
            "aspect_ratio": _aspect_from_size(size),
            "enable_prompt_expansion": False,
        }

    if seed is not None:
        payload["seed"] = seed

    headers = {
        "Authorization": f"Key {fal_key}",
        "Content-Type": "application/json",
    }
    submit_url = f"{FAL_QUEUE_BASE}/{model}"
    async with session.post(
        submit_url,
        json=payload,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=30),
    ) as sub:
        sub_body = await sub.json(content_type=None)
        if sub.status >= 400 or not isinstance(sub_body, dict):
            raise RuntimeError(f"Fal submit HTTP {sub.status}: {str(sub_body)[:300]}")
        status_url = sub_body.get("status_url")
        response_url = sub_body.get("response_url")
        if not status_url or not response_url:
            raise RuntimeError(f"Unexpected Fal queue response: {str(sub_body)[:300]}")

    deadline = time.time() + float(os.environ.get("WAN_SERVERLESS_TIMEOUT_SEC", "270"))
    while time.time() < deadline:
        await asyncio.sleep(2.0)
        async with session.get(
            status_url,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as st_resp:
            st_data = await st_resp.json(content_type=None)
            state = st_data.get("status") if isinstance(st_data, dict) else None
            if state == "COMPLETED":
                break
            if state in ("FAILED", "CANCELLED"):
                raise RuntimeError(f"Fal job {state}: {str(st_data)[:300]}")
    else:
        raise RuntimeError("Serverless GPU video generation timed out.")

    async with session.get(
        response_url,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=30),
    ) as res_resp:
        res_data = await res_resp.json(content_type=None)
        if res_resp.status >= 400 or not isinstance(res_data, dict):
            raise RuntimeError(f"Fal result HTTP {res_resp.status}: {str(res_data)[:300]}")

    video_url = (
        (res_data.get("video") or {}).get("url")
        if isinstance(res_data.get("video"), dict)
        else None
    )
    if not video_url:
        raise RuntimeError(f"Fal response missing video.url: {str(res_data)[:300]}")

    return await _stream_download_mp4(session, str(video_url), dest_path, max_bytes)


async def _run_runpod(
    session: aiohttp.ClientSession,
    *,
    prompt: str,
    size: str,
    frame_num: int | None,
    seed: int | None,
    image_path: Path | None,
    dest_path: Path,
    max_bytes: int,
) -> int:
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()
    if not api_key or not endpoint_id:
        raise RuntimeError("RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID are required.")

    job_input: dict[str, Any] = {
        "task": "ti2v-5B",
        "prompt": prompt,
        "size": size,
        "num_frames": frame_num or 121,
        "offload_model": True,
        "convert_model_dtype": True,
        "t5_cpu": True,
    }
    if seed is not None:
        job_input["seed"] = seed
    if image_path and image_path.is_file():
        job_input["image_base64"] = base64.b64encode(image_path.read_bytes()).decode("ascii")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    async with session.post(
        f"{RUNPOD_API_BASE}/{endpoint_id}/run",
        json={"input": job_input},
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=30),
    ) as sub:
        sub_body = await sub.json(content_type=None)
        if sub.status >= 400 or not isinstance(sub_body, dict) or not sub_body.get("id"):
            raise RuntimeError(f"RunPod submit HTTP {sub.status}: {str(sub_body)[:300]}")
        run_id = sub_body["id"]

    deadline = time.time() + float(os.environ.get("WAN_SERVERLESS_TIMEOUT_SEC", "270"))
    final_data: dict[str, Any] = {}
    while time.time() < deadline:
        await asyncio.sleep(2.5)
        async with session.get(
            f"{RUNPOD_API_BASE}/{endpoint_id}/status/{run_id}",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=20),
        ) as st_resp:
            st_data = await st_resp.json(content_type=None)
            if not isinstance(st_data, dict):
                continue
            status = st_data.get("status")
            if status == "COMPLETED":
                final_data = st_data
                break
            if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise RuntimeError(f"RunPod job {status}: {str(st_data)[:300]}")
    else:
        raise RuntimeError("RunPod Serverless job timed out.")

    output = final_data.get("output") or {}
    if isinstance(output, dict) and isinstance(output.get("video_url"), str):
        return await _stream_download_mp4(session, output["video_url"], dest_path, max_bytes)

    b64_val = None
    if isinstance(output, dict):
        b64_val = output.get("b64_mp4") or output.get("video_base64") or output.get("video")
    if isinstance(b64_val, str) and b64_val:
        if "," in b64_val and b64_val.lower().startswith("data:"):
            b64_val = b64_val.split(",", 1)[1]
        raw = base64.b64decode(b64_val)
        dest_path.write_bytes(raw)
        return len(raw)

    raise RuntimeError(f"RunPod output missing video_url or b64_mp4: {str(output)[:300]}")


async def execute_serverless_job(
    session: aiohttp.ClientSession,
    *,
    provider: str,
    prompt: str,
    size: str,
    frame_num: int | None,
    seed: int | None,
    image_path: Path | None,
    dest_path: Path,
    max_bytes: int,
) -> int:
    if provider == "fal":
        return await _run_fal(
            session,
            prompt=prompt,
            size=size,
            frame_num=frame_num,
            seed=seed,
            image_path=image_path,
            dest_path=dest_path,
            max_bytes=max_bytes,
        )
    if provider == "runpod":
        return await _run_runpod(
            session,
            prompt=prompt,
            size=size,
            frame_num=frame_num,
            seed=seed,
            image_path=image_path,
            dest_path=dest_path,
            max_bytes=max_bytes,
        )
    raise RuntimeError(f"Unsupported serverless provider: {provider}")
