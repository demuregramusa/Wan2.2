"""Lightweight Async Video Routing Backend for Wan2.2-TI2V-5B Control Plane.

Runs strictly via HTTP APIs inside aiohttp (< 5 MB extra RAM overhead).
Supports multiple remote GPU backends so cloud.mysrver.top never loads torch
or 31.85 GB model weights in CPU RAM while keeping all served .mp4 URLs 100%
white-labeled on demuregram.org:

  1. Wan2GP Streamable-HTTP MCP Server (`WAN2GP_MCP_URL`)
     `python wgp.py --mcp --mcp-api-version 1 --mcp-transport streamable-http`
  2. Muapi.ai Hosted Video API (`MUAPI_API_KEY`, matching Open-Generative-AI)
  3. Fal.ai Serverless Queue (`FAL_KEY`)
  4. RunPod Serverless (`RUNPOD_API_KEY` + `RUNPOD_ENDPOINT_ID`)
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import aiohttp

DEFAULT_FAL_T2V_MODEL = "fal-ai/wan/v2.2-5b/text-to-video"
DEFAULT_FAL_I2V_MODEL = "fal-ai/wan/v2.2-5b/image-to-video"
FAL_QUEUE_BASE = "https://queue.fal.run"

MUAPI_BASE_URL = "https://api.muapi.ai"
DEFAULT_MUAPI_T2V_MODEL = "wan2.2-text-to-video"
DEFAULT_MUAPI_I2V_MODEL = "wan2.2-image-to-video"
DEFAULT_MUAPI_LIPSYNC_IMG_MODEL = "ltx-2.3-lipsync"
DEFAULT_MUAPI_LIPSYNC_VID_MODEL = "latentsync-video"

MUAPI_MODEL_ALIASES: dict[str, tuple[str, str]] = {
    "auto": (DEFAULT_MUAPI_T2V_MODEL, DEFAULT_MUAPI_I2V_MODEL),
    "wan2.2": (DEFAULT_MUAPI_T2V_MODEL, DEFAULT_MUAPI_I2V_MODEL),
    "wan2.2-ti2v-5b": (DEFAULT_MUAPI_T2V_MODEL, DEFAULT_MUAPI_I2V_MODEL),
    "wan2.6": ("wan2.6-text-to-video", DEFAULT_MUAPI_I2V_MODEL),
    "veo-3.1": ("veo3.1-text-to-video", "veo3.1-text-to-video"),
    "veo-3.1-fast": ("veo3.1-fast-text-to-video", "veo3.1-fast-text-to-video"),
    "kling": ("kling-v2.1-master-t2v", "kling-v2.1-master-t2v"),
    "kling-v2.1": ("kling-v2.1-master-t2v", "kling-v2.1-master-t2v"),
    "seedance": ("seedance-pro-t2v", "seedance-pro-t2v"),
    "hailuo": ("minimax-hailuo-02-pro-t2v", "minimax-hailuo-02-pro-t2v"),
    "runway": ("runway-text-to-video", "runway-text-to-video"),
}

RUNPOD_API_BASE = "https://api.runpod.ai/v2"

WAN2GP_PROTOCOL_VERSION = "2025-06-18"
WAN2GP_DEFAULT_T2V_MODEL = "t2v_2_2"
WAN2GP_DEFAULT_I2V_MODEL = "i2v_2_2"

_probe_cache: dict[str, Any] = {"ts": 0.0, "provider": None, "data": None}


def configured_provider() -> str | None:
    mode = os.environ.get("WAN_SERVERLESS_PROVIDER", "auto").strip().lower()
    if mode == "off":
        return None

    has_wan2gp = bool(os.environ.get("WAN2GP_MCP_URL", "").strip())
    has_muapi = bool(os.environ.get("MUAPI_API_KEY", "").strip())
    has_fal = bool(os.environ.get("FAL_KEY", "").strip())
    has_runpod = bool(
        os.environ.get("RUNPOD_API_KEY", "").strip()
        and os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()
    )

    if mode == "wan2gp":
        return "wan2gp" if has_wan2gp else None
    if mode == "muapi":
        return "muapi" if has_muapi else None
    if mode == "fal":
        return "fal" if has_fal else None
    if mode == "runpod":
        return "runpod" if has_runpod else None

    for name, present in (
        ("wan2gp", has_wan2gp),
        ("muapi", has_muapi),
        ("fal", has_fal),
        ("runpod", has_runpod),
    ):
        if present:
            return name
    return None


def sign_job_input(job_id: str, secret: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        f"input:{job_id}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:32]


def _normalize_mcp_url(raw: str) -> str:
    trimmed = raw.strip().rstrip("/")
    if not trimmed:
        return ""
    return trimmed if trimmed.endswith("/mcp") else f"{trimmed}/mcp"


def _parse_mcp_rpc_response(text: str, content_type: str | None, msg_id: int) -> dict[str, Any] | None:
    if content_type and "text/event-stream" in content_type.lower():
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and parsed.get("id") == msg_id:
                    return parsed
            except json.JSONDecodeError:
                continue
        return None
    return json.loads(text) if text.strip() else None


class _Wan2GpMcpClient:
    def __init__(self, url: str, session: aiohttp.ClientSession) -> None:
        self.endpoint = _normalize_mcp_url(url)
        self.session = session
        self.session_id: str | None = None
        self.next_id = 1
        self._initialized = False

    async def _rpc(self, method: str, params: dict[str, Any], *, notify: bool = False, timeout_s: int = 30) -> Any:
        msg_id = self.next_id
        if not notify:
            self.next_id += 1
        body = (
            {"jsonrpc": "2.0", "method": method, "params": params}
            if notify
            else {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params}
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": WAN2GP_PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        async with self.session.post(
            self.endpoint,
            json=body,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            text = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"Wan2GP MCP HTTP {resp.status}: {text[:250]}")
            if notify:
                return None
            msg = _parse_mcp_rpc_response(text, resp.headers.get("Content-Type"), msg_id)
            if not msg:
                raise RuntimeError(f"Wan2GP MCP returned empty response for {method}")
            if "error" in msg and msg["error"]:
                err = msg["error"]
                raise RuntimeError(f"Wan2GP MCP error: {err.get('message') or json.dumps(err)}")
            return msg.get("result")

    async def ensure_initialized(self) -> dict[str, Any]:
        if self._initialized:
            return {}
        info = await self._rpc(
            "initialize",
            {
                "protocolVersion": WAN2GP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "chatdpi-control-plane", "version": "1.0"},
            },
            timeout_s=12,
        )
        await self._rpc("notifications/initialized", {}, notify=True, timeout_s=10)
        self._initialized = True
        return info or {}

    async def probe(self) -> dict[str, Any]:
        info = await self.ensure_initialized()
        tools_res = await self._rpc("tools/list", {}, timeout_s=12)
        names = {t.get("name") for t in (tools_res or {}).get("tools", []) if isinstance(t, dict)}
        if "wangp_generate" not in names or "wangp_get_job" not in names:
            raise RuntimeError("Remote MCP does not expose wangp_generate / wangp_get_job.")
        srv = info.get("serverInfo") or {}
        return {
            "server": srv.get("name", "WanGP"),
            "version": srv.get("version", "unknown"),
        }

    async def call_tool(self, name: str, args: dict[str, Any], timeout_s: int = 30) -> Any:
        await self.ensure_initialized()
        res = await self._rpc("tools/call", {"name": name, "arguments": args}, timeout_s=timeout_s)
        payload = (res or {}).get("structuredContent")
        if payload is None:
            payload = "\n".join(c.get("text", "") for c in (res or {}).get("content", []) if isinstance(c, dict))
        if (res or {}).get("isError"):
            raise RuntimeError(payload if isinstance(payload, str) else json.dumps(payload))
        return payload

    def _transfer_url(self, rel_or_abs: str) -> str:
        if rel_or_abs.startswith("http://") or rel_or_abs.startswith("https://"):
            return rel_or_abs
        base = self.endpoint[:-4] if self.endpoint.endswith("/mcp") else self.endpoint
        if rel_or_abs.startswith("/"):
            from urllib.parse import urlsplit
            parts = urlsplit(base)
            return f"{parts.scheme}://{parts.netloc}{rel_or_abs}"
        return f"{base.rstrip('/')}/{rel_or_abs.lstrip('/')}"

    async def upload_image(self, image_path: Path) -> str:
        slot = await self.call_tool("wangp_create_gallery_upload", {"filename": image_path.name or "start.png"})
        upload_url = self._transfer_url(str(slot["upload_url"]))
        data = image_path.read_bytes()
        async with self.session.put(
            upload_url,
            data=data,
            headers={"Content-Type": "image/png"},
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            body = await resp.json(content_type=None)
            if resp.status >= 400 or not isinstance(body, dict) or not body.get("media_id"):
                raise RuntimeError(f"Wan2GP gallery upload failed HTTP {resp.status}: {str(body)[:200]}")
            return str(body["media_id"])

    async def download_to(self, media_id: str, dest_path: Path, max_bytes: int) -> int:
        slot = await self.call_tool("wangp_create_gallery_download", {"media_id": media_id})
        dl_url = self._transfer_url(str(slot["download_url"]))
        return await _stream_download_mp4(self.session, dl_url, dest_path, max_bytes)


async def probe_serverless_health(session: aiohttp.ClientSession) -> dict[str, Any]:
    provider = configured_provider()
    if not provider:
        return {
            "configured": False,
            "provider": None,
            "ready": False,
            "detail": (
                "Set WAN2GP_MCP_URL, MUAPI_API_KEY, FAL_KEY, or "
                "RUNPOD_API_KEY + RUNPOD_ENDPOINT_ID to enable remote GPU routing."
            ),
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
        if provider == "wan2gp":
            mcp_url = os.environ.get("WAN2GP_MCP_URL", "").strip()
            client = _Wan2GpMcpClient(mcp_url, session)
            info = await client.probe()
            result = {
                "configured": True,
                "provider": "wan2gp",
                "endpoint": client.endpoint,
                "ready": True,
                **info,
            }
        elif provider == "muapi":
            api_key = os.environ.get("MUAPI_API_KEY", "").strip()
            base = os.environ.get("MUAPI_BASE_URL", MUAPI_BASE_URL).strip().rstrip("/")
            url = f"{base}/api/v1/account/balance"
            async with session.get(
                url,
                headers={"x-api-key": api_key, "Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=8),
            ) as resp:
                body = await resp.json(content_type=None) if resp.status == 200 else None
                balance = float(body.get("balance", 0.0)) if isinstance(body, dict) else 0.0
                key_valid = resp.status == 200
                ready = key_valid
                result = {
                    "configured": True,
                    "provider": "muapi",
                    "model": os.environ.get("MUAPI_WAN_T2V_MODEL", DEFAULT_MUAPI_T2V_MODEL),
                    "key_valid": key_valid,
                    "balance_usd": balance,
                    "plan": "bronze" if balance <= 0.0 else "payg",
                    "ready": ready,
                    "http_status": resp.status,
                    **({"detail": "Muapi API key rejected."} if not key_valid else {}),
                }
        elif provider == "fal":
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


async def _run_wan2gp_mcp(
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
    mcp_url = os.environ.get("WAN2GP_MCP_URL", "").strip()
    if not mcp_url:
        raise RuntimeError("WAN2GP_MCP_URL is not configured.")
    client = _Wan2GpMcpClient(mcp_url, session)

    aspect = _aspect_from_size(size)
    resolution = "480x832" if aspect == "9:16" else "832x480"
    is_i2v = bool(image_path and image_path.is_file())
    model_type = (
        os.environ.get("WAN2GP_I2V_MODEL", WAN2GP_DEFAULT_I2V_MODEL)
        if is_i2v
        else os.environ.get("WAN2GP_T2V_MODEL", WAN2GP_DEFAULT_T2V_MODEL)
    )
    settings: dict[str, Any] = {
        "model_type": model_type,
        "prompt": prompt,
        "resolution": os.environ.get("WAN2GP_RESOLUTION", resolution),
        "seed": seed if (seed is not None and seed >= 0) else random.randint(0, 2147483647),
    }
    if frame_num:
        settings["video_length"] = frame_num
    if is_i2v and image_path is not None:
        settings["image_start"] = await client.upload_image(image_path)

    job = await client.call_tool("wangp_generate", {"source": settings, "wait": False, "event_limit": 0})
    mcp_job_id = job.get("job_id")
    if not mcp_job_id:
        raise RuntimeError("Wan2GP MCP did not return job_id.")

    deadline = time.time() + float(os.environ.get("WAN_SERVERLESS_TIMEOUT_SEC", "280"))
    snapshot = job
    while not snapshot.get("done"):
        if time.time() >= deadline:
            raise RuntimeError(f"Wan2GP MCP generation timed out ({mcp_job_id}).")
        await asyncio.sleep(2.0)
        snapshot = await client.call_tool("wangp_get_job", {"job_id": mcp_job_id, "event_limit": 20})

    result = snapshot.get("result") or {}
    if result.get("cancelled") or not result.get("success"):
        errs = "; ".join(str(e.get("message") or e) for e in (result.get("errors") or []))
        raise RuntimeError(f"Wan2GP MCP job failed: {errs or 'unknown error'}")

    items = result.get("gallery_items") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("media_id"):
        raise RuntimeError("Wan2GP MCP finished without gallery media_id.")

    return await client.download_to(str(items[0]["media_id"]), dest_path, max_bytes)


async def _run_muapi(
    session: aiohttp.ClientSession,
    *,
    job_id: str,
    prompt: str,
    size: str,
    image_path: Path | None,
    dest_path: Path,
    max_bytes: int,
    requested_model: str | None = None,
    audio_url: str | None = None,
    source_video_url: str | None = None,
    duration_sec: int | None = None,
) -> int:
    api_key = os.environ.get("MUAPI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("MUAPI_API_KEY is not configured.")
    base = os.environ.get("MUAPI_BASE_URL", MUAPI_BASE_URL).strip().rstrip("/")
    aspect = _aspect_from_size(size)
    public_base = os.environ.get("WAN_PUBLIC_BASE_URL", "https://platform.demuregram.org/api/wan").rstrip("/")
    secret = os.environ.get("WAN_API_TOKEN", "").strip()
    sig = sign_job_input(job_id, secret) if secret else ""

    has_image = bool(image_path and image_path.is_file())
    clean_audio = (audio_url or "").strip()
    clean_source_vid = (source_video_url or "").strip()
    norm_model = (requested_model or "").strip().lower()

    if clean_audio and clean_source_vid:
        model = DEFAULT_MUAPI_LIPSYNC_VID_MODEL
        payload: dict[str, Any] = {
            "video_url": clean_source_vid,
            "audio_url": clean_audio,
        }
    elif clean_audio and has_image:
        model = DEFAULT_MUAPI_LIPSYNC_IMG_MODEL
        payload = {
            "prompt": prompt,
            "image_url": f"{public_base}/jobs/{job_id}/input?sig={sig}",
            "audio_url": clean_audio,
            "resolution": os.environ.get("MUAPI_WAN_RESOLUTION", "720p"),
        }
    else:
        resolved_pair = MUAPI_MODEL_ALIASES.get(norm_model)
        if resolved_pair:
            t2v_slug, i2v_slug = resolved_pair
        elif norm_model and norm_model not in ("", "auto"):
            t2v_slug, i2v_slug = norm_model, norm_model
        else:
            t2v_slug = os.environ.get("MUAPI_WAN_T2V_MODEL", DEFAULT_MUAPI_T2V_MODEL).strip() or DEFAULT_MUAPI_T2V_MODEL
            i2v_slug = os.environ.get("MUAPI_WAN_I2V_MODEL", DEFAULT_MUAPI_I2V_MODEL).strip() or DEFAULT_MUAPI_I2V_MODEL

        dur = duration_sec if duration_sec in (4, 5, 6, 8, 10) else int(os.environ.get("MUAPI_WAN_DURATION", "5"))
        payload = {
            "prompt": prompt,
            "aspect_ratio": aspect,
            "resolution": os.environ.get("MUAPI_WAN_RESOLUTION", "720p"),
            "quality": os.environ.get("MUAPI_WAN_QUALITY", "high"),
            "duration": dur,
        }
        if has_image:
            model = i2v_slug
            payload["image_url"] = f"{public_base}/jobs/{job_id}/input?sig={sig}"
        else:
            model = t2v_slug

    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
    }
    async with session.post(
        f"{base}/api/v1/{model}",
        json=payload,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=30),
    ) as sub:
        sub_body = await sub.json(content_type=None)
        if sub.status >= 400 or not isinstance(sub_body, dict):
            raise RuntimeError(f"Muapi submit HTTP {sub.status}: {str(sub_body)[:300]}")
        request_id = sub_body.get("request_id") or sub_body.get("id")
        if not request_id:
            direct_url = (
                (sub_body.get("outputs") or [None])[0]
                or sub_body.get("url")
                or (sub_body.get("output") or {}).get("url")
            )
            if direct_url:
                return await _stream_download_mp4(session, str(direct_url), dest_path, max_bytes)
            raise RuntimeError(f"Muapi submit missing request_id: {str(sub_body)[:300]}")

    poll_url = f"{base}/api/v1/predictions/{request_id}/result"
    deadline = time.time() + float(os.environ.get("WAN_SERVERLESS_TIMEOUT_SEC", "270"))
    result_data: dict[str, Any] = {}
    while time.time() < deadline:
        await asyncio.sleep(2.0)
        async with session.get(
            poll_url,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=20),
        ) as p_resp:
            if p_resp.status >= 500:
                continue
            p_body = await p_resp.json(content_type=None)
            if p_resp.status >= 400:
                raise RuntimeError(f"Muapi poll HTTP {p_resp.status}: {str(p_body)[:250]}")
            if not isinstance(p_body, dict):
                continue
            status = str(p_body.get("status") or "").lower()
            if status in ("completed", "succeeded", "success"):
                result_data = p_body
                break
            if status in ("failed", "error", "cancelled", "canceled"):
                raise RuntimeError(f"Muapi job {status}: {str(p_body)[:300]}")
    else:
        raise RuntimeError(f"Muapi job timed out ({request_id}).")

    outputs = result_data.get("outputs")
    video_url = (
        outputs[0]
        if isinstance(outputs, list) and outputs
        else result_data.get("url")
        or (result_data.get("output") or {}).get("url")
    )
    if not video_url:
        raise RuntimeError(f"Muapi result missing output video URL: {str(result_data)[:300]}")
    return await _stream_download_mp4(session, str(video_url), dest_path, max_bytes)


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
    job_id: str,
    provider: str,
    prompt: str,
    size: str,
    frame_num: int | None,
    seed: int | None,
    image_path: Path | None,
    dest_path: Path,
    max_bytes: int,
    requested_model: str | None = None,
    audio_url: str | None = None,
    source_video_url: str | None = None,
    duration_sec: int | None = None,
) -> int:
    if provider == "wan2gp":
        return await _run_wan2gp_mcp(
            session,
            prompt=prompt,
            size=size,
            frame_num=frame_num,
            seed=seed,
            image_path=image_path,
            dest_path=dest_path,
            max_bytes=max_bytes,
        )
    if provider == "muapi":
        return await _run_muapi(
            session,
            job_id=job_id,
            prompt=prompt,
            size=size,
            image_path=image_path,
            dest_path=dest_path,
            max_bytes=max_bytes,
            requested_model=requested_model,
            audio_url=audio_url,
            source_video_url=source_video_url,
            duration_sec=duration_sec,
        )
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
