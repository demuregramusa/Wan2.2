"""Resumable Wan2.2-TI2V-5B Weight Synchronizer (Zero Hugging Face Downloads).

Pulls the already-verified ~33 GB Wan2.2-TI2V-5B checkpoint directory directly
from the Demure cPanel control plane over authenticated HTTPS using 32 MB HTTP
Range chunks (resumable, safe behind Apache/Passenger timeouts) OR via rsync/SSH.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_URL = os.environ.get("WAN_CONTROL_PLANE_URL", "https://platform.demuregram.org/api/wan").rstrip("/")
DEFAULT_TOKEN = os.environ.get("WAN_API_TOKEN", "").strip()
DEFAULT_DEST = os.environ.get("WAN_CKPT_DIR", str(Path(__file__).resolve().parent.parent / "Wan2.2-TI2V-5B"))
CHUNK_BYTES = int(os.environ.get("WAN_SYNC_CHUNK_MB", "32")) * 1024 * 1024


def _api_get_json(url: str, token: str) -> dict:
    headers = {"Accept": "application/json", "User-Agent": "Wan2.2-GPU-Worker/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file_chunked(url: str, token: str, dest: Path, expected_size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == expected_size:
        return

    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.is_file() else 0
    if offset > expected_size:
        part.unlink(missing_ok=True)
        offset = 0

    mode = "ab" if offset > 0 else "wb"
    started = time.time()
    bytes_this_run = 0

    with open(part, mode) as fh:
        while offset < expected_size:
            end = min(expected_size - 1, offset + CHUNK_BYTES - 1)
            headers = {
                "Range": f"bytes={offset}-{end}",
                "User-Agent": "Wan2.2-GPU-Worker/1.0",
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"

            attempt = 0
            while True:
                attempt += 1
                try:
                    req = urllib.request.Request(url, headers=headers, method="GET")
                    with urllib.request.urlopen(req, timeout=180) as resp:
                        if resp.status not in (200, 206):
                            raise RuntimeError(f"Unexpected HTTP {resp.status}")
                        # If server ignored Range and returned 200 full file from byte 0
                        if resp.status == 200 and offset > 0:
                            fh.seek(0)
                            fh.truncate(0)
                            offset = 0
                        while True:
                            buf = resp.read(1024 * 1024)
                            if not buf:
                                break
                            fh.write(buf)
                            offset += len(buf)
                            bytes_this_run += len(buf)
                    break
                except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
                    if attempt >= 5:
                        raise RuntimeError(f"Failed downloading {dest.name} at offset {offset}: {exc}") from exc
                    wait_s = min(30, 2 ** attempt)
                    print(f"  [retry {attempt}/5] {dest.name} ({exc}) - waiting {wait_s}s...", flush=True)
                    time.sleep(wait_s)

            pct = (offset / expected_size * 100.0) if expected_size else 100.0
            elapsed = max(0.1, time.time() - started)
            mb_s = (bytes_this_run / (1024 * 1024)) / elapsed
            print(
                f"  -> {dest.name}: {offset / (1024**2):.1f} / {expected_size / (1024**2):.1f} MB ({pct:.1f}%, {mb_s:.1f} MB/s)",
                flush=True,
            )

    if part.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {dest.name}: got {part.stat().st_size}, expected {expected_size}")
    os.replace(part, dest)


def sync_via_https(base_url: str, token: str, dest_dir: Path, verify_hash: bool = False) -> None:
    manifest_url = f"{base_url}/weights/manifest"
    print(f"[sync] Fetching weight manifest from {manifest_url} ...", flush=True)
    manifest = _api_get_json(manifest_url, token)
    if not manifest.get("ready"):
        raise RuntimeError(f"Remote checkpoint at {manifest.get('ckpt_dir')} is not marked ready.")

    files = manifest.get("files", [])
    total_gb = manifest.get("total_gb", 0)
    print(f"[sync] Remote checkpoint has {len(files)} files ({total_gb} GB). Destination: {dest_dir}", flush=True)

    for idx, entry in enumerate(files, start=1):
        rel = entry["relpath"]
        size = int(entry["size"])
        target = dest_dir / rel
        if target.is_file() and target.stat().st_size == size:
            print(f"[{idx}/{len(files)}] OK (cached): {rel} ({size} bytes)", flush=True)
        else:
            quoted_rel = "/".join(urllib.parse.quote(p) for p in rel.split("/"))
            file_url = f"{base_url}/weights/files/{quoted_rel}"
            print(f"[{idx}/{len(files)}] Downloading {rel} ({size / (1024**2):.2f} MB)...", flush=True)
            _download_file_chunked(file_url, token, target, size)

        if verify_hash:
            quoted_rel = "/".join(urllib.parse.quote(p) for p in rel.split("/"))
            info = _api_get_json(f"{base_url}/weights/sha256/{quoted_rel}", token)
            h = hashlib.sha256()
            with open(target, "rb") as fh:
                while True:
                    b = fh.read(4 * 1024 * 1024)
                    if not b:
                        break
                    h.update(b)
            local_digest = h.hexdigest()
            if local_digest != info["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on {rel}: {local_digest} != {info['sha256']}")
            print(f"  [verified] sha256={local_digest[:16]}...", flush=True)

    print("[sync] Wan2.2-TI2V-5B weights completely synchronized.", flush=True)


def sync_via_rsync(ssh_source: str, dest_dir: Path, ssh_port: int = 22) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    src = ssh_source.rstrip("/") + "/"
    dst = str(dest_dir).rstrip("/") + "/"
    cmd = ["rsync", "-avP", "--partial", "-e", f"ssh -p {ssh_port}", src, dst]
    print(f"[sync] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Wan2.2-TI2V-5B weights from cloud.mysrver.top without Hugging Face.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Control plane base URL (default: WAN_CONTROL_PLANE_URL)")
    parser.add_argument("--token", default=DEFAULT_TOKEN, help="Bearer token (default: WAN_API_TOKEN)")
    parser.add_argument("--dest", default=DEFAULT_DEST, help="Local Wan2.2-TI2V-5B checkpoint directory")
    parser.add_argument("--verify-hash", action="store_true", help="Verify SHA-256 hashes against remote mirror")
    parser.add_argument("--rsync-from", default="", help="Optional SSH rsync source e.g. dgopvzhj@cloud.mysrver.top:/home/dgopvzhj/Wan2.2/Wan2.2-TI2V-5B/")
    parser.add_argument("--ssh-port", type=int, default=22)
    args = parser.parse_args()

    dest_dir = Path(args.dest).resolve()
    if args.rsync_from:
        sync_via_rsync(args.rsync_from, dest_dir, args.ssh_port)
    else:
        if not args.token:
            print("WARNING: WAN_API_TOKEN / --token is empty; authenticated endpoints will reject requests.", file=sys.stderr)
        sync_via_https(args.url.rstrip("/"), args.token, dest_dir, verify_hash=args.verify_hash)


if __name__ == "__main__":
    main()
