"""Central DemureGram Billing & GPU Video Quota Guard for Wan2.2."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

BILLING_URL = os.environ.get("DEMURE_BILLING_URL", "https://billing.demuregram.com")


def check_wan22_quota(email: str, cost: int = 1, timeout: float = 2.0) -> dict[str, Any]:
    """Verify burst and monthly Wan2.2 video render quota against billing.demuregram.com."""
    payload = json.dumps(
        {
            "email": email.strip().lower(),
            "app": "media-studio",
            "metric": "wan22_video",
            "cost": cost,
            "enforceMonthlyQuota": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{BILLING_URL}/api/ratelimit/check",
        data=payload,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        try:
            data = json.loads(body)
        except Exception:
            data = {"allowed": False, "message": f"Video quota error (HTTP {exc.code})"}
        data["status"] = exc.code
        return data
    except Exception:
        return {"allowed": True, "status": 200}
