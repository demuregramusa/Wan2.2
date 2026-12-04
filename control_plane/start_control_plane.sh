#!/usr/bin/env bash
set -euo pipefail

# Lightweight launcher / keepalive for ~/Wan2.2/control_plane/server.py
# Runs inside the existing ~/Wan2.2/venv (Python 3.11 + aiohttp) with < 100 MB RAM.
# Never invokes generate.py or loads torch/model weights on cloud.mysrver.top.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WAN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PY="${WAN_DIR}/venv/bin/python"
LOG_DIR="${SCRIPT_DIR}/logs"
PID_FILE="${SCRIPT_DIR}/control_plane.pid"
ENV_FILE="${SCRIPT_DIR}/.env"

mkdir -p "${LOG_DIR}"

if [[ -f "${HOME}/apps/platform/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${HOME}/apps/platform/.env"
  set +a
fi

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ENV_FILE}"
  set +a
fi

export WAN_CONTROL_HOST="${WAN_CONTROL_HOST:-127.0.0.1}"
export WAN_CONTROL_PORT="${WAN_CONTROL_PORT:-8790}"
export WAN_CKPT_DIR="${WAN_CKPT_DIR:-${WAN_DIR}/Wan2.2-TI2V-5B}"
export PYTHONUNBUFFERED=1

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
    if curl -sf --max-time 2 "http://${WAN_CONTROL_HOST}:${WAN_CONTROL_PORT}/health" >/dev/null 2>&1; then
      exit 0
    fi
    kill "${OLD_PID}" 2>/dev/null || true
    sleep 1
  fi
fi

cd "${WAN_DIR}"
nohup "${VENV_PY}" "${SCRIPT_DIR}/server.py" > "${LOG_DIR}/control_plane.log" 2>&1 < /dev/null &
NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"

for _ in $(seq 1 15); do
  if curl -sf --max-time 2 "http://${WAN_CONTROL_HOST}:${WAN_CONTROL_PORT}/health" >/dev/null 2>&1; then
    echo "wan2.2-control-plane started (pid=${NEW_PID}) on http://${WAN_CONTROL_HOST}:${WAN_CONTROL_PORT}"
    exit 0
  fi
  sleep 0.5
done

echo "WARNING: control plane started (pid=${NEW_PID}) but health check did not answer within 7.5s. Check ${LOG_DIR}/control_plane.log" >&2
exit 1
