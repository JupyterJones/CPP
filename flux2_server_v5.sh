#!/usr/bin/env bash
set -euo pipefail

# FLUX.2-klein-4B Vulkan Studio Stack (v5)
# - Runs Vulkan sd-server internally on 127.0.0.1:1235
# - Runs flux2_studio_v1.py Web UI + Auto-Save Proxy on http://127.0.0.1:1234
# - Auto-saves every image + metadata-*.json into /home/jack/Desktop/CPP/novel_images/

BASE_DIR="${BASE_DIR:-$(cd "$(dirname "$0")" && pwd)}"
SD_SERVER="${BASE_DIR}/sd-vulkan/bin/sd-server"
STUDIO_PY="${BASE_DIR}/flux2_studio_v1.py"
UI_HTML="${BASE_DIR}/flux2_ui_v4.html"
SAVE_DIR="${BASE_DIR}/novel_images"
if [[ -z "${MODEL_DIR:-}" ]]; then
  if [[ -d "${BASE_DIR}/models/flux2-klein" ]]; then
    MODEL_DIR="${BASE_DIR}/models/flux2-klein"
  else
    MODEL_DIR="/media/jack/OLD_HDD/home/jack/models/flux2-klein"
  fi
fi

STUDIO_HOST="${STUDIO_HOST:-127.0.0.1}"
STUDIO_PORT="${STUDIO_PORT:-1234}"
SD_INTERNAL_PORT="${SD_INTERNAL_PORT:-1235}"

if [[ ! -x "$SD_SERVER" ]]; then
  echo "Error: Vulkan sd-server binary not found at $SD_SERVER" >&2
  exit 1
fi

mkdir -p "$SAVE_DIR"

SD_PID=""
cleanup() {
  if [[ -n "${SD_PID}" ]] && kill -0 "${SD_PID}" 2>/dev/null; then
    echo ""
    echo "Stopping internal sd-server (PID ${SD_PID})..."
    kill "${SD_PID}" 2>/dev/null || true
    wait "${SD_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "================================================================"
echo "  FLUX.2-klein-4B Vulkan Studio v4 (Radeon Vega 11)"
echo "  Open in browser: http://${STUDIO_HOST}:${STUDIO_PORT}/"
echo "  Auto-save dir:   ${SAVE_DIR}/ (image-*.png + metadata-*.json)"
echo "  Internal engine: http://127.0.0.1:${SD_INTERNAL_PORT}"
echo "  Press Ctrl+C to stop both services."
echo "================================================================"

"$SD_SERVER" \
  --listen-ip 127.0.0.1 \
  --listen-port "$SD_INTERNAL_PORT" \
  --diffusion-model "$MODEL_DIR/flux-2-klein-4b-Q4_0.gguf" \
  --llm "$MODEL_DIR/Qwen3-4B-Q4_K_M.gguf" \
  --vae "$MODEL_DIR/full_encoder_small_decoder.safetensors" \
  --cfg-scale 1.0 \
  --steps 4 \
  -W 512 -H 512 \
  -t 4 \
  --offload-to-cpu \
  --color \
  "$@" &
SD_PID=$!

# Wait up to 30s for sd-server to listen
for _ in $(seq 1 60); do
  if ! kill -0 "$SD_PID" 2>/dev/null; then
    echo "Error: sd-server exited unexpectedly." >&2
    exit 1
  fi
  if curl -s -o /dev/null "http://127.0.0.1:${SD_INTERNAL_PORT}/sdcpp/v1/capabilities"; then
    break
  fi
  sleep 0.5
done

STUDIO_HOST="$STUDIO_HOST" \
STUDIO_PORT="$STUDIO_PORT" \
SD_UPSTREAM="http://127.0.0.1:${SD_INTERNAL_PORT}" \
UI_HTML="$UI_HTML" \
NOVEL_IMAGES_DIR="$SAVE_DIR" \
python3 "$STUDIO_PY"
