#!/usr/bin/env bash
set -euo pipefail

# Local LM Studio (v1) — Built-in Vulkan Launcher + Chat/Code Web UI
# Powered by llama.cpp (Vulkan0: AMD Radeon Vega 11) + Qwen3-4B-Q4_K_M.gguf
#
# Usage:
#   ./lm_studio_v1.sh                        # Launch default Qwen3-4B & open browser
#   ./lm_studio_v1.sh /path/to/model.gguf    # Launch a specific GGUF model
#   ./lm_studio_v1.sh --pick                 # Interactive GGUF model picker
#   ./lm_studio_v1.sh --no-browser           # Start server without opening browser

BASE_DIR="${BASE_DIR:-$(cd "$(dirname "$0")" && pwd)}"
LLAMA_BIN="${LLAMA_BIN:-$(command -v llama 2>/dev/null || echo "/home/jack/.llama-app/llama")}"
if [[ -n "${DEFAULT_MODEL:-}" ]]; then
  :
elif [[ -f "${BASE_DIR}/models/flux2-klein/Qwen3-4B-Q4_K_M.gguf" ]]; then
  DEFAULT_MODEL="${BASE_DIR}/models/flux2-klein/Qwen3-4B-Q4_K_M.gguf"
else
  DEFAULT_MODEL="/media/jack/OLD_HDD/home/jack/models/flux2-klein/Qwen3-4B-Q4_K_M.gguf"
fi
HOST="${LM_HOST:-127.0.0.1}"
PORT="${LM_PORT:-8080}"
CTX_SIZE="${LM_CTX:-8192}"
THREADS="${LM_THREADS:-4}"
GPU_LAYERS="${LM_NGL:-99}"

MODEL="$DEFAULT_MODEL"
OPEN_BROWSER=1
PICK_MODE=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      sed -n '3,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    --pick)
      PICK_MODE=1
      shift
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --ctx)
      CTX_SIZE="$2"
      shift 2
      ;;
    *)
      if [[ -f "$1" && "$1" == *.gguf ]]; then
        MODEL="$1"
        shift
      else
        EXTRA_ARGS+=("$1")
        shift
      fi
      ;;
  esac
done

if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "Error: llama binary not found at $LLAMA_BIN" >&2
  exit 1
fi

if [[ "$PICK_MODE" -eq 1 ]]; then
  echo "Scanning for local .gguf LLM models..."
  mapfile -t MODELS < <(find "${BASE_DIR}/models" /media/jack/OLD_HDD/home/jack/models "${BASE_DIR}" -maxdepth 4 -type f -name "*.gguf" ! -iname "*flux*" ! -iname "*z_image*" 2>/dev/null | sort -u)
  if [[ ${#MODELS[@]} -eq 0 ]]; then
    echo "No GGUF models found." >&2
    exit 1
  fi
  for i in "${!MODELS[@]}"; do
    sz=$(du -h "${MODELS[$i]}" | cut -f1)
    printf "  [%d] %s (%s)\n" "$((i+1))" "${MODELS[$i]}" "$sz"
  done
  read -r -p "Select model [1]: " choice
  choice="${choice:-1}"
  idx=$((choice - 1))
  if [[ $idx -lt 0 || $idx -ge ${#MODELS[@]} ]]; then
    echo "Invalid selection." >&2
    exit 1
  fi
  MODEL="${MODELS[$idx]}"
fi

if [[ ! -f "$MODEL" ]]; then
  echo "Error: Model file not found: $MODEL" >&2
  exit 1
fi

ALIAS="$(basename "$MODEL" .gguf)"
URL="http://${HOST}:${PORT}"

echo "================================================================"
echo "  Local LM Studio v1 (Radeon Vega 11 · Vulkan)"
echo "  Model:   ${ALIAS}"
echo "  File:    ${MODEL}"
echo "  Web UI:  ${URL}"
echo "  API:     ${URL}/v1  (OpenAI-compatible)"
echo "  Config:  ctx=${CTX_SIZE} | gpu_layers=${GPU_LAYERS} | threads=${THREADS}"
echo "  Press Ctrl+C to stop."
echo "================================================================"

if [[ "$OPEN_BROWSER" -eq 1 ]] && command -v xdg-open >/dev/null 2>&1; then
  (
    for _ in $(seq 1 60); do
      if curl -s -o /dev/null "${URL}/health" 2>/dev/null; then
        xdg-open "$URL" >/dev/null 2>&1 &
        break
      fi
      sleep 0.5
    done
  ) &
fi

exec "$LLAMA_BIN" serve \
  -m "$MODEL" \
  -a "$ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  -c "$CTX_SIZE" \
  -ngl "$GPU_LAYERS" \
  -t "$THREADS" \
  -fa on \
  --webui \
  "${EXTRA_ARGS[@]}"
