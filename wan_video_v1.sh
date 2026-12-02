#!/usr/bin/env bash
set -euo pipefail

# Wan2.1-T2V-1.3B Vulkan CLI Video Generator (v1)
# Uses AMD Radeon Vega 11 (Vulkan0) via stable-diffusion.cpp (-M vid_gen) + TAEHV fast video decoder
#
# Usage:
#   ./wan_video_v1.sh "your prompt here" [output.mp4] [extra sd-cli args...]
#
# Examples:
#   ./wan_video_v1.sh "a cyborg walks to a desk and points to the computer screen"
#   ./wan_video_v1.sh "a red fox running through snow" fox.mp4 -W 480 -H 320 --video-frames 25 --steps 15

SD_CLI="/home/jack/Desktop/CPP/sd-vulkan/bin/sd-cli"
MODEL_DIR="/home/jack/Desktop/REMOTE/files/models/wan21"

DIFFUSION="$MODEL_DIR/wan2.1_t2v_1.3b-q5_k_m.gguf"
T5XXL="$MODEL_DIR/umt5-xxl-encoder-Q3_K_M.gguf"
TAE="$MODEL_DIR/taew2_1.safetensors"

WIDTH="${WAN_WIDTH:-480}"
HEIGHT="${WAN_HEIGHT:-320}"
FRAMES="${WAN_FRAMES:-25}"
STEPS="${WAN_STEPS:-16}"
CFG="${WAN_CFG:-6.0}"
FPS="${WAN_FPS:-12}"
FLOW_SHIFT="${WAN_FLOW_SHIFT:-3.0}"
SEED="${WAN_SEED:--1}"
THREADS="${WAN_THREADS:-4}"
NEG_PROMPT="${WAN_NEG:-blurry, low quality, static, distorted hands, extra limbs, ugly, deformed, text, watermark, overexposed, flickering}"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  cat << 'EOF'
Wan2.1-T2V-1.3B Vulkan CLI Video Generator (v1)

Usage:
  ./wan_video_v1.sh "your prompt here" [output.mp4] [extra sd-cli args...]

Defaults (tuned for Radeon Vega 11 speed & VRAM):
  Size:   480x320   (override: WAN_WIDTH, WAN_HEIGHT)
  Frames: 25        (override: WAN_FRAMES; must be 4n+1, e.g. 17, 25, 33)
  Steps:  16        (override: WAN_STEPS)
  FPS:    12        (override: WAN_FPS)
  CFG:    6.0       (override: WAN_CFG)
EOF
  exit 0
fi

PROMPT="$1"
shift

if [[ $# -ge 1 && "$1" != -* ]]; then
  OUTPUT_MP4="$1"
  shift
else
  OUTPUT_MP4="/home/jack/Desktop/CPP/wan_video_$(date +%Y%m%d_%H%M%S).mp4"
fi

for f in "$DIFFUSION" "$T5XXL" "$TAE"; do
  if [[ ! -f "$f" ]]; then
    echo "Error: Missing model file: $f" >&2
    exit 1
  fi
done

if pgrep -f "sd-server|llama serve" >/dev/null 2>&1; then
  echo "Warning: sd-server or llama serve is currently running and may consume Vega 11 VRAM." >&2
  echo "         If generation hits Vulkan OOM, stop the other server first." >&2
fi

RAW_OUT="${OUTPUT_MP4%.mp4}.avi"
if [[ "$RAW_OUT" == "$OUTPUT_MP4" ]]; then
  RAW_OUT="${OUTPUT_MP4}.avi"
fi

echo "================================================================"
echo "  Wan2.1-T2V-1.3B Vulkan Video Generator (Radeon Vega 11)"
echo "  Prompt: $PROMPT"
echo "  Config: ${WIDTH}x${HEIGHT} | ${FRAMES} frames @ ${FPS}fps | ${STEPS} steps | CFG ${CFG}"
echo "  Output: $OUTPUT_MP4"
echo "================================================================"

START=$(date +%s)

"$SD_CLI" \
  -M vid_gen \
  --diffusion-model "$DIFFUSION" \
  --t5xxl "$T5XXL" \
  --tae "$TAE" \
  -p "$PROMPT" \
  -n "$NEG_PROMPT" \
  -W "$WIDTH" -H "$HEIGHT" \
  --video-frames "$FRAMES" \
  --fps "$FPS" \
  --steps "$STEPS" \
  --cfg-scale "$CFG" \
  --sampling-method euler \
  --flow-shift "$FLOW_SHIFT" \
  --seed "$SEED" \
  -t "$THREADS" \
  --offload-to-cpu \
  -v \
  -o "$RAW_OUT" \
  "$@"

if [[ -f "$RAW_OUT" ]] && command -v ffmpeg >/dev/null 2>&1; then
  echo "Encoding playable H.264 MP4 via ffmpeg..."
  ffmpeg -y -hide_banner -loglevel error \
    -i "$RAW_OUT" \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
    "$OUTPUT_MP4"
  echo "Saved MP4: $OUTPUT_MP4 ($(du -h "$OUTPUT_MP4" | cut -f1))"
  echo "Raw AVI kept at: $RAW_OUT"
else
  echo "Saved raw output: $RAW_OUT"
fi

END=$(date +%s)
echo "TOTAL_SECONDS=$((END - START))"
