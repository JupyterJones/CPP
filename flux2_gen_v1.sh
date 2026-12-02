#!/usr/bin/env bash
set -euo pipefail

# FLUX.2-klein-4B Vulkan CLI Generator (v1)
# Usage:
#   ./flux2_gen_v1.sh "your prompt here" [output.png] [extra sd-cli args...]

BASE_DIR="${BASE_DIR:-$(cd "$(dirname "$0")" && pwd)}"
SD_CLI="${BASE_DIR}/sd-vulkan/bin/sd-cli"
if [[ -z "${MODEL_DIR:-}" ]]; then
  if [[ -d "${BASE_DIR}/models/flux2-klein" ]]; then
    MODEL_DIR="${BASE_DIR}/models/flux2-klein"
  else
    MODEL_DIR="/media/jack/OLD_HDD/home/jack/models/flux2-klein"
  fi
fi

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  cat << 'EOF'
FLUX.2-klein-4B Vulkan CLI Generator (v1)

Usage:
  ./flux2_gen_v1.sh "your prompt here" [output.png] [extra sd-cli args...]

Examples:
  ./flux2_gen_v1.sh "a cozy cabin in snowy woods at dusk, 35mm photo"
  ./flux2_gen_v1.sh "a cheeky cartoon fox detective" fox.png -W 512 -H 512 --seed 42
EOF
  exit 0
fi

PROMPT="$1"
shift

if [[ $# -ge 1 && "$1" != -* ]]; then
  OUTPUT="$1"
  shift
else
  OUTPUT="${BASE_DIR}/flux2_$(date +%Y%m%d_%H%M%S).png"
fi

echo "Generating with FLUX.2-klein-4B (Vulkan Radeon Vega 11)..."
echo "  Prompt: $PROMPT"
echo "  Output: $OUTPUT"

START=$(date +%s)
"$SD_CLI" \
  --diffusion-model "$MODEL_DIR/flux-2-klein-4b-Q4_0.gguf" \
  --llm "$MODEL_DIR/Qwen3-4B-Q4_K_M.gguf" \
  --vae "$MODEL_DIR/full_encoder_small_decoder.safetensors" \
  -p "$PROMPT" \
  --cfg-scale 1.0 \
  --steps 4 \
  -W 512 -H 512 \
  -t 4 \
  --offload-to-cpu \
  -o "$OUTPUT" \
  "$@"
END=$(date +%s)

echo "Done in $((END - START))s -> $OUTPUT"
