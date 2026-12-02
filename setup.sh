#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# setup.sh - One-Stop Setup Helper for Local Vulkan AI Studio (Linux)
# ==============================================================================
# Creates a local Python venv, installs requirements.txt, and downloads the
# public models into ./models/ using resumable IPv4 curl.
#
# Usage:
#   ./setup.sh                  # Create venv + download Kokoro, Depth & dlib models
#   ./setup.sh --all-models     # Also download FLUX.2-klein-4B + Qwen3-4B (~4.9 GB)
#   ./setup.sh --models-only    # Skip Python venv, only download models
# ==============================================================================

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
MODELS_DIR="${MODELS_DIR:-$REPO_DIR/models}"
SKIP_VENV=0
DOWNLOAD_FLUX=0

for arg in "$@"; do
  case "$arg" in
    --all-models) DOWNLOAD_FLUX=1 ;;
    --models-only) SKIP_VENV=1 ;;
    -h|--help)
      sed -n '3,14p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
  esac
done

mkdir -p "$MODELS_DIR/flux2-klein" "$MODELS_DIR/kokoro" "$MODELS_DIR/onnx_depth"
mkdir -p "$REPO_DIR/novel_images" "$REPO_DIR/comics" "$REPO_DIR/stories" "$REPO_DIR/static/projects"

if [[ "$SKIP_VENV" -eq 0 ]]; then
  echo "[1/3] Setting up Python virtual environment at $REPO_DIR/venv ..."
  if [[ ! -d "$REPO_DIR/venv" ]]; then
    python3 -m venv "$REPO_DIR/venv"
  fi
  "$REPO_DIR/venv/bin/pip" install --upgrade pip
  "$REPO_DIR/venv/bin/pip" install -r "$REPO_DIR/requirements.txt"
fi

dl() {
  local dest="$1"
  local url="$2"
  if [[ -f "$dest" ]]; then
    echo "  [skip] Already exists: $dest"
    return 0
  fi
  echo "  [get]  $dest"
  curl -4 -fL -C - --retry 5 --speed-limit 10000 --speed-time 25 -o "$dest" "$url"
}

echo "[2/3] Downloading lightweight ONNX & landmark models into $MODELS_DIR ..."

# Kokoro ONNX v1.0 (~310 MB) + voices (~27 MB)
dl "$MODELS_DIR/kokoro/kokoro-v1.0.onnx" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
dl "$MODELS_DIR/kokoro/voices-v1.0.bin" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

# Depth-Anything-V2-Small ONNX (~95 MB) for 2.5D Parallax
dl "$MODELS_DIR/onnx_depth/depth_anything_v2_small.onnx" "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"

# dlib 68-point face landmark predictor (~95 MB uncompressed) for Toon Lip-Sync & Blinking
if [[ ! -f "$MODELS_DIR/shape_predictor_68_face_landmarks.dat" ]]; then
  dl "$MODELS_DIR/shape_predictor_68_face_landmarks.dat.bz2" "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2"
  bunzip2 -f "$MODELS_DIR/shape_predictor_68_face_landmarks.dat.bz2"
else
  echo "  [skip] Already exists: $MODELS_DIR/shape_predictor_68_face_landmarks.dat"
fi

if [[ "$DOWNLOAD_FLUX" -eq 1 ]]; then
  echo "[3/3] Downloading FLUX.2-klein-4B + Qwen3-4B + Small-Decoder VAE (~4.9 GB)..."
  dl "$MODELS_DIR/flux2-klein/full_encoder_small_decoder.safetensors" "https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/resolve/main/full_encoder_small_decoder.safetensors"
  dl "$MODELS_DIR/flux2-klein/flux-2-klein-4b-Q4_0.gguf" "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_0.gguf"
  dl "$MODELS_DIR/flux2-klein/Qwen3-4B-Q4_K_M.gguf" "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
else
  echo "[3/3] Skipping 4.9 GB FLUX.2 download (run './setup.sh --all-models' when ready)."
fi

chmod +x "$REPO_DIR"/*.sh "$REPO_DIR"/*.py 2>/dev/null || true

echo ""
echo "Setup complete! Next steps:"
echo "  1. Compile Vulkan sd-cli/sd-server into ./sd-vulkan/bin/ (see README.md)"
echo "  2. Install Ollama and pull a script model: ollama pull llama3.2:3b"
echo "  3. Launch any studio app (see README.md or HOWITWORKS.md)"
