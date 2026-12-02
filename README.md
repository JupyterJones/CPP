# Local Vulkan AI Studio (FLUX.2-klein · Comic Video Studio · 2.5D Parallax · Toon Lip-Sync · Local LLM)

A **100% local, offline, privacy-first AI creative suite for Linux** powered by **Vulkan (`ggml-vulkan`)** and lightweight **ONNX** models — designed to run smoothly even on modest shared-memory hardware (tested on an **AMD Ryzen 5 3400G + integrated Radeon Vega 11** with 13 GB RAM and **no NVIDIA GPU**).

---

## Included Applications

1. **Automated Comic Book & Video Studio** (`orchestrator_v5.py`, `comic_book_v1.py`, `comic_to_mp4_v3.py`, `create_story_v2.py`) — Single-command pipeline from a `story.json` blueprint to bubble-free FLUX.2 art, crisp 1960s Pillow comic lettering + PDF, multi-gender Kokoro ONNX voice narration, 3D curled page turns, and dual YouTube (`720×1080`) + Facebook (`512×768`) MP4 exports.
2. **FLUX.2-klein-4B Vulkan Image Studio & CLI** (`flux2_server_v5.sh`, `flux2_studio_v1.py`, `flux2_ui_v4.html`, `flux2_gen_v1.sh`) — 4-step text-to-image and instruction-based image editing (`-r`) with a single-file offline browser Web UI and auto-save gallery (`novel_images/`).
3. **2.5D Depth Parallax + Live Effects** (`depth_parallax_v1.py`) — Turns any photo or FLUX.2 painting into a smooth `720×1080 @ 30fps` 3D-camera video using **Depth-Anything-V2-Small ONNX** (~1.3s depth map on CPU) with depth-occluded floating dust, rain, snow, embers, and volumetric light glow.
4. **2D Cel-Shaded Toon Lip-Sync Studio** (`render_toon_circle_v1.py`, `prepare_jack_semitoon_lipsync.py`) — Animates a semi-toon portrait from *any* spoken `.mp3`/`.wav` recording with crisp cel-shaded mouth visemes, foreground mustache preservation, natural eye blinks, head sway, and circular / greenscreen / alpha overlays.
5. **Prompt Enhancer & Kokoro ONNX Text → MP3 Web Studio** (`view_text2mp3.py`) — Local Flask web app (`:5004`) combining Ollama prompt enhancement, saved text browsing, and in-process 50-voice Kokoro ONNX MP3 synthesis.
6. **Local LM Studio (`Qwen3-4B`)** (`lm_studio_v1.sh`) — Vulkan `llama.cpp` Chat/Code Web UI + OpenAI-compatible `/v1` API (`:8080`) reusing the exact same `Qwen3-4B-Q4_K_M.gguf` file used by FLUX.2.
7. **Phone LAN Media Gallery** (`lan_gallery_v2.py`) — Zero-dependency Wi-Fi gallery (`:5000`) serving `novel_images/` with full HTTP `Range` MP4 scrubbing for Android & iOS.

> For deep architectural diagrams and port maps, see **[HOWITWORKS.md](./HOWITWORKS.md)**. For FLUX.2 editing & multi-reference tips, see **[FLUX.2-klein.md](./FLUX.2-klein.md)**.

---

## Measured Performance (AMD Ryzen 5 3400G · Integrated Radeon Vega 11 · 13 GB RAM)

| Workload | Pure CPU (4 threads) | Radeon Vega 11 (`Vulkan0`, `fp16`) | Speedup |
| :--- | :---: | :---: | :---: |
| **FLUX.2-klein-4B** (`512×512`, 4 steps, warm) | ~9 min 35 sec | **~68 sec** | **~8.5× faster** |
| **FLUX.2-klein-4B** (`384×384` draft, 4 steps, warm) | ~5 min | **~35–40 sec** | **~8× faster** |
| **Qwen3-4B Chat & Code** (`Q4_K_M`, 8K ctx) | ~3–4 tok/s | **~7.1 tok/s** | **~2× faster** |
| **Depth-Anything-V2-Small ONNX** (depth map) | **~1.35 sec** | — | Runs fast on CPU |
| **2D Toon Lip-Sync Circle** (300+ frames) | **~11 sec** | — | Runs fast on CPU |

*(On newer APUs, Intel Arc, or dedicated AMD/NVIDIA GPUs, FLUX.2 drops to ~5–25 seconds per image.)*

---

## System Requirements

- **OS:** Linux (tested on Ubuntu 24.04; works on any modern Linux distro with Vulkan drivers)
- **GPU:** Any Vulkan-capable GPU or iGPU (AMD Mesa RADV, Intel ANV, or NVIDIA). Falls back to CPU if none is present.
- **Memory:** 12–16 GB RAM recommended (~4.9 GB footprint for FLUX.2-klein; run **one heavy Vulkan studio at a time** on shared-memory iGPUs).
- **Disk Space:** ~5.5 GB total for all models (FLUX.2-klein + Qwen3-4B + Kokoro ONNX + Depth-Anything-V2 + dlib landmarks).

---

## Complete Installation Guide (From Scratch)

### Step 1 — System Packages & Vulkan Drivers (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake git curl bzip2 ffmpeg python3-venv python3-dev mesa-vulkan-drivers libvulkan-dev glslc spirv-headers
```

*(If `apt-get` stalls on IPv6 mirrors, add `-o Acquire::ForceIPv4=true` after `apt-get`.)*

### Step 2 — Run `./setup.sh` (Python Virtualenv + All Public Models)

This creates `./venv`, installs [requirements.txt](./requirements.txt), and downloads **Kokoro ONNX v1.0**, **Depth-Anything-V2-Small ONNX**, **dlib 68-point landmarks**, and **FLUX.2-klein-4B + Qwen3-4B + VAE** into `./models/`:

```bash
chmod +x setup.sh && ./setup.sh --all-models
```

*(Or run `./setup.sh` without `--all-models` to skip the 4.9 GB FLUX.2 download and only install the lightweight audio/parallax/lip-sync models first.)*

### Step 3 — Compile Vulkan `stable-diffusion.cpp` (`sd-cli` & `sd-server`)

```bash
git clone --recursive https://github.com/leejet/stable-diffusion.cpp.git /tmp/sd-cpp && cmake -S /tmp/sd-cpp -B /tmp/sd-cpp/build-vulkan -DCMAKE_BUILD_TYPE=Release -DSD_VULKAN=ON -DGGML_NATIVE=ON && cmake --build /tmp/sd-cpp/build-vulkan --config Release --target sd-cli sd-server -j4 && mkdir -p sd-vulkan/bin && cp /tmp/sd-cpp/build-vulkan/bin/sd-cli /tmp/sd-cpp/build-vulkan/bin/sd-server sd-vulkan/bin/
```

Verify your GPU is detected (`Vulkan0` should appear):

```bash
./sd-vulkan/bin/sd-cli --list-devices
```

### Step 4 — Install Ollama (Comic & Story Scriptwriter)

```bash
curl -fsSL https://ollama.com/install.sh | sh && ollama pull llama3.2:3b
```

### Step 5 — *(Optional)* Install `llama.cpp` (for Local LM Studio `:8080`)

Download a Vulkan release from [ggml-org/llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) (or build with `-DGGML_VULKAN=ON`), put `llama` on your `PATH` (or set `LLAMA_BIN=/path/to/llama`), and verify with `llama serve --list-devices`.

---

## Quick-Start Commands

> **Note for users who ran `./setup.sh`:** Run Python tools via `./venv/bin/python <script.py>` (or activate with `source venv/bin/activate`).

```bash
# 1. Automated Comic Book + Multi-Voice Video Pipeline (edit story.json or copy template.json):
python3 orchestrator_v5.py --prompt-file story.json

# 2. Launch FLUX.2-klein Image Studio Web UI (http://127.0.0.1:1234):
./flux2_server_v5.sh

# 3. Launch Phone LAN Media Gallery (http://<YOUR-PC-IP>:5000):
./lan_gallery_v2.py

# 4. Launch Prompt Enhancer & Kokoro Text -> MP3 Web Studio (http://127.0.0.1:5004):
./venv/bin/python view_text2mp3.py

# 5. Turn any image/painting into a 3D Depth Parallax HD video with floating dust:
./venv/bin/python depth_parallax_v1.py your_image.png -o parallax.mp4 --motion arc --fx dust --duration 6

# 6. Animate a semi-toon portrait from any recorded voice MP3/WAV:
./venv/bin/python render_toon_circle_v1.py --image portrait.png --audio your_voice.mp3 --size 512 --out toon_intro.mp4

# 7. Launch Local LM Studio Chat & Code (http://127.0.0.1:8080):
./lm_studio_v1.sh
```

---

## Customizing Model Locations (Environment Variables)

Every core script auto-detects `./models/` and `./venv/` inside the cloned repository, and also supports environment overrides if you store models on an external drive:

| Variable | Default Auto-Detected Path | Used By |
| :--- | :--- | :--- |
| `MODEL_DIR` | `./models/flux2-klein` | `flux2_server_v5.sh`, `flux2_gen_v1.sh`, `comic_book_v1.py` |
| `KOKORO_DIR` | `./models/kokoro` | `comic_to_mp4_v3.py`, `view_text2mp3.py` |
| `KOKORO_PYTHON` | `./venv/bin/python3` | `orchestrator_v5.py` |
| `DEPTH_MODEL` | `./models/onnx_depth/depth_anything_v2_small.onnx` | `depth_parallax_v1.py` |
| `DLIB_LANDMARKS` | `./models/shape_predictor_68_face_landmarks.dat` | `render_toon_circle_v1.py` |
| `LLAMA_BIN` | `llama` on `$PATH` | `lm_studio_v1.sh` |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | `orchestrator_v5.py`, `comic_book_v1.py`, `view_text2mp3.py` |

---

## Documentation Index

- **[HOWITWORKS.md](./HOWITWORKS.md)** — Full architecture diagrams, VRAM hand-off strategy, port map, and directory layout.
- **[FLUX.2-klein.md](./FLUX.2-klein.md)** — Complete FLUX.2-klein-4B feature guide, Kontext editing (`-r`), multi-reference composition, and CLI cookbook.
- **[INSTRUCTIONS.md](./INSTRUCTIONS.md)** — Day-to-day usage guide for FLUX.2 Image Studio and Local LM Studio.
- **[template.json](./template.json)** — Canonical story schema for `orchestrator_v5.py`.
