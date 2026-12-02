# How It Works — `/home/jack/Desktop/CPP` Local AI Studio Architecture

This document explains the architecture of every local AI application inside `/home/jack/Desktop/CPP`, how the components communicate, how GPU/RAM memory is orchestrated on the AMD Radeon Vega 11, and where every model and output lives.

---

## 1. Platform & Hardware Foundation

Every app in this workspace is engineered for **100% local, offline execution** on a shared-memory APU:

| Layer | Specification / Location |
| :--- | :--- |
| **CPU / GPU** | AMD Ryzen 5 3400G + integrated **Radeon Vega 11** (`RADV` / Vulkan0) |
| **Memory Budget** | ~13–16 GB system RAM (~9 GB shared Vulkan memory pool) |
| **Python Runtime** | System `python3` (stdlib servers/orchestration) + `/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python` (Kokoro ONNX, F5-TTS, Whisper, Wav2Lip, OpenCV, `dlib`, `librosa`) |
| **C++ Engines** | `sd-vulkan/bin/{sd-cli,sd-server}` (Vulkan `stable-diffusion.cpp`), `bin/llama-cli` (standalone `llama.cpp`), `/home/jack/.llama-app/llama` (Vulkan `llama serve`) |
| **External Model Storage** | FLUX.2-klein & Qwen3-4B on `/media/jack/OLD_HDD/home/jack/models/flux2-klein` · Hugging Face / F5-TTS / Wav2Lip cache on `/media/jack/9930-14E1/huggingface_cache` · Wan2.1 video models on `/home/jack/Desktop/REMOTE/files/models/wan21` · Ollama GGUFs in `/home/jack/.ollama/models/blobs` |

### Core Design Rule: Sequential VRAM Hand-Off
Because the Radeon Vega 11 shares a ~9 GB Vulkan pool with system RAM, **heavy GPU engines never run simultaneously**. Automated pipelines (like `orchestrator_v5.py` and `llama_story_v1.py`) follow a strict lifecycle:
1. Run the LLM scriptwriter first (either on CPU or Ollama), then explicitly **unload the LLM** (`keep_alive: 0`).
2. Start or reuse the Vulkan `sd-server` to paint all images while weights stay warm in RAM.
3. Shut down `sd-server` (if temporary), then run CPU/ONNX audio synthesis (Kokoro / F5-TTS) and FFmpeg video assembly.

---

## 2. Port & Service Map

| Port | Service / Script | Bind | Protocol & Role |
| :---: | :--- | :---: | :--- |
| **11434** | Ollama (`ollama serve`) | `127.0.0.1` | Local LLM API used by `orchestrator_v5.py`, `comic_book_v1.py`, `llama_story_v1.py`, `voice_chat_v4.py` |
| **8080** | Local LM Studio (`lm_studio_v1.sh`) | `127.0.0.1` | Built-in `llama.cpp` Chat/Code Web UI + OpenAI-compatible `/v1` API |
| **1234** | FLUX.2 Studio Proxy (`flux2_studio_v1.py`) | `127.0.0.1` | Serves `flux2_ui_v4.html`, auto-saves to `novel_images/`, proxies generation requests to `:1235` |
| **1235** | Internal Vulkan `sd-server` (via `flux2_server_v5.sh`) | `127.0.0.1` | Raw Vulkan FLUX.2-klein-4B inference backend (never needs direct browser access) |
| **5000** | Phone LAN Gallery (`lan_gallery_v2.py`) | `0.0.0.0` | Mobile web gallery for `novel_images/` with HTTP `Range` video streaming |

---

## 3. App Architectures

### App 1: Automated Comic Book & Video Studio
**Files:** `create_story_v2.py` · `template.json` · `story.json` · `orchestrator_v5.py` · `comic_book_v1.py` · `comic_to_mp4_v3.py` · `record.js`

This is the flagship prompt-to-video comic pipeline. It wraps modular, standalone scripts into a single command (`python3 orchestrator_v5.py --prompt-file story.json`) while keeping every stage resumable and editable.

```mermaid
flowchart TD
    A["Idea / Prompt"] -->|"Optional: create_story_v2.py<br/>(bin/llama-cli --json-schema)"| B["story.json<br/>(prompt, title, style, beats, voices)"]
    B --> C["orchestrator_v5.py"]

    subgraph S1["Stage 1: Script, Clean Art & Typesetting"]
        C -->|"1A. Streaming page-by-page<br/>+ 3x JSON retry + bubble-word sanitizer"| D["Ollama (:11434)<br/>Writes comic_script.json<br/>then unloads VRAM"]
        D -->|"1B. comic_book_v1.py --from-json"| E["Vulkan sd-server (FLUX.2-klein-4B)<br/>Paints bubble-free raw_cover & raw_pXX_panelXX.png"]
        E --> F["Pillow 1960s Typesetter<br/>Aged newsprint, ink frames, yellow captions,<br/>crisp speech bubbles, comic_book.pdf"]
    end

    subgraph S2["Stage 2: Multi-Voice Animated Video"]
        F -->|"comic_to_mp4_v3.py<br/>(Kokoro venv)"| G["VoiceCaster (Kokoro ONNX)<br/>Narrator, Female, Male, Elder, Alien+FX"]
        G --> H["3D Curled Page-Turn & Panel Glide Renderer<br/>Exports YouTube 720x1080 + Facebook 512x768 MP4"]
    end

    subgraph S3["Stage 3: Publish & Ledger"]
        H --> I["novel_images/<br/>Unique MP4s + metadata-*.json<br/>(Ready on Phone LAN :5000)"]
        H --> J["record.js<br/>Auto-increments Issue # & logs all outputs"]
    end
```

#### Key Architectural Decisions
- **Schema-Guided Story Creation (`create_story_v2.py`):** Uses standalone `bin/llama-cli` with native `--json-schema` grammar enforcement so any local GGUF model outputs a guaranteed valid `story.json` matching `template.json`.
- **Bubble-Free Art Separation:** Diffusion models garble text and draw random speech bubbles when prompts contain words like *"comic book"*, *"speech bubble"*, or *"panel border"*. `orchestrator_v5.py` solves this with two layers:
  1. Built-in `STYLE_PRESETS` (`vintage60s`, `cartoon`, `noir`, `cinematic`) describe pure illustration mediums with zero comic-layout trigger words.
  2. `ART_TRIGGER_RE` sanitizes every generated panel `image_prompt` before FLUX.2 sees it.
  3. **Pillow** in `comic_book_v1.py` draws the only ink borders, yellow narration boxes, and speech bubbles with 100% crisp English text.
- **Instant Re-Lettering:** Because raw panel PNGs and `comic_script.json` are preserved inside `comics/<timestamp>_<slug>/`, you can edit any dialogue typo and re-typeset all pages in ~1 second via `./comic_book_v1.py --reletter <comic_script.json>`.
- **Multi-Gender Voice Casting (`comic_to_mp4_v3.py`):** Inspects speaker names, pronouns, and optional per-line `"voice"` overrides to consistently cast Kokoro ONNX voices across all pages (`bm_george` narrator, `af_bella`/`af_heart`/`af_sarah`/`bf_emma` female, `am_michael`/`am_eric`/`am_liam`/`bm_daniel` male, `am_adam` elder, `am_fenrir` + sci-fi audio filter for aliens/robots).
- **Issue Tracking (`record.js`):** When `"issue": null` in `story.json`, `orchestrator_v5.py` reads `record.js`, assigns the next sequential issue number, and appends a structured JS record of all generated artifacts.

---

### App 2: FLUX.2-klein Vulkan Image Studio & CLI
**Files:** `flux2_server_v5.sh` · `flux2_studio_v1.py` · `flux2_ui_v4.html` · `flux2_gen_v1.sh`

Provides an offline browser studio for interactive text-to-image generation and instruction-based image editing, plus a one-line CLI tool.

```mermaid
flowchart LR
    U["Browser<br/>http://127.0.0.1:1234"] <-->|"HTML UI + /api/gallery<br/>+ /novel_images/*"| P["flux2_studio_v1.py<br/>(Python ThreadingHTTPServer :1234)"]
    P <-->|"Proxies /sdcpp/*, /v1/*, /sdapi/*"| S["sd-vulkan/bin/sd-server<br/>(Internal :1235, Radeon Vega 11)"]
    P -->|"Auto-saves image-*.png<br/>+ metadata-*.json"| N["novel_images/"]
    M["OLD_HDD Models<br/>flux-2-klein-4b-Q4_0.gguf<br/>Qwen3-4B-Q4_K_M.gguf<br/>VAE safetensors"] --> S
```

- **Launcher (`flux2_server_v5.sh`):** Spawns Vulkan `sd-server` internally on `127.0.0.1:1235` with `--offload-to-cpu` (keeps peak VRAM within Vega 11's limit), polls `/sdcpp/v1/capabilities` until ready, then launches `flux2_studio_v1.py` on `:1234`. A `trap` guarantees `Ctrl+C` cleanly stops both processes.
- **Auto-Save Proxy (`flux2_studio_v1.py`):** Intercepts image responses from `sd-server`, writes thread-safe sequentially numbered `image-YYYYMMDD_HHMMSS_NNN.png` and `metadata-YYYYMMDD_HHMMSS_NNN.json` (recording exact prompt, concrete seed, dimensions, steps, CFG, and timing) into `novel_images/`, and serves the live Saved Gallery back to `flux2_ui_v4.html`.
- **Standalone CLI (`flux2_gen_v1.sh`):** Calls `sd-vulkan/bin/sd-cli` directly for one-off terminal generations without starting the web stack.

---

### App 3: Phone LAN Media Gallery
**Files:** `lan_gallery_v2.py`

A zero-dependency mobile gallery server that exposes `/home/jack/Desktop/CPP/novel_images/` over local Wi-Fi on port `5000`.

- **Shared Output Hub:** Both `flux2_studio_v1.py`, `comic_book_v1.py`, and `orchestrator_v5.py` publish into `novel_images/`, so every image, comic page, and rendered YouTube/Facebook MP4 appears automatically on your phone.
- **HTTP Byte-Range Streaming (`206 Partial Content`):** Implements full `Range` header handling so Android and iOS browsers can seek/scrub MP4 videos smoothly and download them in one tap.

---

### App 4: Local LM Studio
**Files:** `lm_studio_v1.sh` · `Local_LM_Studio.desktop` · `bin/llama-cli`

Runs local LLMs directly on Vulkan via `llama.cpp` without Docker or cloud dependencies.

- **Server Mode (`lm_studio_v1.sh`):** Launches `/home/jack/.llama-app/llama serve` with `-ngl 99 -fa on --webui` on `http://127.0.0.1:8080`, defaulting to `Qwen3-4B-Q4_K_M.gguf` on `OLD_HDD`. Exposes both a browser Chat/Code UI and an OpenAI-compatible `/v1` endpoint.
- **Model Picker (`--pick`):** Scans `/media/jack/OLD_HDD/home/jack/models` and `/home/jack/Desktop/CPP` for `.gguf` LLMs (filtering out diffusion weights like `*flux*` / `*z_image*`).
- **Desktop Shortcut (`Local_LM_Studio.desktop`):** Double-clickable Ubuntu launcher bound to `/home/jack/Desktop/CPP/lm_studio_v1.sh`.

---

### App 5: Ken Burns Story Video Maker & Wan2.1 AI Video Generator
**Files:** `llama_story_v1.py` · `wan_video_v1.sh`

Two complementary video generators for non-comic storytelling and native AI motion:

1. **Narrated Story Video (`llama_story_v1.py`):**
   - **Flow:** Prompt → Ollama (`qwen3:4b`) scene script (`story.json`) → Vulkan FLUX.2-klein-4B scene art (`scene_XX.png`) → **F5-TTS** zero-shot narration cloned from `jack_voice_reference.wav` (`scene_XX.mp3` + `story_full.mp3`) → **FFmpeg** smooth Ken Burns zoom/pan + crossfades + `story.srt` (optional `--burnsub`) → `stories/<timestamp>_<slug>/story_final.mp4`.
2. **Native Text-to-Video (`wan_video_v1.sh`):**
   - **Flow:** Calls `sd-vulkan/bin/sd-cli -M vid_gen` using `wan2.1_t2v_1.3b-q5_k_m.gguf` + `umt5-xxl-encoder-Q3_K_M.gguf` + `taew2_1.safetensors` (fast TAEHV decoder) stored on `/home/jack/Desktop/REMOTE/files/models/wan21`. Tuned for Vega 11 defaults (`480×320`, `25` frames, `16` steps, `12` fps).

---

### App 6: Voice Chat, Voice Cloning & Neural Lip-Sync Studio
**Files:** `voice_chat_v4.py` · `record_reference_voice.py` · `clone_jack_speak.py` · `prepare_jack_video_lipsync.py` · `prepare_jack_orange_lipsync.py` · `render_circle_preview.py` · `make_jack_circle_video.py` · `generate_dialogue_video.py` · `generate_how_it_works_audio.py` · `master_voice_balance.py`

A modular speech and talking-head production suite running inside the `Kokoro-TTS-Pause` Python virtual environment:

```mermaid
flowchart LR
    subgraph Voice["Voice Loop & Cloning"]
        MIC["Microphone"] -->|"sounddevice"| W["Whisper STT<br/>(base.en.pt)"]
        W --> LLM["Local LLM<br/>(Ollama / llama.cpp)"]
        LLM --> K["Kokoro ONNX<br/>(Esperanza, ~0.2s)"]
        REF["jack_voice_reference.wav<br/>(record_reference_voice.py)"] --> F5["F5-TTS Flow Matching<br/>(Jack Cloned Voice)"]
    end

    subgraph Video["Neural Lip-Sync Pipeline"]
        F5 --> MEL["16kHz Mel Spectrogram<br/>(librosa)"]
        VID["Tracked Base Video<br/>(newjack_cropped.mp4 +<br/>*_lipsync_data.json via dlib)"] --> W2L["Wav2Lip ONNX<br/>(+ optional GFPGAN 1.4)"]
        MEL --> W2L
        W2L --> COMP["Feathered Lip-Only Composite<br/>(Preserves sharp beard/skin)<br/>Streamed to FFmpeg (<200MB RAM)"]
    end
```

- **Interactive Voice Chat (`voice_chat_v4.py`):** Records your real mic turns, transcribes with Whisper, queries the local LLM with streaming console output, speaks back via Kokoro ONNX, saves structured `dialogue.json` + individual turn MP3s + stitched `full_conversation.mp3`, and supports `--json-to-audio` (reusing real mic recordings or filling edited/typed lines with Jack's F5-TTS cloned voice).
- **Non-Destructive Voice Reference (`record_reference_voice.py`):** Records clean reference clips into `voice_references/` with timestamped filenames and JSON volume/duration metadata, never overwriting prior takes.
- **Circular Talking-Head Intro (`make_jack_circle_video.py` → `render_circle_preview.py`):** Synthesizes text in Jack's cloned voice (with broadcast EQ/compression filter chain), drives Wav2Lip ONNX (with optional `--gfpgan` face restoration) over pre-tracked `newjack_cropped.mp4` + `newjack_lipsync_data.json`, and outputs a 250×250 feathered circular video ready for overlays.
- **Dual-Avatar Dialogue Renderer (`generate_dialogue_video.py`):** Renders 512×768 side-by-side Jack + Esperanza dialogue videos with Wav2Lip ONNX lip-only compositing, audio-reactive visualizer bars, and time-aligned subtitles streamed in 64-frame chunks directly into FFmpeg so RAM stays under ~200 MB.

---

### App 7: Searchable SQLite Knowledge Base
**Files:** `init_searchable_db.py` · `search_db.py` · `speech_environment.db`

Provides instant offline full-text search across project documentation, dialogue scripts, and hardware configuration notes.

- **Schema:** Three relational tables (`documents`, `dialogue_turns`, `system_configs`) paired with two **SQLite FTS5** virtual tables (`documents_fts`, `dialogue_fts`) using the `porter unicode61` stemmer and automatic `AFTER INSERT` triggers.
- **Querying (`search_db.py`):** Runs BM25-ranked full-text queries with highlighted context snippets (`>>> match <<<`) and automatic `OR` fallback for multi-word searches.

---

## 4. Workspace Directory Layout

```text
/home/jack/Desktop/CPP/
├── orchestrator_v5.py            # End-to-end comic + multi-voice video + publish pipeline
├── create_story_v2.py            # Interactive story.json builder (standalone bin/llama-cli)
├── template.json / story.json    # Canonical story schema & active story configuration
├── comic_book_v1.py              # FLUX.2 panel art + 1960s Pillow comic typesetter + PDF
├── comic_to_mp4_v3.py            # Multi-gender Kokoro narration + 3D page-turn MP4 maker
├── record.js                     # Auto-maintained ledger of all published comic issues
│
├── flux2_server_v5.sh            # Launches FLUX.2 Image Studio (:1234 proxy + :1235 sd-server)
├── flux2_studio_v1.py            # Auto-save proxy & gallery backend for FLUX.2 Studio
├── flux2_ui_v4.html              # Single-file offline Web UI for FLUX.2 Studio
├── flux2_gen_v1.sh               # One-shot CLI FLUX.2 image generator
├── lan_gallery_v2.py             # Phone LAN image & MP4 Range-streaming gallery (:5000)
│
├── lm_studio_v1.sh               # Vulkan Local LM Studio launcher (:8080)
├── Local_LM_Studio.desktop       # Clickable desktop launcher for Local LM Studio
├── llama_story_v1.py             # Automated Ken Burns narrated story video generator
├── wan_video_v1.sh               # Wan2.1-T2V-1.3B Vulkan text-to-video CLI
│
├── voice_chat_v4.py              # Whisper + LLM + Kokoro + F5-TTS voice chat
├── record_reference_voice.py     # Non-destructive voice blueprint recorder
├── clone_jack_speak.py           # Direct F5-TTS voice cloning CLI
├── make_jack_circle_video.py     # Text -> cloned voice -> 250x250 lip-sync circle video
├── render_circle_preview.py      # Wav2Lip ONNX (+ optional GFPGAN) circle renderer
├── generate_dialogue_video.py    # 512x768 dual-avatar lip-sync dialogue renderer
├── init_searchable_db.py         # Builds & indexes speech_environment.db (SQLite FTS5)
├── search_db.py                  # BM25 full-text search CLI for speech_environment.db
│
├── bin/                          # Standalone llama-cli & ggml/llama shared libraries
├── sd-vulkan/bin/                # Compiled Vulkan sd-cli & sd-server binaries
├── novel_images/                 # Shared gallery output (images, videos, metadata-*.json)
├── comics/                       # Per-issue comic working folders (raw art, script, PDF, MP4)
├── stories/                      # Per-story Ken Burns video working folders
├── voice_references/             # Archived voice cloning reference recordings
└── versions/                     # Preserved milestone archives & reference assets
```

---

## 5. Quick Command Cheat Sheet

```bash
# 1. Create a new story.json interactively (uses standalone llama.cpp):
./create_story_v2.py

# 2. Run the full automated comic + video + phone-publish pipeline:
python3 orchestrator_v5.py --prompt-file story.json

# 3. Start the Phone LAN Gallery (browse from phone at http://<PC-IP>:5000):
./lan_gallery_v2.py

# 4. Start FLUX.2 Image Studio (http://127.0.0.1:1234):
./flux2_server_v5.sh

# 5. Start Local LM Studio Chat & Code (http://127.0.0.1:8080):
./lm_studio_v1.sh

# 6. Generate a short Wan2.1 AI video clip:
./wan_video_v1.sh "a red fox running through snow"

# 7. Create a circular talking-head intro video of Jack:
./make_jack_circle_video.py "Welcome back to another comic adventure!"

# 8. Search the local knowledge base:
./search_db.py "Ollama vs llama"
```
