# FRANKENSTEIN STACK — Required Files & Models Inventory (`REQUIRED_FILES.md`)

A complete, phase-by-phase blueprint of **every script, database, asset, external AI model, Python environment, system tool, and credential file** required to research, create, render, review, and publish issues of **FRANKENSTEIN STACK**.

> **Nothing was altered or deleted to create this document.** Use the **Housekeeping Cheat Sheet** at the bottom when backing up non-required experimental files so your core pipeline stays 100% intact.

---

## Bird’s-Eye Production Flow (7 Phases)

```text
[Phase 1: Research & News Intel]
   RSS_FEEDS/feeds.json -> rss_fetcher_v3.py -> rss_feeds.db <-> rss_viewer_app_v4.py (:5002)
         |
         v  (unused human-edited briefs)
[Phase 2: Continuity & Scripting]
   premis.txt + AI_series.db (AI_series_db.py) -> comics/<issue>/comic_script.json
         |
         v
[Phase 3: Art Generation, Face-Aware Lettering & PDF]
   comic_book_v2.py -> sd-vulkan/bin/sd-server + FLUX.2-klein models (OLD_HDD) + OpenCV + Fonts
         |
         v  (comic_cover.png + comic_page_01..05.png + PDF)
[Phase 4: Full-Screen Quantum AI Extro ("THE OVERSEER")]
   overseer_outro_v2.py + assets/overseer_screen_master.png + DejaVuSansMono -> comic_outro.png
         |
         v
[Phase 5: 2.5D Living Parallax Cover & 6-Voice Motion Comic]
   comic_to_mp4_v8.py + depth_parallax_v2.py + Depth-Anything-V2 ONNX (9930-14E1)
                      + Kokoro ONNX & voices (Kokoro-TTS-Pause) + ffmpeg
         |
         v  (comic_movie.mp4, comic_movie_fb_512x768.mp4, parallax_cover.mp4, .srt, .mp3)
[Phase 6: Local Review & Phone LAN Gallery]
   lan_gallery_v2.py (:5000) + novel_images/ + record.js + AI_series.db + rss_feeds.db
         |
         v  (Jack approves locally -> "PUBLISH")
[Phase 7: Static Website, US VPS Pacific Relay & Discord Bot]
   frankenstein-stack/build_site_v3.py -> deploy_via_vps_v3.py -> US VPS (<YOUR_VPS_IP>)
                      -> flaskarchitect.com/frankenstein-stack/ + frankenstein-stack.com
                      -> Discord Bot (Frankenstein-Stack#9025)
```

---

## Phase 1 — Research, Live RSS Intel & Human Brief Curation

**Location:** `/home/jack/Desktop/CPP/RSS_FEEDS/`

| File / Folder | Status | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/CPP/RSS_FEEDS/feeds.json` | **REQUIRED** | Master list of the 7 cybersecurity & AI news RSS/Atom feeds (The Hacker News, BleepingComputer, Krebs on Security, Dark Reading, Schneier on Security, Ars Technica Tech & AI, Hacker News YC). |
| `/home/jack/Desktop/CPP/RSS_FEEDS/rss_fetcher_v3.py` | **REQUIRED** | Pure-Python RSS 2.0 & Atom fetcher/archiver imported by the web studio. Handles `ETag`/`Last-Modified` (`304`), zero-duplicate storage, full untruncated `<content:encoded>` summaries, SQLite FTS5 search, `human_briefs` CRUD, and `used_in_issue` locking. |
| `/home/jack/Desktop/CPP/RSS_FEEDS/rss_viewer_app_v4.py` | **REQUIRED** | Live Flask web studio running on `http://127.0.0.1:5002/` (`http://<LAN_IP>:5002/`). Runs 12-hour auto-sync + manual `Check On Demand`, View/Edit brief modal, pulsing red `● USED IN ISSUE #NN` badges, `Hide Used` filter, and optional save to `AI_series.db`. |
| `/home/jack/Desktop/CPP/RSS_FEEDS/rss_feeds.db` | **CRITICAL DATA** | SQLite + FTS5 database storing all fetched articles, full search index, Jack’s edited `human_briefs`, and which issue number consumed each brief (`used_in_issue`). **Back up regularly; never delete.** |
| `/home/jack/Desktop/CPP/RSS_FEEDS/human_briefs.json` | **AUTO-SYNCED BACKUP** | Clean JSON export of Jack’s curated human briefs written automatically alongside `rss_feeds.db`. |
| `/home/jack/Desktop/CPP/RSS_FEEDS/latest.json` | **AUTO-GENERATED** | Snapshot of latest fetched feed items regenerated on each sync. |
| `/home/jack/Desktop/CPP/RSS_FEEDS/versions/` | **ARCHIVE** | Archived milestone versions (`v1`–`v3`). Safe to keep for rollback history. |

---

## Phase 2 — Series Continuity, Story Bible & Issue Scripting

**Location:** `/home/jack/Desktop/CPP/`

| File | Status | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/CPP/premis.txt` | **READ-ONLY BASELINE** | Original founding premise and creative North Star of **FRANKENSTEIN STACK** (*"Alien as an adjective, not a noun"*). Keep read-only. |
| `/home/jack/Desktop/CPP/AI_series_db.py` | **REQUIRED** | Python module & CLI managing the SQLite + FTS5 continuity database (`SeriesDB`). Imported by `rss_viewer_app_v4.py` and used during scripting/bookkeeping to record episodes, cast, locations, continuity events, and export `AI_story.json`. |
| `/home/jack/Desktop/CPP/AI_series.db` | **CRITICAL DATA** | Master continuity SQLite database containing all locked character visual bibles, voices, locations, 4-arc roadmap, issue summaries, cliffhangers, panel dialogue, and continuity events. Also read directly by `build_site_v3.py` when building the website! **Back up regularly; never delete.** |
| `/home/jack/Desktop/CPP/AI_story.json` | **AUTO-SYNCED MIRROR** | Human-readable JSON snapshot exported from `AI_series.db` after every issue update. |
| `/home/jack/Desktop/CPP/comics/<YYYYMMDD_HHMMSS>_frankenstein_stack_issueNN_<slug>/comic_script.json` | **REQUIRED PER ISSUE** | The editable JSON master script for each issue: cover prompt, visual bible, 5 pages × 4 panels, captions, speech bubbles (including speaker, voice, `side`, `valign`, `tail_dir`), and `quantum_outro` block. |

---

## Phase 3 — Panel Art Generation, Face-Aware Lettering & Printable PDF

**Location:** `/home/jack/Desktop/CPP/` + External Drive (`/media/jack/OLD_HDD/`) + System Fonts

### 3A. Scripts & Vulkan Diffusion Server
| File | Status | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/CPP/comic_book_v2.py` | **REQUIRED (ACTIVE)** | Main art generator & typesetter. Launches/reuses `sd-server` to paint cover + 20 panels via FLUX.2-klein, then typesets `1200×1800` pages with **OpenCV face-box avoidance**, bottom-anchored bubbles with upward tails, yellow captions, and multi-page PDF (preserving `comic_outro.png`). Also runs instant ~8-second `--reletter` passes with zero art regeneration. |
| `/home/jack/Desktop/CPP/comic_book_v1.py` | **READ-ONLY BASELINE** | Original silver-age comic typesetter kept untouched as baseline per versioning policy. |
| `/home/jack/Desktop/CPP/sd-vulkan/bin/sd-server` | **REQUIRED BINARY** | Compiled Vulkan `stable-diffusion.cpp` HTTP server (`~75 MB`) launched automatically by `comic_book_v2.py` (port `1240`, or reuses warm `:1234`) to run FLUX.2-klein-4B on Jack’s AMD Radeon Vega 11 GPU (`vulkan0`) with CPU offload. |

### 3B. External AI Art Models (**NOT inside `/home/jack/Desktop/CPP/`!**)
**Directory:** `/media/jack/OLD_HDD/home/jack/models/flux2-klein/` *(Total: ~4.9 GB)*

| Model File | Size | Detailed Purpose |
|---|---|---|
| `/media/jack/OLD_HDD/home/jack/models/flux2-klein/flux-2-klein-4b-Q4_0.gguf` | `2.3 GB` | Main FLUX.2-klein 4B Q4_0 quantized diffusion model that paints every comic cover and panel illustration. |
| `/media/jack/OLD_HDD/home/jack/models/flux2-klein/Qwen3-4B-Q4_K_M.gguf` | `2.4 GB` | Text encoder LLM required by FLUX.2-klein (`--llm`) to translate detailed character/scene prompts into conditioning embeddings. |
| `/media/jack/OLD_HDD/home/jack/models/flux2-klein/full_encoder_small_decoder.safetensors` | `238 MB` | VAE decoder (`--vae`) that converts latent tensors into crisp RGB PNG panel artwork. |

> **Portability Note:** `comic_book_v2.py` automatically checks `MODEL_DIR` env var → `/home/jack/Desktop/CPP/models/flux2-klein/` → `/media/jack/OLD_HDD/home/jack/models/flux2-klein/`. If `OLD_HDD` is ever unmounted, copying those 3 files into `CPP/models/flux2-klein/` makes it work without changing a line of code.

### 3C. System Fonts & Face-Avoidance Cascades
| File | Status | Detailed Purpose |
|---|---|---|
| `/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf` | **REQUIRED FONT** | Crisp condensed comic speech-bubble dialogue lettering. |
| `/usr/share/fonts/truetype/liberation/LiberationSansNarrow-BoldItalic.ttf` | **REQUIRED FONT** | Italic vintage yellow narrator caption box lettering. |
| `/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf` | **REQUIRED FONT** | Giant retro cover masthead title (`FRANKENSTEIN STACK #N`). |
| `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf` | **REQUIRED FONT** | Cover issue badge (`FS / NO. 9`) and page footer lettering. |
| `cv2` Haar Cascades (`haarcascade_frontalface_alt2.xml` & `haarcascade_profileface.xml`) | **REQUIRED (INSIDE VENV)** | Bundled inside `/home/jack/Desktop/Kokoro-TTS-Pause/venv/lib/python3.12/site-packages/cv2/data/`. Used by `comic_book_v2.py` to detect character faces and avoid placing speech bubbles over eyes. |
| `/usr/local/bin/ollama` | **OPTIONAL** | Only needed if invoking `comic_book_v2.py --prompt "..."` for automated Ollama script drafting; not required when scripts are handcrafted in `comic_script.json`. |

---

## Phase 4 — Full-Screen Quantum AI Extro (`_THE OVERSEER`)

**Location:** `/home/jack/Desktop/CPP/` + `/home/jack/Desktop/CPP/assets/`

| File | Status | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/CPP/assets/overseer_screen_master.png` | **READ-ONLY MASTER ASSET** | Permanent `1200×1800` dark matte desktop monitor frame used on **every issue from #7 onward** so The Overseer’s closing monitor never changes shape or angle. **Never overwrite or delete.** |
| `/home/jack/Desktop/CPP/overseer_outro_v2.py` | **REQUIRED** | Renders glowing ice-white/pale-emerald monospace closing transmissions (1–5 words max) inside `SCREEN_RECT = (148, 508, 1054, 1178)`, auto-signs `_THE OVERSEER` on Issue `#8+`, saves `comic_outro.png`, and appends it to the issue PDF. Also imported automatically by `comic_to_mp4_v8.py`. |
| `/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf` & `DejaVuSansMono.ttf` | **REQUIRED FONTS** | Terminal-grade monospace typography for The Overseer’s glowing quote and `_THE OVERSEER` signature. |

---

## Phase 5 — 2.5D Living Parallax Cover & 6-Voice Motion Comic Encoding

**Location:** `/home/jack/Desktop/CPP/` + 2 External Locations (`/media/jack/9930-14E1/` & `/home/jack/Desktop/Kokoro-TTS-Pause/`)

### 5A. Python Motion-Comic & Parallax Scripts
| File | Status | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/CPP/comic_to_mp4_v8.py` | **REQUIRED (ACTIVE)** | Master motion-comic encoder. Synthesizes all 6 Kokoro voices (with custom tech-acronym pronunciation like `SHA-256`, `SSH`, `PGP`, `VPN`, `VPS`, `LLM`), generates the lingering 2.5D living cover (`parallax_cover.mp4`), animates every panel with Ken Burns camera moves + 3D page turns, appends the full-screen Quantum AI Extro (`am_onyx @ 0.88x` + low glitch hum), and exports YouTube HD (`720×1080`), Facebook/Web (`512×768`), `comic_audio.mp3`, `comic_movie.srt`, and `comic_movie_info.json`. |
| `/home/jack/Desktop/CPP/depth_parallax_v2.py` | **REQUIRED (IMPORTED)** | Imported directly by `comic_to_mp4_v8.py` (`import depth_parallax_v2 as dp`). Computes the monocular 2.5D depth map of `raw_cover.png` via ONNX and renders camera motions (`arc`, `dolly`, `pan`) plus live atmospheric FX (`rain`, `dust`, `glitch`, `dust_glitch`). |

### 5B. External Depth Estimation Model (**NOT inside `/home/jack/Desktop/CPP/`!**)
| Model File | Size | Detailed Purpose |
|---|---|---|
| `/media/jack/9930-14E1/huggingface_cache/onnx_depth/depth_anything_v2_small.onnx` | `94.5 MB` | **Depth-Anything-V2-Small ONNX** neural depth estimator run on CPU via `onnxruntime` (~1s per cover). Splits foreground/midground/background layers for the 2.5D living cover illusion. **Note: Lives on external volume `/media/jack/9930-14E1/`!** |

> **Portability Note:** `depth_parallax_v2.py` checks `DEPTH_MODEL` env var → `/home/jack/Desktop/CPP/models/onnx_depth/depth_anything_v2_small.onnx` → `/media/jack/9930-14E1/huggingface_cache/onnx_depth/depth_anything_v2_small.onnx`. Copying this single 94.5 MB file into `CPP/models/onnx_depth/` removes the dependency on `/media/jack/9930-14E1/`.

### 5C. External Kokoro ONNX Voice Models & Python Virtual Environment (**NOT inside `/home/jack/Desktop/CPP/`!**)
**Directory:** `/home/jack/Desktop/Kokoro-TTS-Pause/`

| File / Folder | Size | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/Kokoro-TTS-Pause/kokoro-v1.0.onnx` | `311 MB` | Kokoro v1.0 neural Text-to-Speech ONNX model powering all 6 spoken character voices cleanly on CPU. |
| `/home/jack/Desktop/Kokoro-TTS-Pause/voices-v1.0.bin` | `25 MB` | Packed voice embedding bank containing our locked cast voices: `am_adam` (Jack), `af_sarah` (Jenny), `af_bella` (Juliana), `bf_emma` (Esperanza), `bm_george` (Narrator), and `am_onyx` (The Overseer). |
| `/home/jack/Desktop/Kokoro-TTS-Pause/venv/` | **REQUIRED VENV** | Python 3.12 virtual environment (`/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python3`) holding all runtime libraries used across the entire pipeline: `kokoro-onnx`, `onnxruntime`, `soundfile`, `opencv-python` (`cv2`), `Pillow`, `numpy`, and `flask` (also runs `rss_viewer_app_v4.py`). |

> **Portability Note:** `comic_to_mp4_v8.py` checks `KOKORO_DIR` env var → `/home/jack/Desktop/CPP/models/kokoro/` → `/home/jack/Desktop/Kokoro-TTS-Pause/`.

### 5D. System Media Binaries
| Binary | Status | Detailed Purpose |
|---|---|---|
| `/usr/local/bin/ffmpeg` | **REQUIRED** | Encodes H.264/AAC MP4 video streams (`comic_movie.mp4`, `comic_movie_fb_512x768.mp4`, `parallax_cover.mp4`) and `comic_audio.mp3`. |
| `/usr/local/bin/ffprobe` | **REQUIRED** | Probes exact durations, frame rates, and audio stream properties for verification and splicing. |

---

## Phase 6 — Local Review Staging, Canonical Issue Archive & Phone LAN Gallery

**Location:** `/home/jack/Desktop/CPP/`

| File / Folder | Status | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/CPP/comics/*frankenstein_stack_issueNN*/` | **CRITICAL DATA** | The canonical series folders for every issue (`#01` through `#09` and future issues). Each holds `comic_script.json`, raw panels (`raw_*.png`), rendered pages (`comic_cover.png`, `comic_page_01..05.png`, `comic_outro.png`), PDF, `comic_movie.mp4`, `comic_movie_fb_512x768.mp4`, `parallax_cover.mp4`, `comic_movie.srt`, `comic_audio.mp3`, and `comic_movie_info.json`. **Read directly by `build_site_v3.py` via symlink!** |
| `/home/jack/Desktop/CPP/lan_gallery_v2.py` | **REQUIRED (LOCAL REVIEW)** | Lightweight Python HTTP server running on `http://<LAN_IP>:5000/` so Jack can watch newly staged MP4s on his phone over Wi-Fi before approving publication. |
| `/home/jack/Desktop/CPP/novel_images/` | **LOCAL STAGING DIR** | Directory served by `lan_gallery_v2.py` where pre-publish review MP4s and comic PNGs are staged. |
| `/home/jack/Desktop/CPP/record.js` | **TRACKING LOG** | Chronological JS/JSON manifest of rendered issues, durations, voice casts, and staged `novel_images/` MP4 paths. |

---

## Phase 7 — Static Website Build, US VPS Pacific Relay & 24/7 Discord Bot

**Location:** `/home/jack/Desktop/frankenstein-stack/` + `~/.ssh/` + Remote US VPS (`<YOUR_VPS_IP>`)

### 7A. Website Builder, Deployer & Required Local Files
| File / Symlink | Status | Detailed Purpose |
|---|---|---|
| `/home/jack/Desktop/frankenstein-stack/build_site_v3.py` | **REQUIRED (ACTIVE)** | Static SEO + mobile-responsive site generator. Reads `AI_series.db` + every `frankenstein_stack` folder in `./comics/` and builds `./site/` (`index.html`, `about.html`, `issue-01.html`–`issue-NN.html`, `cover.jpg` thumbnails, `.vtt` subtitles, `robots.txt`, `sitemap.xml`, JSON-LD, cache-busted CSS/JS, hamburger mobile menu, captions OFF by default). |
| `/home/jack/Desktop/frankenstein-stack/deploy_via_vps_v3.py` | **REQUIRED (ACTIVE)** | One-command publisher: runs `build_site_v3.py`, `rsync`s `./site/` with world-readable permissions to the US VPS (`<YOUR_VPS_IP>`, updating `flaskarchitect.com/frankenstein-stack/` & the Discord bot), and runs SHA-256 delta-only TLS 1.2 FTPS mirror from US VPS → `frankenstein-stack.com`. |
| `/home/jack/Desktop/frankenstein-stack/comics` | **REQUIRED SYMLINK** | Symlink pointing to `/home/jack/Desktop/CPP/comics`. `build_site_v3.py` scans this path to discover all issues! |
| `/home/jack/Desktop/frankenstein-stack/google<verification>.html` | **REQUIRED (SEO)** | Google Search Console site ownership verification file. Automatically copied into `./site/` on every `build_site_v3.py` run so Search Console never loses verification. |
| `/home/jack/Desktop/frankenstein-stack/frankenstein-stack.md` | **REQUIRED SECRET** | Stores FTPS host/username/password read locally by `deploy_via_vps_v3.py`. **Keep strictly private; never share or commit.** |
| `/home/jack/.ssh/<deploy_key>` | **REQUIRED SECRET** | Private SSH key (`chmod 600`) used by `deploy_via_vps_v3.py` to authenticate to `root@<YOUR_VPS_IP>`. |
| `/home/jack/Desktop/frankenstein-stack/site/` | **AUTO-GENERATED** | Local compiled static website folder. Completely regenerated by `build_site_v3.py` (can be rebuilt anytime from `comics/` + `AI_series.db`). |
| `/usr/bin/rsync`, `/usr/bin/ssh`, `/usr/bin/curl` | **REQUIRED BINARIES** | Transport tools used by `deploy_via_vps_v3.py` (local `rsync`+`ssh` to VPS; remote `curl` FTPS on VPS). |

### 7B. 24/7 Discord Companion Bot (`Frankenstein-Stack#9025`)
| File | Location | Detailed Purpose |
|---|---|---|
| `fs_discord_bot_v2.py` | Local: `/home/jack/Desktop/frankenstein-stack/`<br>Live VPS: `/opt/fs-discord-bot/` | Discord slash-command bot (`/latest`, `/issue`, `/issues`, `/overseer`, `/links`, `/announce`). Dynamically reads `/var/www/frankenstein-stack/site/issue-*.html` JSON-LD on the VPS, so newly deployed issues appear automatically with zero bot edits! |
| `discord_bot.env` | Local & VPS `/opt/fs-discord-bot/` (`chmod 600`) | Holds `DISCORD_BOT_TOKEN` for `Frankenstein-Stack#9025`. **Keep strictly private.** |
| `discord_icon_esperanza_1024.png` & `discord_icon_fs_emblem_1024.png` | `/home/jack/Desktop/frankenstein-stack/` | High-res avatar/server icons created for Jack’s Discord bot & server. |
| `fs-discord-bot.service` | Live VPS `/etc/systemd/system/` | `systemd` daemon keeping `Frankenstein-Stack#9025` running 24/7 on the US VPS. |

---

## Reference Docs & Version Archives (Recommended to Keep)

| Path | Purpose |
|---|---|
| `/home/jack/Desktop/CPP/HOW_TO_PUBLISH.md` | Step-by-step operator playbook & exact CLI commands. |
| `/home/jack/Desktop/CPP/REQUIRED_FILES.md` | This master inventory. |
| `/home/jack/Desktop/CPP/versions/` | Archived prior working versions of core comic/video scripts. |
| `/home/jack/Desktop/CPP/RSS_FEEDS/versions/` | Archived prior versions of RSS fetcher & studio app. |
| `/home/jack/Desktop/frankenstein-stack/versions/` | Archived prior versions of website builder, deployer, FTP clients, and Discord bot. |

---

## Housekeeping Cheat Sheet — Safe to Back Up & Move Out When Cleaning House

Everything below is **NOT required** by the active Issue #10+ production, rendering, or publishing pipeline. You can safely back these up to an archive drive and move them out of `/home/jack/Desktop/CPP/` (and `comics/`) whenever you want a spotless workspace:

### 1. Superseded Script Versions Still Sitting in Root Directories
*(Keep them in your backup / `versions/` archive, but the active pipeline no longer imports them)*
- `/home/jack/Desktop/CPP/`: `comic_to_mp4_v3.py` through `comic_to_mp4_v7.py`, `depth_parallax_v1.py`, `overseer_outro_v1.py`, `AI_Orchestrator.py` through `AI_Orchestrator_v5.py`, `orchestrator_v5.py`
- `/home/jack/Desktop/CPP/RSS_FEEDS/`: `rss_fetcher_v1.py`, `rss_fetcher_v2.py`, `rss_viewer_app_v1.py`, `rss_viewer_app_v2.py`, `rss_viewer_app_v3.py`
- `/home/jack/Desktop/frankenstein-stack/`: `build_site_v1.py`, `build_site_v2.py`, `deploy_via_vps_v1.py`, `deploy_via_vps_v2.py`, `fs_discord_bot_v1.py`, `ftp_client_v1.py`–`v4.py`, `.ftp_sync_manifest.json`

### 2. Earlier Experiments, Lip-Sync / Voice-Clone Tests & Standalone Tools in `CPP/`
- Lip-sync & circle-intro experiments: `clone_jack_speak.py`, `prepare_jack_*_lipsync.py`, `render_*circle*.py`, `render_jack_story.py`, `render_lip_sync_turn1_test.py`, `record_reference_voice.py`, `master_voice_balance.py`, `voice_chat_v4.py`, `voice_references/`, `comic_intro_*`, `test_*lipsync*.mp4`, `test_*circle*.mp4`, `TESTOUTPUT*.mp4`, `cyborg_desk.*`, `scifi_story_5paragraphs.mp3`, `your_voice.mp3`, `esperanza_avatar.png`
- Standalone FLUX/story/UI prototypes: `flux2_studio_v1.py`, `flux2_ui_v4.html`, `flux2_gen_v1.sh`, `flux2_server_v5.sh`, `flux2_*.png`, `create_story_v2.py`, `createvideo_blueprint.py`, `take10.py`, `view_text2mp3.py`, `wan_video_v1.sh`, `search_db.py`, `speech_environment.db`, `story.json`, `story (copy 1).json`, `template.json`, `stories/`, `static/`
- Unused local LLM binaries & AppImages: `bin/` (`llama-cli` + `libggml*.so`, ~49 MB), `sd-vulkan/bin/sd-cli` (~78 MB — `comic_book_v2.py` only uses `sd-server`!), `Tauri-VideoMaker-DEV-x86_64.AppImage` (~99 MB)
- Logs, transcripts & notes: `*_transcript_full.txt`, `AI_issue01..04_render.log`, `AI_Modelfile`, `AntigravityCLI.txt*`, `ALL_FILES12-5`, `EvaluateWebsite.html`, `EvaluateWebsite_files/`, `FTP_HACK*`, `PROMPTS.txt`, `Future_plans.txt`, `DepthParallaxLiveEffectsTips.txt`, `FLUX.2-klein.md`, `terminal_commands.txt`, `thisworks.txt`, `Screenshot_*.png`, `record-bak.js`, `sd_server.log`

### 3. Non-Series Test Folders Inside `/home/jack/Desktop/CPP/comics/`
- Keep the **9 canonical series folders** (`*_frankenstein_stack_issue01_*` through `*_frankenstein_stack_issue09_*`).
- The **24 earlier pre-series test comic folders** (`20261201_*` through `20261204_000955_*` — *"first encounter"*, *"old man with beard"*, *"retired astronaut"*, *"steve steves"*, *"male flea"*, etc.) are **ignored by `build_site_v3.py`** and completely safe to back up and move out of `comics/`.

---

## Bonus Tip: Making Your Workspace 100% Self-Contained (Optional)

Right now your AI models sit on **three separate places** (`OLD_HDD`, `9930-14E1`, and `Kokoro-TTS-Pause`). Every active script (`comic_book_v2.py`, `depth_parallax_v2.py`, `comic_to_mp4_v8.py`) **already checks local folders under `/home/jack/Desktop/CPP/models/` first** before falling back to external drives:

```text
/home/jack/Desktop/CPP/models/
├── flux2-klein/
│   ├── flux-2-klein-4b-Q4_0.gguf
│   ├── Qwen3-4B-Q4_K_M.gguf
│   └── full_encoder_small_decoder.safetensors
├── onnx_depth/
│   └── depth_anything_v2_small.onnx
└── kokoro/
    ├── kokoro-v1.0.onnx
    └── voices-v1.0.bin
```

You don’t need to move them unless you want to — everything works as-is today — but if you ever consolidate onto one drive, dropping copies into those exact paths works automatically with zero code edits.
