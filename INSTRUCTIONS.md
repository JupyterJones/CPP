# Daily Instructions — FLUX.2-klein Image Studio & Local LM Studio

This guide covers how to start, use, and stop **both** local Vulkan studios on your machine.

> **Important Memory Rule (13 GB RAM / Radeon Vega 11):**
> Run **one studio at a time**. Both apps share your Radeon Vega 11's Vulkan memory pool (~9 GB total). If you leave Local LM Studio running in the background while trying to generate an image, FLUX.2-klein can run out of Vulkan memory (`LLM prompt encoding failed`). Press **`Ctrl+C`** in one terminal before launching the other.

---

## 1. FLUX.2-klein Image Studio (Web UI + Auto-Save)

### How to Start
Open a terminal and run:

```bash
/home/jack/Desktop/CPP/flux2_server_v5.sh
```

Then open your browser to:

- **`http://127.0.0.1:1234/`**

*(You can also open `flux2_ui_v4.html` directly if the server is already running.)*

### How to Stop
Press **`Ctrl+C`** in the terminal where `flux2_server_v5.sh` is running — it cleanly stops both the Web UI server (`:1234`) and the internal Vulkan `sd-server` (`:1235`).

### Recommended Settings for FLUX.2-klein-4B
- **Steps:** `4` (model is distilled for 4 steps)
- **CFG:** `1.0`
- **Image Size:**
  - `384 × 384` — fast drafts (~35–40s warm)
  - `512 × 512` — standard quality (~68s warm)
  - `512 × 768` / `768 × 512` / `768 × 768` — higher detail (takes longer)
- **Prompt Length:** Up to **~512 tokens** (~350–400 words). Best results come from **1 to 4 rich, descriptive sentences** (~50–150 words).
- **Shortcut:** Press **`Ctrl + Enter`** inside the prompt box to start generating.

> **First-Image Note:** The very first image after starting the server takes ~2 minutes total while the 4.9 GB weights load from local disk into RAM. Every image after that stays warm in RAM and runs in **~35–68 seconds**.

---

### How to Use Style Presets
Click the preset chips under the prompt box to quickly steer the look:
- **`+ Photo`** — natural-light 35mm photorealism
- **`+ 2D Cartoon`** — bold ink outlines, cel-shaded Saturday-morning cartoon
- **`+ 3D Cartoon`** — stylized animated-film lighting
- **`+ Comic`** — classic comic-book ink & colors

---

### How to Edit an Existing Image
FLUX.2-klein is an **instruction-based image editor** — it already *sees* the reference image directly:

1. Either click **`✎ Edit This Image`** under a generated image, **or** upload any image in the **Reference Image** box.
2. Click **`Clear`** on the prompt box (do **not** append to the old prompt).
3. Write **only what you want changed** as a short instruction, for example:
   - *"Turn this photograph into a vibrant 2D cartoon with bold ink outlines"*
   - *"Change the season to heavy winter snow at dusk, keep everything else the same"*
   - *"Give the character a yellow raincoat and a lantern, keep his face and pose the same"*
4. Click **Generate Image**.
5. When finished editing, click **`✕`** next to the Reference Image box to return to normal text-to-image generation.

---

### Auto-Save & `novel_images/` Metadata
With **Auto-save** checked (ON by default), every completed image is saved automatically to:

- `/home/jack/Desktop/CPP/novel_images/image-YYYYMMDD_HHMMSS_NNN.png`
- `/home/jack/Desktop/CPP/novel_images/metadata-YYYYMMDD_HHMMSS_NNN.json`

Each `metadata-*.json` records the exact `prompt`, concrete reproducible `seed` (even when Seed is `-1`), `width`, `height`, `steps`, `cfg_scale`, `elapsed_seconds`, `has_reference_image`, and file paths.

- The bottom **Saved Gallery** strip automatically reloads your `novel_images/` folder whenever you open the UI.
- Click any thumbnail to view it, click **`↩ Reuse Prompt`** to load its exact prompt and seed back into the editor, or click **`{ } Metadata`** to inspect its JSON file.

---

### Optional: One-Line CLI Image Generation (No Browser)
If you want to generate a single image directly from the terminal (stop `flux2_server_v5.sh` first so GPU memory is free):

```bash
/home/jack/Desktop/CPP/flux2_gen_v1.sh "a cozy cabin in snowy woods at dusk, 35mm photo"
```

With custom filename & seed:

```bash
/home/jack/Desktop/CPP/flux2_gen_v1.sh "a cheeky cartoon fox detective" fox.png --seed 42
```

---

## 2. Local LM Studio (`Qwen3-4B` Chat & Code)

*(Stop `flux2_server_v5.sh` with `Ctrl+C` before starting Local LM Studio.)*

### How to Start
**Option A — Terminal:**
```bash
/home/jack/Desktop/CPP/lm_studio_v1.sh
```
It loads `Qwen3-4B-Q4_K_M.gguf` onto your Radeon Vega 11 via Vulkan and automatically opens your browser to:

- **`http://127.0.0.1:8080/`**

**Option B — Clickable Launcher:**
Double-click **`Local_LM_Studio.desktop`** inside `/home/jack/Desktop/CPP/` (right-click → *Allow Launching* if Ubuntu asks on first run).

### Useful Launcher Flags
- **Pick from multiple `.gguf` models:**
  ```bash
  /home/jack/Desktop/CPP/lm_studio_v1.sh --pick
  ```
- **Load a specific `.gguf` file:**
  ```bash
  /home/jack/Desktop/CPP/lm_studio_v1.sh /path/to/another-model.gguf
  ```
- **Start headless (API only, don't open browser):**
  ```bash
  /home/jack/Desktop/CPP/lm_studio_v1.sh --no-browser
  ```

### OpenAI-Compatible API
While Local LM Studio is running, any script, editor extension (e.g., Continue / VS Code), or app can connect to:
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model Name:** `Qwen3-4B-Q4_K_M`
- **API Key:** any dummy string (e.g., `local`)

> **Speed Tip for Qwen3:** Add `/no_think` at the end of a prompt when you want fast, direct coding/chat answers without Qwen3 spending extra tokens on internal reasoning.

### How to Stop
Press **`Ctrl+C`** in the terminal running `lm_studio_v1.sh`.

---

## Quick Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `LLM prompt encoding failed` or Vulkan OOM in Image Studio | Local LM Studio (or another heavy GPU app) is using Vega 11 VRAM | Stop `lm_studio_v1.sh` (`Ctrl+C`) and retry generating |
| `Submit error: Failed to fetch` | `flux2_server_v5.sh` isn't running | Run `/home/jack/Desktop/CPP/flux2_server_v5.sh` and refresh `http://127.0.0.1:1234/` |
| `Address already in use` on port `1234` or `8080` | Another instance is already running | Stop the existing terminal with `Ctrl+C` (or pass `STUDIO_PORT=1236` / `--port 8081`) |
| `curl` or `apt` stalls while downloading | Flaky IPv6 DNS/routing | Use `curl -4` or `sudo apt-get -o Acquire::ForceIPv4=true ...` |
