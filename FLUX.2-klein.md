# FLUX.2-klein-4B — Complete Features, Abilities & Cookbook

A complete guide to everything **FLUX.2-klein-4B** can do on your local AMD Radeon Vega 11 (`sd-vulkan`) setup in `/home/jack/Desktop/CPP/`.

---

## 1. What Makes FLUX.2-klein-4B Special

Unlike older Stable Diffusion models (SD 1.5 / SDXL) that rely on tiny CLIP keyword encoders and need 20–50 steps, **FLUX.2-klein-4B** combines three modern breakthroughs in one compact ~4.8 GB package:

| Component | Your Installed File (on `OLD_HDD`) | Size | What It Does |
| :--- | :--- | :---: | :--- |
| **Diffusion Backbone** | `flux-2-klein-4b-Q4_0.gguf` | ~2.35 GB | Step-distilled 4B FLUX.2 rectified-flow transformer — sharp results in **just 4 steps** (`--cfg-scale 1.0`) |
| **LLM Text Encoder** | `Qwen3-4B-Q4_K_M.gguf` | ~2.38 GB | Full 4-billion-parameter language model that truly understands natural English sentences, spatial layout, lighting, and editing instructions (up to ~512 tokens) |
| **Fast Small-Decoder VAE** | `full_encoder_small_decoder.safetensors` | ~119 MB | Official Black Forest Labs lightweight FLUX.2 decoder — encodes reference images at full fidelity and decodes finished latents much faster with minimal VRAM |

**Total model footprint:** **4,841 MB** — small enough to run completely offline on your Ryzen 5 3400G + Radeon Vega 11 (13 GB shared RAM).

---

## 2. Core Abilities & Creative Superpowers

### A. Text-to-Image (4-Step High-Fidelity Generation)
Because Qwen3-4B reads natural prose instead of comma-tag soup, you can describe complex scenes in plain sentences:
- **Photorealism:** 35mm film grain, natural window lighting, portraits, landscapes, macro photography.
- **Illustration & Comics:** 1960s gouache & bold ink, noir chiaroscuro, watercolor, cel-shaded 2D cartoons, stylized 3D animated film stills.
- **Typography & Signage:** Far better spelling on signs, store awnings, book covers, and t-shirts than older diffusion models (still best paired with Pillow for dense multi-bubble comic dialogue).
- **Spatial & Multi-Character Control:** Accurately handles *"on the left / on the right / foreground / background"*, hand poses, props, and interaction between two characters.

### B. Instruction-Based Image Editing (`-r` / Reference Image)
FLUX.2-klein natively supports **Kontext-style image editing** — it encodes your source photo through the VAE and follows plain-English edit instructions while preserving identity, pose, and composition:
- **Photo → Semi-Toon / Illustrated Avatar:** Exactly how we turned your webcam frame into `jack_semitoon_base.png` while preserving your exact likeness, hair, beard, and sweater!
- **Wardrobe & Prop Swaps:** *"Give him a battered yellow hard hat with a headlamp and a dusty brown work jacket, keep his face and pose the same."*
- **Relighting & Time-of-Day Changes:** *"Change the lighting to warm golden sunset with dramatic long shadows, keep everything else identical."*
- **Background Replacement:** *"Replace the background with an old subterranean stone mine tunnel lit by warm lanterns, keep the man unchanged."*
- **Text Editing Inside Photos:** *"Change the storefront sign text to 'JACK'S CURIOSITY SHOP' in faded vintage gold lettering."*
- **Season / Weather Shifts:** *"Add falling snow and frosty breath in the air, keep the street and characters the same."*

### C. Multi-Reference Composition (Multiple `-r` Flags!)
`sd-cli` lets you pass **`-r` multiple times** (with optional `--increase-ref-index`) so FLUX.2-klein can combine **two or more reference images** into one new scene:
- **Consistent Multi-Character Scenes:** Pass `-r jack_semitoon_base.png -r esperanza_avatar.png` and prompt *"The bearded man from the first image and the woman from the second image standing side by side inside a glowing ancient workshop."*
- **Character + Custom Object / Setting:** Pass `-r character.png -r artifact.png` and prompt *"The man from the first image holding the ornate brass sphere from the second image."*
- **Style Transfer:** Pass a subject photo as the first reference and a style/painting sample as the second reference.

### D. Classic Img2Img & Masked Inpainting (`-i` / `--mask`)
In addition to `-r` Kontext editing, `sd-vulkan` supports:
- **Strength-controlled Img2Img (`-i input.png --strength 0.65`):** Re-imagines composition or refines a rough sketch/render.
- **Masked Inpainting (`-i input.png --mask mask.png`):** Edits only the white-masked region of an image while leaving the black region untouched.
- **LoRA Support (`--lora-model-dir` + `<lora:name:weight>` in prompt):** Load compatible FLUX.2 LoRAs to lock a specific art style or custom character.

### E. Flexible Aspect Ratios & Resolutions
Supports any width/height divisible by 8 (best quality in 384–1024 px range on Vega 11):
- **Fast Drafts:** `384×384` (~35–40s warm)
- **Square Avatars & Icons:** `512×512` (~60–70s warm)
- **Vertical Shorts / Comic Covers / Phone Wallpapers:** `512×768` (2:3 portrait)
- **Widescreen YouTube Thumbnails / Story Frames:** `768×512` (3:2) or `768×432` (16:9)

---

## 3. Recommended Vega-11 Safe Settings & Flags

Always use these flags on your **Radeon Vega 11 (13 GB shared RAM)** — especially for `512×768` or `-r` editing — so Vulkan0 never runs out of memory:

```bash
MODEL_DIR="/media/jack/OLD_HDD/home/jack/models/flux2-klein"

/home/jack/Desktop/CPP/sd-vulkan/bin/sd-cli \
  --diffusion-model "$MODEL_DIR/flux-2-klein-4b-Q4_0.gguf" \
  --llm "$MODEL_DIR/Qwen3-4B-Q4_K_M.gguf" \
  --vae "$MODEL_DIR/full_encoder_small_decoder.safetensors" \
  --backend te=cpu,diffusion=vulkan0,vae=vulkan0 \
  --params-backend cpu \
  --offload-to-cpu \
  --vae-tiling \
  --cfg-scale 1.0 \
  --steps 4 \
  -t 4
```

### Why Each Flag Matters
| Flag | Purpose |
| :--- | :--- |
| `--cfg-scale 1.0` | **Mandatory for FLUX.2-klein (distilled).** Higher CFG values over-saturate/burn the image and double runtime. |
| `--steps 4` | Sweet spot for the distilled 4B model (you can try `5–6` for tiny extra detail, rarely needed). |
| `--backend te=cpu,diffusion=vulkan0,vae=vulkan0` | Runs the 2.38 GB Qwen3 text encoder safely in system RAM while keeping diffusion & VAE fast on Vulkan0. |
| `--params-backend cpu --offload-to-cpu` | Streams weights cleanly without overflowing Vega 11's ~9 GB Vulkan allocation ceiling. |
| `--vae-tiling` | Prevents VRAM spikes during VAE encode/decode on taller (`512×768`) or wider (`768×512`) images. |
| `--seed <N>` | Reproduces the exact image (`-1` for random). Same seed + minor prompt tweak = controlled iteration! |

> **Note on startup warnings:** Seeing `[W] conv2d/conv3d direct auto: Vulkan0 -> off (probe output check failed)` is normal and safe on Vega 11 (`RADV RAVEN`). Vulkan Flash Attention (`flash attention auto: Vulkan0 -> on`) stays active automatically.

---

## 4. Practical CLI Cookbook (Copy-Paste Ready)

### 1. Quick Text-to-Image (Using Your Wrapper)
```bash
/home/jack/Desktop/CPP/flux2_gen_v1.sh \
  "A weathered wooden schooner cutting through misty emerald waves at dawn, warm golden lantern glow on deck, 1960s gouache adventure illustration" \
  schooner.png -W 768 -H 512 --seed 101
```

### 2. Turn Any Real Photo into a Semi-Toon Character Portrait (Single Reference `-r`)
```bash
MODEL_DIR="/media/jack/OLD_HDD/home/jack/models/flux2-klein"
/home/jack/Desktop/CPP/sd-vulkan/bin/sd-cli \
  --diffusion-model "$MODEL_DIR/flux-2-klein-4b-Q4_0.gguf" \
  --llm "$MODEL_DIR/Qwen3-4B-Q4_K_M.gguf" \
  --vae "$MODEL_DIR/full_encoder_small_decoder.safetensors" \
  -r /home/jack/Desktop/CPP/jack.png \
  -p "Transform this person into a warm semi-toon animated film portrait, keeping his exact likeness, hair, and beard, smooth cel-shading, subtle ink outlines, dark navy studio backdrop." \
  --cfg-scale 1.0 --steps 4 -W 512 -H 512 -t 4 --seed 42 \
  --backend te=cpu,diffusion=vulkan0,vae=vulkan0 \
  --params-backend cpu --offload-to-cpu --vae-tiling \
  -o /home/jack/Desktop/CPP/jack_toon_portrait.png
```

### 3. Put Two Saved Characters into One Scene (Multi-Reference `-r ... -r ...`)
```bash
MODEL_DIR="/media/jack/OLD_HDD/home/jack/models/flux2-klein"
/home/jack/Desktop/CPP/sd-vulkan/bin/sd-cli \
  --diffusion-model "$MODEL_DIR/flux-2-klein-4b-Q4_0.gguf" \
  --llm "$MODEL_DIR/Qwen3-4B-Q4_K_M.gguf" \
  --vae "$MODEL_DIR/full_encoder_small_decoder.safetensors" \
  -r /home/jack/Desktop/CPP/jack_semitoon_base.png \
  -r /home/jack/Desktop/CPP/esperanza_avatar.png \
  --increase-ref-index \
  -p "The bearded man from the first image and the woman from the second image smiling together at a warm wooden workshop desk covered with glowing blueprints and brass gears, semi-toon animated film illustration." \
  --cfg-scale 1.0 --steps 4 -W 768 -H 512 -t 4 --seed 77 \
  --backend te=cpu,diffusion=vulkan0,vae=vulkan0 \
  --params-backend cpu --offload-to-cpu --vae-tiling \
  -o /home/jack/Desktop/CPP/jack_and_esperanza_workshop.png
```

### 4. Browser Web UI & Auto-Save Studio
```bash
/home/jack/Desktop/CPP/flux2_server_v5.sh
# Open http://127.0.0.1:1234/
```
- Supports **Text-to-Image**, **✎ Edit This Image** (uploads reference automatically), **Style Preset Chips**, **Seed Reuse**, and automatic saving to `novel_images/` (visible on your phone via `./lan_gallery_v2.py` on `:5000`).
- Remember the Vega-11 rule: **stop `flux2_server_v5.sh` with `Ctrl+C`** before launching `orchestrator_v5.py`, `lm_studio_v1.sh`, or `wan_video_v1.sh`.

---

## 5. Prompting Tips for Best Results with FLUX.2-klein

1. **Write 1–4 vivid sentences** (50–150 words) instead of keyword lists — describe **Subject → Action/Pose → Setting → Lighting → Medium/Style**.
2. **Avoid "no ..." negative phrasing:** Because distilled FLUX.2 uses `--cfg-scale 1.0`, negative prompts aren't subtracted — writing *"no speech bubbles"* actually puts *"speech bubbles"* into attention! Describe what you **want** instead (*"clean full-bleed painted illustration"*).
3. **In Edit Mode (`-r`), state only what changes + what stays:** e.g. *"Change his sweater to a dusty brown explorer jacket with a yellow hard hat, keep his exact face, eyes, beard, and pose the same."*
4. **Lock seeds when iterating:** Once you like a composition, reuse its `seed` from `metadata-*.json` and tweak one detail at a time.
5. **Know the model family limits:**
   - Your installed **`FLUX.2-klein-4B`** (distilled) = **4 steps, CFG 1.0** (fast, crisp, edit-capable).
   - There also exist non-distilled `base` variants (`--steps 20 --cfg-scale 4.0`) and a heavier `9B` variant (with Qwen3-8B), though the **4B distilled** model you have is by far the best speed/quality match for 13 GB shared RAM on Vega 11.
