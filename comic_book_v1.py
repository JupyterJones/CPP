#!/usr/bin/env python3
"""
comic_book_v1.py — Automated Vintage Comic Book Page & Cover Generator
======================================================================
Generates full print-resolution (1200x1800) vintage comic book covers and
multi-panel pages with 100% crisp, perfectly spelled English speech bubbles
and yellow narration boxes.

Pipeline:
  1. Comic Scriptwriter -> Ollama (default: qwen3:4b, CPU-safe num_gpu=0 so VRAM stays free)
  2. Full-Res Panel Art -> Vulkan FLUX.2-klein-4B (reuses live :1234 sd-server if running,
                           or launches a temporary Vulkan sd-server automatically)
  3. 1960s Typesetter   -> Pillow (aged newsprint paper, bold ink frames, yellow caption boxes,
                           white speech bubbles with directional tails, crisp comic lettering)
  4. Always saves every finished cover & page into:
       /home/jack/Desktop/CPP/novel_images/image-*.png
       /home/jack/Desktop/CPP/novel_images/metadata-*.json
     AND keeps raw panels + editable comic_script.json + PDF in:
       /home/jack/Desktop/CPP/comics/<timestamp>_<slug>/

Usage:
  # Generate 1 story page (4 panels, no cover):
  ./comic_book_v1.py --prompt "First encounter between a tentacled alien and Wonder Woman" --pages 1

  # Generate ONLY a standalone comic cover:
  ./comic_book_v1.py --prompt "First encounter between a tentacled alien and Wonder Woman" --cover --pages 0

  # Generate a cover + 2 story pages (+ combined comic_book.pdf):
  ./comic_book_v1.py --prompt "First encounter between a tentacled alien and Wonder Woman" --cover --pages 2

  # Edit dialogue in comic_script.json and re-letter all pages in ~1 second:
  ./comic_book_v1.py --reletter /home/jack/Desktop/CPP/comics/<folder>/comic_script.json
"""

import argparse
import base64
import datetime
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = Path(__file__).resolve().parent
SD_SERVER_BIN = BASE_DIR / "sd-vulkan" / "bin" / "sd-server"
_LOCAL_FLUX = BASE_DIR / "models" / "flux2-klein"
MODEL_DIR = Path(os.environ.get(
    "MODEL_DIR",
    str(_LOCAL_FLUX if _LOCAL_FLUX.is_dir() else Path("/media/jack/OLD_HDD/home/jack/models/flux2-klein")),
))
NOVEL_IMAGES_DIR = BASE_DIR / "novel_images"
COMICS_ROOT = BASE_DIR / "comics"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

STYLE_PRESETS = {
    "vintage60s": (
        "vintage 1960s Silver Age comic book illustration, bold black ink outlines, rich halftone "
        "Ben-Day dot shading, vivid retro colors, dynamic dramatic lighting, 3D sculpted textures, "
        "clean full-bleed artwork, strictly no text, no words, no letters, no speech bubbles, no borders"
    ),
    "cartoon": (
        "vibrant 2D animated comic illustration, crisp bold ink outlines, expressive characters, "
        "bright cel shading, clean full-bleed artwork, strictly no text, no words, no speech bubbles, no borders"
    ),
    "noir": (
        "gritty 1950s noir graphic novel illustration, heavy ink shadows, stark chiaroscuro lighting, "
        "muted vintage palette with crimson accents, strictly no text, no words, no speech bubbles, no borders"
    ),
    "cinematic": (
        "painted graphic novel illustration, dramatic cinematic lighting, photorealistic textures, "
        "rich atmospheric color, strictly no text, no words, no speech bubbles, no borders"
    ),
    "Pixar": (
    "style 3D computer-animated aesthetic, expressive characters with large eyes, rounded proportions,", 
    "detailed surface textures, and warm, cinematic lighting, no words, no speech bubbles, no borders"
    ),
    "3D": (
        "3D animated feature film still, expressive stylized cartoon characters, cinematic studio "
        "volumetric lighting, lush detail, no words, no speech bubbles, no borders"
    ),

}

# Font paths on Ubuntu
FONT_DIALOGUE = "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf"
FONT_CAPTION = "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-BoldItalic.ttf"
FONT_TITLE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"
FONT_BADGE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

PAGE_W = 1200
PAGE_H = 1800


def log(msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def slugify(text: str, max_len: int = 34) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return (s[:max_len].strip("_") or "comic")


def http_json(url: str, payload: dict | None = None, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (path, FONT_BADGE, "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"):
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Stage 1: Comic Scriptwriter via Ollama
# ---------------------------------------------------------------------------
def generate_comic_script(
    prompt: str,
    num_pages: int,
    include_cover: bool,
    style_desc: str,
    ollama_model: str,
    issue_num: int,
    title_override: str | None,
) -> dict:
    log(f"Stage 1/3: Writing comic script with Ollama ({ollama_model}, cover={include_cover}, pages={num_pages})...")

    panels_per_page = 4
    sys_prompt = (
        "You are a classic 1960s Silver Age comic book writer and storyboard artist. "
        "Return ONLY valid JSON matching the exact schema below.\n"
        "Rules:\n"
        "1. Write punchy, dramatic, 100% grammatically correct English comic book dialogue!\n"
        "2. Keep each speech bubble SHORT (4 to 14 words max) so it reads fast and crisp inside a bubble.\n"
        "3. Each panel can have an optional short 'caption' (yellow narrator box, 0-12 words) and "
        "1 or 2 'bubbles' (each with 'speaker', 'side' as 'left' or 'right', and 'text').\n"
        "4. Create a detailed 'visual_bible' describing exact character appearances, costumes, and setting, "
        "and include those consistent visual traits inside EVERY 'image_prompt'.\n"
        "5. NEVER mention speech bubbles, text, captions, or panel borders inside any 'image_prompt'—describe "
        "ONLY the visual scene, characters, poses, camera angle, and lighting!\n"
        "6. If cover is requested, include 'cover_prompt' (dramatic heroic cover scene with open sky at top for masthead) "
        "and 'cover_tagline' (short punchy 4-8 word cover banner).\n"
        "Schema:\n"
        "{\n"
        '  "title": "SHORT PUNCHY TITLE",\n'
        '  "cover_tagline": "BEHOLD THE SHOCKING FIRST CONTACT!",\n'
        '  "cover_prompt": "Dramatic full-bleed cover artwork description...",\n'
        '  "visual_bible": "Consistent character costumes, alien design, city & lighting notes",\n'
        '  "pages": [\n'
        "    {\n"
        '      "page_number": 1,\n'
        '      "panels": [\n'
        "        {\n"
        '          "panel_number": 1,\n'
        '          "caption": "MEANWHILE, ABOVE THE METROPOLIS...",\n'
        '          "bubbles": [\n'
        '            {"speaker": "Alien", "side": "left", "text": "WE COME IN PEACE, WARRIOR!"},\n'
        '            {"speaker": "Hero", "side": "right", "text": "PROVE IT—LOWER YOUR TENTACLES!"}\n'
        "          ],\n"
        '          "image_prompt": "Wide cinematic shot of ..."\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}"
    )

    user_msg = (
        f"Comic premise: {prompt}\n"
        f"Include cover: {include_cover}\n"
        f"Number of interior story pages: {num_pages} (each page MUST have EXACTLY {panels_per_page} sequential panels)\n"
        f"If number of interior story pages is 0, set \"pages\": [].\n"
        f"Title hint: {title_override or 'invent a thrilling 2-3 word Silver Age sci-fi comic title'}\n"
        f"Return valid JSON only."
    )

    # Only force CPU on Ollama if sd-server is already live on :1234 (so we never steal its VRAM)
    sd_already_live = False
    try:
        http_json("http://127.0.0.1:1234/sdcpp/v1/capabilities", timeout=12)
        sd_already_live = True
    except Exception:
        pass

    opts = {"temperature": 0.75, "num_predict": 1400 + num_pages * 500}
    if sd_already_live:
        opts["num_gpu"] = 0

    body = {
        "model": ollama_model,
        "stream": False,
        "format": "json",
        "options": opts,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
    }
    if "qwen3" in ollama_model.lower():
        body["think"] = False

    try:
        resp = http_json(f"{OLLAMA_URL}/api/chat", body, timeout=440)
    except Exception as e:
        raise RuntimeError(f"Ollama script generation failed: {e}") from e
    finally:
        try:
            http_json(f"{OLLAMA_URL}/api/generate", {"model": ollama_model, "keep_alive": 0}, timeout=15)
            time.sleep(3)
        except Exception:
            pass

    raw = (resp.get("message") or {}).get("content", "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    script = json.loads(raw)

    title = (title_override or script.get("title") or "COSMIC ENCOUNTER").strip().upper()
    script["title"] = title
    script["issue_number"] = issue_num
    script["price_badge"] = "12¢"
    script["include_cover"] = include_cover
    script["original_prompt"] = prompt
    script["style_desc"] = style_desc
    script["ollama_model"] = ollama_model

    if include_cover:
        cp = str(script.get("cover_prompt") or prompt).strip()
        script["cover_prompt"] = (
            f"{cp}, heroic vertical comic book cover composition with clear open sky space along the top "
            f"quarter, {style_desc}"
        )
        script["cover_tagline"] = str(script.get("cover_tagline") or "AN UNFORGETTABLE FIRST ENCOUNTER!").strip().upper()

    pages = script.get("pages") or []
    if num_pages > 0 and len(pages) < num_pages:
        raise RuntimeError(f"Ollama returned {len(pages)} pages instead of {num_pages}")
    pages = pages[:num_pages]

    for p_idx, page in enumerate(pages, start=1):
        page["page_number"] = p_idx
        panels = (page.get("panels") or [])[:panels_per_page]
        while len(panels) < panels_per_page:
            panels.append({
                "panel_number": len(panels) + 1,
                "caption": "",
                "bubbles": [],
                "image_prompt": f"{prompt}, dramatic continuation shot",
            })
        for idx, panel in enumerate(panels, start=1):
            panel["panel_number"] = idx
            panel["caption"] = str(panel.get("caption") or "").strip().upper()
            bubbles = []
            for b in (panel.get("bubbles") or [])[:2]:
                txt = str(b.get("text") or "").strip().upper()
                if not txt:
                    continue
                side = str(b.get("side") or ("left" if len(bubbles) == 0 else "right")).lower().strip()
                if side not in ("left", "right"):
                    side = "left" if len(bubbles) == 0 else "right"
                bubbles.append({
                    "speaker": str(b.get("speaker") or "").strip(),
                    "side": side,
                    "text": txt,
                })
            # Ensure two bubbles don't sit on the exact same side
            if len(bubbles) == 2 and bubbles[0]["side"] == bubbles[1]["side"]:
                bubbles[1]["side"] = "right" if bubbles[0]["side"] == "left" else "left"
            panel["bubbles"] = bubbles

            ip = str(panel.get("image_prompt") or prompt).strip()
            panel["image_prompt"] = f"{ip}, {style_desc}"
        page["panels"] = panels

    script["pages"] = pages
    return script


# ---------------------------------------------------------------------------
# Stage 2: Vulkan FLUX.2-klein-4B Art Generation
# ---------------------------------------------------------------------------
class FluxBackend:
    """Reuses live :1234 sd-server if available, otherwise runs a temporary one."""

    def __init__(self, work_dir: Path, temp_port: int = 1240, reuse_url: str = "http://127.0.0.1:1234"):
        self.work_dir = work_dir
        self.temp_port = temp_port
        self.reuse_url = reuse_url.rstrip("/")
        self.base_url = None
        self.proc = None
        self.log_file = None

    def __enter__(self):
        # Check if user's FLUX.2 Studio server is already running & warm on :1234
        try:
            http_json(f"{self.reuse_url}/sdcpp/v1/capabilities", timeout=4)
            self.base_url = self.reuse_url
            log(f"Stage 2/3: Reusing already-running warm FLUX.2 Vulkan server at {self.base_url}!")
            return self
        except Exception:
            pass

        log(f"Stage 2/3: Starting temporary Vulkan sd-server on 127.0.0.1:{self.temp_port}...")
        log_path = self.work_dir / "sd_server.log"
        self.log_file = log_path.open("wb")
        self.proc = subprocess.Popen(
            [
                str(SD_SERVER_BIN),
                "--listen-ip", "127.0.0.1",
                "--listen-port", str(self.temp_port),
                "--diffusion-model", str(MODEL_DIR / "flux-2-klein-4b-Q4_0.gguf"),
                "--llm", str(MODEL_DIR / "Qwen3-4B-Q4_K_M.gguf"),
                "--vae", str(MODEL_DIR / "full_encoder_small_decoder.safetensors"),
                "--cfg-scale", "1.0",
                "--steps", "4",
                "-W", "512", "-H", "512",
                "-t", "4",
                "--backend", "te=cpu,diffusion=vulkan0,vae=vulkan0",
                "--params-backend", "cpu",
                "--offload-to-cpu",
                "--vae-tiling",
            ],
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        self.base_url = f"http://127.0.0.1:{self.temp_port}"
        for _ in range(90):
            if self.proc.poll() is not None:
                raise RuntimeError(f"Temporary sd-server exited unexpectedly (see {log_path})")
            try:
                http_json(f"{self.base_url}/sdcpp/v1/capabilities", timeout=4)
                return self
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("Timed out waiting for temporary sd-server")

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None:
            log("Stopping temporary Vulkan sd-server...")
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        if self.log_file is not None:
            self.log_file.close()

    def generate(self, prompt: str, width: int, height: int, seed: int, out_path: Path, label: str, steps: int = 4) -> float:
        log(f"  [{label}] Generating {width}x{height} (seed {seed})...")
        payload = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "seed": seed,
            "batch_count": 1,
            "preview": "none",
            "output_format": "png",
            "sample_params": {
                "sample_steps": steps,
                "guidance": {"txt_cfg": 1.0},
            },
        }
        sub = http_json(f"{self.base_url}/sdcpp/v1/img_gen", payload, timeout=30)
        poll_url = f"{self.base_url}{sub['poll_url']}"
        t0 = time.time()
        last = ""
        while True:
            time.sleep(2.5)
            job = http_json(poll_url, timeout=300)
            st = job.get("status")
            p = job.get("progress") or {}
            note = f"{p.get('stage')} {p.get('completed')}/{p.get('total')}"
            if note != last:
                log(f"    [{time.time() - t0:5.1f}s] {st}: {note}")
                last = note
            if st == "completed":
                b64 = job["result"]["images"][0]["b64_json"]
                out_path.write_bytes(base64.b64decode(b64))
                el = round(
                    (job["completed"] - job["started"]) / 1000.0
                    if job.get("started") and job.get("completed")
                    else (time.time() - t0),
                    2,
                )
                log(f"    ✓ Saved {out_path.name} in {el}s")
                return el
            if st in ("failed", "cancelled"):
                raise RuntimeError(f"{label} failed: {job.get('error')}")


def panel_specs_for_page(page_num: int):
    """
    Returns 4 panel layout rectangles (x1, y1, x2, y2) on 1200x1800 canvas
    plus optimal FLUX generation dimensions (gen_w, gen_h).
    Alternates layouts on odd/even pages for authentic comic pacing.
    """
    m = 42  # outer page margin
    g = 22  # gutter between panels
    full_w = PAGE_W - 2 * m  # 1116
    half_w = (full_w - g) // 2  # 547

    if page_num % 2 == 1:
        # Layout A: Wide Top -> 2 Middle -> Wide Bottom
        r1_h, r2_h, r3_h = 530, 560, 550
        y1 = m
        y2 = y1 + r1_h + g
        y3 = y2 + r2_h + g
        return [
            {"rect": (m, y1, m + full_w, y1 + r1_h), "gen_w": 640, "gen_h": 384},
            {"rect": (m, y2, m + half_w, y2 + r2_h), "gen_w": 512, "gen_h": 512},
            {"rect": (m + half_w + g, y2, m + full_w, y2 + r2_h), "gen_w": 512, "gen_h": 512},
            {"rect": (m, y3, m + full_w, y3 + r3_h), "gen_w": 640, "gen_h": 384},
        ]
    else:
        # Layout B: 2 Top -> Wide Middle -> Wide Bottom
        r1_h, r2_h, r3_h = 550, 540, 550
        y1 = m
        y2 = y1 + r1_h + g
        y3 = y2 + r2_h + g
        return [
            {"rect": (m, y1, m + half_w, y1 + r1_h), "gen_w": 512, "gen_h": 512},
            {"rect": (m + half_w + g, y1, m + full_w, y1 + r1_h), "gen_w": 512, "gen_h": 512},
            {"rect": (m, y2, m + full_w, y2 + r2_h), "gen_w": 640, "gen_h": 384},
            {"rect": (m, y3, m + full_w, y3 + r3_h), "gen_w": 640, "gen_h": 384},
        ]


# ---------------------------------------------------------------------------
# Stage 3: 1960s Vintage Comic Page & Cover Typesetter (Pillow)
# ---------------------------------------------------------------------------
def make_vintage_paper(w: int, h: int, seed: int = 7) -> Image.Image:
    """Warm aged 1960s newsprint canvas with subtle organic grain & edge wear."""
    base = Image.new("RGB", (w, h), (243, 234, 211))
    rng = random.Random(seed)
    # Lightweight subtle grain via downscaled noise upsampled softly
    nw, nh = w // 4, h // 4
    noise = Image.new("L", (nw, nh))
    noise.putdata([rng.randint(236, 255) for _ in range(nw * nh)])
    noise = noise.resize((w, h), Image.Resampling.BILINEAR)
    base_rgb = Image.composite(base, Image.new("RGB", (w, h), (226, 213, 184)), noise)

    # Soft aged border tint
    draw = ImageDraw.Draw(base_rgb)
    for i in range(18):
        col = (224 + i, 212 + i, 185 + i)
        draw.rectangle([i, i, w - 1 - i, h - 1 - i], outline=col)
    return base_rgb


def fit_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_w, src_h = img.size
    scale = max(target_w / src_w, target_h / src_h)
    new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines = []
    cur = words[0]
    for w in words[1:]:
        test = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_w:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def measure_lines(draw: ImageDraw.ImageDraw, lines: list[str], font: ImageFont.FreeTypeFont, line_gap: int = 4):
    max_w = 0
    total_h = 0
    line_heights = []
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        lw = bb[2] - bb[0]
        lh = bb[3] - bb[1]
        max_w = max(max_w, lw)
        line_heights.append(lh)
        total_h += lh
    if len(lines) > 1:
        total_h += line_gap * (len(lines) - 1)
    return max_w, total_h, line_heights


def draw_caption_box(draw: ImageDraw.ImageDraw, panel_rect: tuple[int, int, int, int], text: str, bottom: bool = False):
    if not text:
        return 0
    x1, y1, x2, y2 = panel_rect
    pw = x2 - x1
    max_text_w = min(int(pw * 0.72), 540)
    font = load_font(FONT_CAPTION, 23)
    lines = wrap_text(draw, text, font, max_text_w)
    if len(lines) > 3:
        font = load_font(FONT_CAPTION, 19)
        lines = wrap_text(draw, text, font, max_text_w)

    tw, th, lhs = measure_lines(draw, lines, font, line_gap=5)
    pad_x, pad_y = 16, 11
    bw = tw + pad_x * 2
    bh = th + pad_y * 2

    bx1 = x1 + 14
    by1 = (y2 - bh - 14) if bottom else (y1 + 14)
    bx2 = bx1 + bw
    by2 = by1 + bh

    # Drop shadow + vintage yellow box + black ink outline
    draw.rectangle([bx1 + 4, by1 + 4, bx2 + 4, by2 + 4], fill=(20, 20, 20))
    draw.rectangle([bx1, by1, bx2, by2], fill=(255, 229, 98), outline=(15, 15, 15), width=3)

    cy = by1 + pad_y
    for ln, lh in zip(lines, lhs):
        draw.text((bx1 + pad_x, cy), ln, font=font, fill=(15, 15, 15))
        cy += lh + 5
    return bh + 22


def draw_speech_bubble(
    draw: ImageDraw.ImageDraw,
    panel_rect: tuple[int, int, int, int],
    text: str,
    side: str = "left",
    top_offset: int = 14,
):
    if not text:
        return
    x1, y1, x2, y2 = panel_rect
    pw = x2 - x1
    ph = y2 - y1

    max_bubble_w = min(int(pw * 0.48), 450) if pw > 700 else min(int(pw * 0.72), 360)
    font_size = 24
    font = load_font(FONT_DIALOGUE, font_size)
    lines = wrap_text(draw, text, font, max_bubble_w - 36)
    while len(lines) > 4 and font_size > 17:
        font_size -= 2
        font = load_font(FONT_DIALOGUE, font_size)
        lines = wrap_text(draw, text, font, max_bubble_w - 36)

    tw, th, lhs = measure_lines(draw, lines, font, line_gap=5)
    pad_x, pad_y = 22, 16
    bw = max(130, tw + pad_x * 2)
    bh = max(56, th + pad_y * 2)

    margin = 16
    if side == "right":
        bx2 = x2 - margin
        bx1 = max(x1 + margin, bx2 - bw)
    else:
        bx1 = x1 + margin
        bx2 = min(x2 - margin, bx1 + bw)
    by1 = y1 + top_offset
    by2 = min(y2 - 42, by1 + bh)

    # Tail pointing downward toward speaker
    cx = (bx1 + bx2) // 2
    if side == "right":
        t_base_l = cx - 8
        t_base_r = cx + 16
        t_tip = (cx - 20, min(y2 - 12, by2 + 34))
    else:
        t_base_l = cx - 16
        t_base_r = cx + 8
        t_tip = (cx + 20, min(y2 - 12, by2 + 34))

    radius = min(28, (by2 - by1) // 2)
    # Shadow
    draw.rounded_rectangle([bx1 + 3, by1 + 4, bx2 + 3, by2 + 4], radius=radius, fill=(18, 18, 18))
    # Tail outline + fill
    tail_poly = [(t_base_l, by2 - 4), (t_base_r, by2 - 4), t_tip]
    draw.polygon(tail_poly, fill=(255, 253, 245), outline=(15, 15, 15))
    # Bubble body
    draw.rounded_rectangle(
        [bx1, by1, bx2, by2],
        radius=radius,
        fill=(255, 253, 245),
        outline=(15, 15, 15),
        width=4,
    )
    # Cover interior seam where tail joins bubble
    draw.polygon([(t_base_l + 3, by2 - 6), (t_base_r - 3, by2 - 6), (t_tip[0], t_tip[1] - 6)], fill=(255, 253, 245))
    draw.line([(t_base_l, by2 - 2), t_tip], fill=(15, 15, 15), width=4)
    draw.line([(t_base_r, by2 - 2), t_tip], fill=(15, 15, 15), width=4)

    # Centered crisp text
    cy = by1 + ((by2 - by1) - th) // 2 - 2
    for ln, lh in zip(lines, lhs):
        bb = draw.textbbox((0, 0), ln, font=font)
        lw = bb[2] - bb[0]
        tx = bx1 + ((bx2 - bx1) - lw) // 2
        draw.text((tx, cy), ln, font=font, fill=(15, 15, 15))
        cy += lh + 5


def render_comic_page(page_data: dict, work_dir: Path, title: str, out_path: Path):
    page_num = page_data["page_number"]
    canvas = make_vintage_paper(PAGE_W, PAGE_H, seed=100 + page_num)
    draw = ImageDraw.Draw(canvas)
    specs = panel_specs_for_page(page_num)

    for panel, spec in zip(page_data["panels"], specs):
        rect = spec["rect"]
        x1, y1, x2, y2 = rect
        pw, ph = x2 - x1, y2 - y1
        raw_path = work_dir / panel["raw_image"]
        if raw_path.is_file():
            art = Image.open(raw_path).convert("RGB")
            art_fit = fit_crop(art, pw, ph)
            canvas.paste(art_fit, (x1, y1))
        else:
            draw.rectangle(rect, fill=(40, 44, 58))

        # Bold black comic ink panel border
        draw.rectangle(rect, outline=(15, 15, 15), width=6)

        # Narrator caption box
        cap_text = panel.get("caption", "")
        bubbles = panel.get("bubbles") or []
        cap_bottom = bool(cap_text and any(b.get("side") == "left" for b in bubbles) and pw < 700)
        cap_h = draw_caption_box(draw, rect, cap_text, bottom=cap_bottom) if cap_text else 0

        # Speech bubbles
        for b_idx, b in enumerate(bubbles):
            side = b.get("side", "left")
            if cap_text and not cap_bottom and side == "left":
                top_off = cap_h + 6
            elif len(bubbles) == 2 and b_idx == 1 and pw < 700:
                top_off = 128
            else:
                top_off = 14
            draw_speech_bubble(draw, rect, b["text"], side=side, top_offset=top_off)

    # Subtle page footer
    footer_font = load_font(FONT_BADGE, 16)
    footer = f"{title}  •  PAGE {page_num}"
    bb = draw.textbbox((0, 0), footer, font=footer_font)
    fw = bb[2] - bb[0]
    draw.text(((PAGE_W - fw) // 2, PAGE_H - 30), footer, font=footer_font, fill=(95, 84, 65))

    canvas.save(out_path, "PNG")
    log(f"  ✓ Typeset Page {page_num}: {out_path.name} ({PAGE_W}x{PAGE_H})")


def render_comic_cover(script: dict, work_dir: Path, out_path: Path):
    canvas = make_vintage_paper(PAGE_W, PAGE_H, seed=999)
    draw = ImageDraw.Draw(canvas)

    m = 36
    art_rect = (m, m, PAGE_W - m, PAGE_H - m)
    aw, ah = art_rect[2] - art_rect[0], art_rect[3] - art_rect[1]

    raw_cover = work_dir / script["cover_raw_image"]
    if raw_cover.is_file():
        art = Image.open(raw_cover).convert("RGB")
        canvas.paste(fit_crop(art, aw, ah), (art_rect[0], art_rect[1]))

    # Top dark subtle header scrim so the giant yellow title pops cleanly
    overlay = Image.new("RGBA", (PAGE_W, PAGE_H), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for dy in range(280):
        alpha = int(155 * (1.0 - dy / 280.0))
        odraw.line([(art_rect[0], art_rect[1] + dy), (art_rect[2], art_rect[1] + dy)], fill=(12, 16, 28, alpha))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    # Outer bold black cover border
    draw.rectangle(art_rect, outline=(15, 15, 15), width=7)

    # Top-left vintage Silver Age price/issue box
    bx1, by1, bx2, by2 = art_rect[0] + 18, art_rect[1] + 18, art_rect[0] + 148, art_rect[1] + 195
    draw.rectangle([bx1 + 4, by1 + 4, bx2 + 4, by2 + 4], fill=(15, 15, 15))
    draw.rectangle([bx1, by1, bx2, by2], fill=(255, 250, 232), outline=(15, 15, 15), width=4)
    draw.line([(bx1, by1 + 58), (bx2, by1 + 58)], fill=(15, 15, 15), width=3)
    draw.line([(bx1, by1 + 124), (bx2, by1 + 124)], fill=(15, 15, 15), width=3)

    f_price = load_font(FONT_BADGE, 34)
    f_small = load_font(FONT_BADGE, 18)
    f_tiny = load_font(FONT_DIALOGUE, 14)

    for text_val, fnt, y_pos in (
        (script.get("price_badge", "12¢"), f_price, by1 + 10),
        (f"NO. {script.get('issue_number', 1)}", f_small, by1 + 78),
        ("COMICS", f_tiny, by1 + 134),
        ("EDITION", f_tiny, by1 + 153),
    ):
        bb = draw.textbbox((0, 0), text_val, font=fnt)
        tw = bb[2] - bb[0]
        draw.text((bx1 + ((bx2 - bx1) - tw) // 2, y_pos), text_val, font=fnt, fill=(15, 15, 15))

    # Giant Masthead Title (auto-fits width cleanly!)
    title = script["title"]
    avail_w = art_rect[2] - (bx2 + 24) - 24
    title_size = 112
    tfont = load_font(FONT_TITLE, title_size)
    while title_size > 44:
        bb = draw.textbbox((0, 0), title, font=tfont)
        if (bb[2] - bb[0]) <= avail_w:
            break
        title_size -= 4
        tfont = load_font(FONT_TITLE, title_size)

    bb = draw.textbbox((0, 0), title, font=tfont)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx = bx2 + 24 + (avail_w - tw) // 2
    ty = art_rect[1] + 46

    # Bold retro red 3D shadow + black outline + bright yellow fill
    draw.text((tx + 8, ty + 8), title, font=tfont, fill=(195, 32, 28), stroke_width=6, stroke_fill=(15, 15, 15))
    draw.text((tx, ty), title, font=tfont, fill=(255, 224, 48), stroke_width=6, stroke_fill=(15, 15, 15))

    # Bottom teaser banner
    tagline = script.get("cover_tagline", "")
    if tagline:
        tag_font = load_font(FONT_DIALOGUE, 32)
        tag_lines = wrap_text(draw, tagline, tag_font, aw - 120)
        ttw, tth, tlhs = measure_lines(draw, tag_lines, tag_font, line_gap=6)
        bw = min(aw - 48, ttw + 52)
        bh = tth + 28
        tx1 = art_rect[0] + (aw - bw) // 2
        ty2 = art_rect[3] - 26
        ty1 = ty2 - bh
        tx2 = tx1 + bw
        draw.rectangle([tx1 + 5, ty1 + 5, tx2 + 5, ty2 + 5], fill=(15, 15, 15))
        draw.rectangle([tx1, ty1, tx2, ty2], fill=(224, 42, 36), outline=(15, 15, 15), width=4)
        cy = ty1 + 12
        for ln, lh in zip(tag_lines, tlhs):
            bb = draw.textbbox((0, 0), ln, font=tag_font)
            lw = bb[2] - bb[0]
            draw.text((tx1 + (bw - lw) // 2, cy), ln, font=tag_font, fill=(255, 246, 170))
            cy += lh + 6

    canvas.save(out_path, "PNG")
    log(f"  ✓ Typeset Comic Cover: {out_path.name} ({PAGE_W}x{PAGE_H})")


def save_to_novel_images(src_png: Path, tag: str, prompt_summary: str, extra_meta: dict) -> tuple[Path, Path]:
    """Always drops finished comic covers/pages into novel_images/ with matching metadata-*.json."""
    NOVEL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{ts}_{tag}"
    img_name = f"image-{stem}.png"
    meta_name = f"metadata-{stem}.json"
    dst_img = NOVEL_IMAGES_DIR / img_name
    dst_meta = NOVEL_IMAGES_DIR / meta_name

    img_bytes = src_png.read_bytes()
    dst_img.write_bytes(img_bytes)

    with Image.open(dst_img) as im:
        w, h = im.size

    meta = {
        "image_file": img_name,
        "metadata_file": meta_name,
        "image_path": str(dst_img),
        "metadata_path": str(dst_meta),
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": "FLUX.2-klein-4B (Q4_0) + Qwen3-4B (Q4_K_M) + comic_book_v1",
        "backend": "Vulkan0 (AMD Radeon Vega 11)",
        "prompt": prompt_summary,
        "width": w,
        "height": h,
        "steps": 4,
        "cfg_scale": 1.0,
        "file_size_bytes": len(img_bytes),
    }
    meta.update(extra_meta)
    dst_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"  ✓ Saved to novel_images/: {img_name} + {meta_name}")
    return dst_img, dst_meta


def parse_args():
    p = argparse.ArgumentParser(
        description="Automated 1960s Vintage Comic Book Cover & Page Generator (Ollama + FLUX.2-klein Vulkan + Pillow)"
    )
    p.add_argument("--prompt", type=str, help="Comic story premise")
    p.add_argument("--pages", type=int, default=1, help="Number of 4-panel interior pages (default: 1; use 0 with --cover for cover-only)")
    p.add_argument("--cover", action="store_true", help="Also generate a separate vintage Comic Book Cover page")
    p.add_argument("--title", type=str, default=None, help="Optional custom comic title (ALL CAPS)")
    p.add_argument("--issue", type=int, default=1, help="Issue number for cover badge (default: 1)")
    p.add_argument(
        "--style",
        type=str,
        default="vintage60s",
        help="Art style preset (vintage60s, cartoon, noir, cinematic) or custom style string (default: vintage60s)",
    )
    p.add_argument("--model", type=str, default="llama3.2:3b", help="Ollama model for comic script (default: llama3.2:3b)")
    p.add_argument("--seed", type=int, default=-1, help="Base seed (-1 = random)")
    p.add_argument("--steps", type=int, default=4, help="FLUX.2-klein steps (default: 4)")
    p.add_argument("--from-json", type=str, default=None, help="Resume art + lettering from an existing comic_script.json")
    p.add_argument("--reletter", type=str, default=None, help="Re-typeset pages in 1s from an existing comic_script.json (skips art)")
    p.add_argument("--script-only", action="store_true", help="Only write comic_script.json and exit")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.reletter and not args.from_json and not args.prompt:
        print('Error: Provide --prompt "..." or --from-json / --reletter path/to/comic_script.json', file=sys.stderr)
        sys.exit(1)
    if not args.reletter and not args.from_json and not args.cover and args.pages <= 0:
        print("Error: Specify --pages N (>=1) and/or --cover.", file=sys.stderr)
        sys.exit(1)

    t0 = time.time()
    style_desc = STYLE_PRESETS.get(args.style.lower().strip(), args.style)
    base_seed = random.randint(1000, 2000000000) if args.seed < 0 else args.seed

    if args.reletter:
        script_path = Path(args.reletter).resolve()
        work_dir = script_path.parent
        script = json.loads(script_path.read_text(encoding="utf-8"))
        log(f"Re-lettering from {script_path} (title: {script.get('title')})...")
    else:
        if args.from_json:
            script_path = Path(args.from_json).resolve()
            work_dir = script_path.parent
            script = json.loads(script_path.read_text(encoding="utf-8"))
            base_seed = script.get("base_seed", base_seed)
            log(f"Resuming from {script_path} (title: {script.get('title')})...")
        else:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            work_dir = COMICS_ROOT / f"{ts}_{slugify(args.prompt)}"
            work_dir.mkdir(parents=True, exist_ok=True)
            script = generate_comic_script(
                prompt=args.prompt,
                num_pages=max(0, args.pages),
                include_cover=args.cover,
                style_desc=style_desc,
                ollama_model=args.model,
                issue_num=args.issue,
                title_override=args.title,
            )
            script["base_seed"] = base_seed
            script["created_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
            script_path = work_dir / "comic_script.json"
            script_path.write_text(json.dumps(script, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            log(f"  ✓ Title: {script['title']} | Cover: {script['include_cover']} | Pages: {len(script['pages'])}")
            for pg in script["pages"]:
                for pn in pg["panels"]:
                    bubs = " | ".join(f"{b['speaker']}: \"{b['text']}\"" for b in pn["bubbles"])
                    log(f"    P{pg['page_number']}.{pn['panel_number']}: {pn['caption']} {bubs}".strip())

            if args.script_only:
                log(f"Script-only complete. Edit {script_path} and re-run with --from-json.")
                return

        # Stage 2: Generate any missing raw clean art panels via Vulkan FLUX.2-klein
        seed_cursor = base_seed
        with FluxBackend(work_dir) as flux:
            if script.get("include_cover"):
                cover_raw = work_dir / "raw_cover.png"
                script["cover_raw_image"] = cover_raw.name
                script["cover_seed"] = seed_cursor
                if not cover_raw.is_file():
                    flux.generate(
                        prompt=script["cover_prompt"],
                        width=512,
                        height=768,
                        seed=seed_cursor,
                        out_path=cover_raw,
                        label="Cover Art",
                        steps=args.steps,
                    )
                seed_cursor += 1

            for pg in script["pages"]:
                specs = panel_specs_for_page(pg["page_number"])
                for pn, spec in zip(pg["panels"], specs):
                    raw_name = f"raw_p{pg['page_number']:02d}_panel{pn['panel_number']:02d}.png"
                    raw_path = work_dir / raw_name
                    pn["raw_image"] = raw_name
                    pn["seed"] = seed_cursor
                    if not raw_path.is_file():
                        flux.generate(
                            prompt=pn["image_prompt"],
                            width=spec["gen_w"],
                            height=spec["gen_h"],
                            seed=seed_cursor,
                            out_path=raw_path,
                            label=f"Page {pg['page_number']} Panel {pn['panel_number']}/4",
                            steps=args.steps,
                        )
                    seed_cursor += 1

        script_path.write_text(json.dumps(script, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Stage 3: Typeset vintage comic pages + cover & save to novel_images/ with metadata-*.json
    log("Stage 3/3: Typesetting 1960s comic pages & saving to novel_images/...")
    rendered_pages: list[Path] = []
    saved_novel_outputs: list[tuple[Path, Path]] = []

    if script.get("include_cover"):
        cover_out = work_dir / "comic_cover.png"
        render_comic_cover(script, work_dir, cover_out)
        rendered_pages.append(cover_out)
        img_p, meta_p = save_to_novel_images(
            cover_out,
            tag="comic_cover",
            prompt_summary=f"[COMIC COVER: {script['title']}] {script.get('original_prompt', '')}",
            extra_meta={
                "comic_type": "cover",
                "comic_title": script["title"],
                "issue_number": script.get("issue_number", 1),
                "cover_tagline": script.get("cover_tagline", ""),
                "seed": script.get("cover_seed", script.get("base_seed")),
                "comic_script_path": str(script_path),
            },
        )
        saved_novel_outputs.append((img_p, meta_p))

    for pg in script["pages"]:
        pnum = pg["page_number"]
        page_out = work_dir / f"comic_page_{pnum:02d}.png"
        render_comic_page(pg, work_dir, script["title"], page_out)
        rendered_pages.append(page_out)
        dialogue_lines = []
        for pn in pg["panels"]:
            if pn.get("caption"):
                dialogue_lines.append(pn["caption"])
            for b in pn.get("bubbles") or []:
                dialogue_lines.append(f"{b.get('speaker', '')}: {b.get('text', '')}".strip(": "))
        img_p, meta_p = save_to_novel_images(
            page_out,
            tag=f"comic_p{pnum:02d}",
            prompt_summary=f"[COMIC PAGE {pnum}: {script['title']}] " + " / ".join(dialogue_lines),
            extra_meta={
                "comic_type": "page",
                "comic_title": script["title"],
                "page_number": pnum,
                "seed": script.get("base_seed"),
                "panels": pg["panels"],
                "comic_script_path": str(script_path),
            },
        )
        saved_novel_outputs.append((img_p, meta_p))

    # Build combined multi-page PDF inside work_dir
    pdf_path = work_dir / f"{slugify(script['title'])}_issue{script.get('issue_number', 1)}.pdf"
    if rendered_pages:
        pil_pages = [Image.open(p).convert("RGB") for p in rendered_pages]
        pil_pages[0].save(pdf_path, "PDF", resolution=150.0, save_all=True, append_images=pil_pages[1:])
        for im in pil_pages:
            im.close()
        log(f"  ✓ Saved PDF comic book: {pdf_path}")

    total_s = round(time.time() - t0, 1)
    print("\n" + "=" * 64)
    print(f"  COMIC COMPLETE in {total_s}s!  Title: {script['title']}")
    print(f"  Project folder: {work_dir}")
    print(f"  Editable script: {script_path}")
    print(f"  PDF Comic Book:  {pdf_path}")
    print("  Saved in novel_images/ (ready on phone LAN :5000!):")
    for ip, mp in saved_novel_outputs:
        print(f"    - {ip.name}  +  {mp.name}")
    print("=" * 64)


if __name__ == "__main__":
    main()
