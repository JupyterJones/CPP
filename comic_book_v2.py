#!/usr/bin/env python3
"""
comic_book_v2.py — Face-Aware Vintage Comic Book Page & Cover Generator
=======================================================================
Upgrades comic_book_v1.py (kept read-only as baseline) with:
  1. Bottom-anchored speech bubbles (valign="bottom") with crisp upward-pointing
     comic tails, plus horizontal "center" placement and optional tail_dir / x_pct / y_pct.
  2. Automatic OpenCV face-box avoidance: detects character faces on each fitted
     panel and slides/anchors bubbles into clean open space instead of covering eyes.
  3. Narrow-panel 2-bubble fix: bubble #2 defaults to bottom-anchored (upward tail)
     instead of dropping into eye-level middle (top_off=128).
  4. Preserves comic_outro.png inside the combined PDF on --reletter.
  5. Optional --no-novel-images flag for clean --reletter iterations.

Usage:
  ./comic_book_v2.py --reletter /home/jack/Desktop/CPP/comics/<folder>/comic_script.json --no-novel-images
  ./comic_book_v2.py --from-json /home/jack/Desktop/CPP/comics/<folder>/comic_script.json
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

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except Exception:
    cv2 = None
    np = None
    HAS_CV2 = False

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
        "style 3D computer-animated aesthetic, expressive characters with large eyes, rounded proportions, "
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

_FACE_CASCADES = None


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
# Face Detection Helper (OpenCV Haar Cascades — frontal + left/right profile)
# ---------------------------------------------------------------------------
def _get_face_cascades():
    global _FACE_CASCADES
    if _FACE_CASCADES is not None:
        return _FACE_CASCADES
    if not HAS_CV2:
        _FACE_CASCADES = []
        return _FACE_CASCADES
    hdir = getattr(cv2.data, "haarcascades", "")
    cascades = []
    for name, allow_flip in (
        ("haarcascade_frontalface_alt2.xml", False),
        ("haarcascade_profileface.xml", True),
    ):
        p = os.path.join(hdir, name)
        if os.path.isfile(p):
            clf = cv2.CascadeClassifier(p)
            if not clf.empty():
                cascades.append((clf, allow_flip))
    _FACE_CASCADES = cascades
    return _FACE_CASCADES


def rect_intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def detect_face_boxes(art_rgb: Image.Image) -> list[tuple[int, int, int, int]]:
    """
    Detects padded face rectangles in panel-local pixel coordinates (x1, y1, x2, y2).
    Safe no-op returning [] if OpenCV is unavailable.
    """
    cascades = _get_face_cascades()
    if not cascades or np is None:
        return []
    arr = np.array(art_rgb)
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    min_dim = max(36, int(min(w, h) * 0.10))

    raw_boxes: list[tuple[int, int, int, int]] = []
    for clf, allow_flip in cascades:
        hits = clf.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(min_dim, min_dim))
        for (fx, fy, fw, fh) in hits:
            raw_boxes.append((int(fx), int(fy), int(fx + fw), int(fy + fh)))
        if allow_flip:
            flipped = cv2.flip(gray, 1)
            fhits = clf.detectMultiScale(flipped, scaleFactor=1.08, minNeighbors=4, minSize=(min_dim, min_dim))
            for (fx, fy, fw, fh) in fhits:
                rx1 = w - int(fx + fw)
                rx2 = w - int(fx)
                raw_boxes.append((rx1, int(fy), rx2, int(fy + fh)))

    # Merge heavily overlapping detections and add forehead/eye safety padding
    merged: list[tuple[int, int, int, int]] = []
    for box in raw_boxes:
        placed = False
        for i, mb in enumerate(merged):
            inter = rect_intersection_area(box, mb)
            a1 = (box[2] - box[0]) * (box[3] - box[1])
            a2 = (mb[2] - mb[0]) * (mb[3] - mb[1])
            if inter > 0.35 * min(a1, a2):
                merged[i] = (
                    min(box[0], mb[0]),
                    min(box[1], mb[1]),
                    max(box[2], mb[2]),
                    max(box[3], mb[3]),
                )
                placed = True
                break
        if not placed:
            merged.append(box)

    padded: list[tuple[int, int, int, int]] = []
    for (x1, y1, x2, y2) in merged:
        bw = x2 - x1
        bh = y2 - y1
        px1 = max(0, int(x1 - bw * 0.12))
        py1 = max(0, int(y1 - bh * 0.22))  # protect forehead & hair-line above eyes
        px2 = min(w, int(x2 + bw * 0.12))
        py2 = min(h, int(y2 + bh * 0.10))
        padded.append((px1, py1, px2, py2))
    return padded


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
                if side not in ("left", "right", "center"):
                    side = "left" if len(bubbles) == 0 else "right"
                bubbles.append({
                    "speaker": str(b.get("speaker") or "").strip(),
                    "side": side,
                    "text": txt,
                })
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
    m = 42
    g = 22
    full_w = PAGE_W - 2 * m  # 1116
    half_w = (full_w - g) // 2  # 547

    if page_num % 2 == 1:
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
# Stage 3: Face-Aware 1960s Vintage Comic Page & Cover Typesetter (Pillow)
# ---------------------------------------------------------------------------
def make_vintage_paper(w: int, h: int, seed: int = 7) -> Image.Image:
    base = Image.new("RGB", (w, h), (243, 234, 211))
    rng = random.Random(seed)
    nw, nh = w // 4, h // 4
    noise = Image.new("L", (nw, nh))
    noise.putdata([rng.randint(236, 255) for _ in range(nw * nh)])
    noise = noise.resize((w, h), Image.Resampling.BILINEAR)
    base_rgb = Image.composite(base, Image.new("RGB", (w, h), (226, 213, 184)), noise)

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


def draw_caption_box(
    draw: ImageDraw.ImageDraw,
    panel_rect: tuple[int, int, int, int],
    text: str,
    bottom: bool = False,
) -> tuple[int, tuple[int, int, int, int] | None]:
    if not text:
        return 0, None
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

    draw.rectangle([bx1 + 4, by1 + 4, bx2 + 4, by2 + 4], fill=(20, 20, 20))
    draw.rectangle([bx1, by1, bx2, by2], fill=(255, 229, 98), outline=(15, 15, 15), width=3)

    cy = by1 + pad_y
    for ln, lh in zip(lines, lhs):
        draw.text((bx1 + pad_x, cy), ln, font=font, fill=(15, 15, 15))
        cy += lh + 5
    local_rect = (bx1 - x1, by1 - y1, bx2 - x1, by2 - y1)
    return bh + 22, local_rect


def measure_speech_bubble(draw: ImageDraw.ImageDraw, pw: int, text: str):
    max_bubble_w = min(int(pw * 0.44), 430) if pw > 700 else min(int(pw * 0.72), 360)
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
    return bw, bh, lines, lhs, font, th


def _clamp_box(lx1: int, ly1: int, bw: int, bh: int, pw: int, ph: int, margin: int = 16) -> tuple[int, int, int, int]:
    lx1 = max(margin, min(pw - margin - bw, lx1))
    ly1 = max(12, min(ph - 14 - bh, ly1))
    return (lx1, ly1, lx1 + bw, ly1 + bh)


def choose_bubble_placement(
    pw: int,
    ph: int,
    bw: int,
    bh: int,
    bubble: dict,
    b_idx: int,
    num_bubbles: int,
    cap_local: tuple[int, int, int, int] | None,
    occupied_local: list[tuple[int, int, int, int]],
    face_boxes: list[tuple[int, int, int, int]],
    use_face_avoid: bool = True,
) -> tuple[tuple[int, int, int, int], str, str]:
    """
    Chooses clean panel-local (lx1, ly1, lx2, ly2), valign ('top'|'bottom'), and tail_dir ('left'|'right'|'center').
    Honors explicit overrides in bubble JSON: valign, side ('left'|'right'|'center'), x_pct, y_pct, tail_dir.
    """
    margin = 16
    side = str(bubble.get("side") or "left").lower().strip()
    if side not in ("left", "right", "center"):
        side = "left"

    explicit_valign = str(bubble.get("valign") or "").lower().strip()
    explicit_tail = str(bubble.get("tail_dir") or "").lower().strip()
    x_pct = bubble.get("x_pct")
    y_pct = bubble.get("y_pct")

    def x_for_anchor(anchor: str) -> int:
        if anchor == "left":
            return margin
        if anchor == "right":
            return pw - margin - bw
        if anchor == "center":
            return (pw - bw) // 2
        if anchor == "center-left":
            return max(margin, int(pw * 0.38 - bw * 0.5))
        if anchor == "center-right":
            return min(pw - margin - bw, int(pw * 0.62 - bw * 0.5))
        return margin

    def top_y_for_x(lx1: int) -> int:
        y = 14
        if cap_local is not None and cap_local[1] < ph // 2:
            # If horizontally overlapping a top caption, place cleanly right below it
            if not (lx1 + bw <= cap_local[0] - 8 or lx1 >= cap_local[2] + 8):
                y = cap_local[3] + 10
        return y

    def bot_y_for_x(lx1: int) -> int:
        y = ph - bh - 14
        if cap_local is not None and cap_local[1] >= ph // 2:
            if not (lx1 + bw <= cap_local[0] - 8 or lx1 >= cap_local[2] + 8):
                y = cap_local[1] - bh - 10
        return y

    # Explicit manual x_pct / y_pct override
    if x_pct is not None or y_pct is not None:
        lx1 = int((pw - bw) * float(x_pct)) if x_pct is not None else x_for_anchor(side)
        if y_pct is not None:
            ly1 = int((ph - bh) * float(y_pct))
            valign = explicit_valign if explicit_valign in ("top", "bottom") else ("bottom" if float(y_pct) >= 0.55 else "top")
        else:
            valign = explicit_valign if explicit_valign in ("top", "bottom") else "top"
            ly1 = bot_y_for_x(lx1) if valign == "bottom" else top_y_for_x(lx1)
        box = _clamp_box(lx1, ly1, bw, bh, pw, ph, margin)
        tdir = explicit_tail if explicit_tail in ("left", "right", "center") else ("left" if side == "right" else "right")
        return box, valign, tdir

    # Explicit valign override without x_pct/y_pct
    if explicit_valign in ("top", "bottom"):
        lx1 = x_for_anchor(side)
        ly1 = bot_y_for_x(lx1) if explicit_valign == "bottom" else top_y_for_x(lx1)
        box = _clamp_box(lx1, ly1, bw, bh, pw, ph, margin)
        if explicit_tail in ("left", "right", "center"):
            tdir = explicit_tail
        elif side == "center":
            tdir = "left" if b_idx == 0 else "right"
        else:
            tdir = "left" if side == "right" else "right"
        return box, explicit_valign, tdir

    # Automatic Smart Candidate Scoring
    # On narrow panels (pw < 700) with 2 bubbles, bubble #2 ALWAYS prefers bottom so it never sits at eye-level!
    candidates: list[tuple[str, str, int]] = []  # (anchor, valign, base_penalty)
    other_side = "right" if side == "left" else "left"

    if pw < 700 and num_bubbles == 2 and b_idx == 1:
        candidates = [
            (side, "bottom", 0),
            (other_side, "bottom", 12),
            ("center", "bottom", 14),
            (side, "top", 60),
        ]
    elif pw >= 700:
        # Wide panels: prefer speaker's top side, then adjacent open center-top, then bottom
        adj_center = "center-left" if side == "left" else "center-right"
        candidates = [
            (side, "top", 0),
            (adj_center, "top", 8),
            ("center", "top", 14),
            (side, "bottom", 24),
            (adj_center, "bottom", 30),
            ("center", "bottom", 36),
            (other_side, "top", 45),
        ]
    else:
        # Narrow single-bubble (or bubble #1 of 2): prefer top on side, then bottom on side
        candidates = [
            (side, "top", 0),
            ("center", "top", 6),
            (other_side, "top", 10),
            (side, "bottom", 22),
            ("center", "bottom", 26),
        ]

    best = None
    best_score = 10**12

    for anchor, valign, base_pen in candidates:
        lx1 = x_for_anchor(anchor)
        ly1 = bot_y_for_x(lx1) if valign == "bottom" else top_y_for_x(lx1)
        box = _clamp_box(lx1, ly1, bw, bh, pw, ph, margin)

        # Inflated box for tail clearance against captions / other bubbles
        pad_box = (box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8)
        score = float(base_pen)

        # Strictly avoid overlapping already-placed bubbles or caption
        for occ in occupied_local:
            ov = rect_intersection_area(pad_box, occ)
            if ov > 0:
                score += 1_000_000.0 + ov * 50.0

        # Heavily penalize overlapping any detected face box!
        if use_face_avoid and face_boxes:
            for fb in face_boxes:
                fov = rect_intersection_area(box, fb)
                if fov > 0:
                    score += 500.0 + fov * 2.5

        if score < best_score:
            best_score = score
            best = (box, valign, anchor)

    assert best is not None
    box, valign, chosen_anchor = best

    if explicit_tail in ("left", "right", "center"):
        tdir = explicit_tail
    else:
        # Aim tail naturally toward the speaker's side (e.g. if bubble slid center to avoid a left-side face, point LEFT!)
        bcx = (box[0] + box[2]) // 2
        if side == "left" and chosen_anchor in ("center", "center-left", "center-right", "right"):
            tdir = "left"
        elif side == "right" and chosen_anchor in ("center", "center-left", "center-right", "left"):
            tdir = "right"
        elif face_boxes:
            # Find closest face horizontally on speaker's half
            target_x = pw * (0.25 if side == "left" else (0.75 if side == "right" else 0.5))
            nearest = min(face_boxes, key=lambda fb: abs(((fb[0] + fb[2]) / 2.0) - target_x))
            fcx = (nearest[0] + nearest[2]) / 2.0
            if fcx < bcx - 24:
                tdir = "left"
            elif fcx > bcx + 24:
                tdir = "right"
            else:
                tdir = "center"
        else:
            tdir = "left" if side == "right" else "right"

    return box, valign, tdir


def draw_speech_bubble(
    draw: ImageDraw.ImageDraw,
    panel_rect: tuple[int, int, int, int],
    local_box: tuple[int, int, int, int],
    lines: list[str],
    lhs: list[int],
    font: ImageFont.FreeTypeFont,
    th: int,
    valign: str = "top",
    tail_dir: str = "right",
):
    x1, y1, x2, y2 = panel_rect
    bx1 = x1 + local_box[0]
    by1 = y1 + local_box[1]
    bx2 = x1 + local_box[2]
    by2 = y1 + local_box[3]

    bw = bx2 - bx1
    bh = by2 - by1
    cx = (bx1 + bx2) // 2

    # Compute tail geometry (downward for top bubbles, upward for bottom bubbles)
    if tail_dir == "left":
        base_cx = max(bx1 + 36, min(bx2 - 36, bx1 + int(bw * 0.30)))
        t_base_l = base_cx - 10
        t_base_r = base_cx + 14
        tip_dx = -24
    elif tail_dir == "right":
        base_cx = max(bx1 + 36, min(bx2 - 36, bx1 + int(bw * 0.70)))
        t_base_l = base_cx - 14
        t_base_r = base_cx + 10
        tip_dx = 24
    else:
        t_base_l = cx - 12
        t_base_r = cx + 12
        tip_dx = 0

    radius = min(28, max(12, bh // 2))

    # Drop shadow
    draw.rounded_rectangle([bx1 + 3, by1 + 4, bx2 + 3, by2 + 4], radius=radius, fill=(18, 18, 18))

    if valign == "bottom":
        # Upward-pointing tail from top edge of bubble
        t_tip = (max(x1 + 14, min(x2 - 14, (t_base_l + t_base_r) // 2 + tip_dx)), max(y1 + 12, by1 - 30))
        tail_poly = [(t_base_l, by1 + 4), (t_base_r, by1 + 4), t_tip]
        draw.polygon(tail_poly, fill=(255, 253, 245), outline=(15, 15, 15))
        draw.rounded_rectangle(
            [bx1, by1, bx2, by2],
            radius=radius,
            fill=(255, 253, 245),
            outline=(15, 15, 15),
            width=4,
        )
        # Cover interior seam where upward tail joins bubble
        draw.polygon([(t_base_l + 3, by1 + 6), (t_base_r - 3, by1 + 6), (t_tip[0], t_tip[1] + 6)], fill=(255, 253, 245))
        draw.line([(t_base_l, by1 + 2), t_tip], fill=(15, 15, 15), width=4)
        draw.line([(t_base_r, by1 + 2), t_tip], fill=(15, 15, 15), width=4)
    else:
        # Downward-pointing tail from bottom edge of bubble
        t_tip = (max(x1 + 14, min(x2 - 14, (t_base_l + t_base_r) // 2 + tip_dx)), min(y2 - 12, by2 + 30))
        tail_poly = [(t_base_l, by2 - 4), (t_base_r, by2 - 4), t_tip]
        draw.polygon(tail_poly, fill=(255, 253, 245), outline=(15, 15, 15))
        draw.rounded_rectangle(
            [bx1, by1, bx2, by2],
            radius=radius,
            fill=(255, 253, 245),
            outline=(15, 15, 15),
            width=4,
        )
        # Cover interior seam where downward tail joins bubble
        draw.polygon([(t_base_l + 3, by2 - 6), (t_base_r - 3, by2 - 6), (t_tip[0], t_tip[1] - 6)], fill=(255, 253, 245))
        draw.line([(t_base_l, by2 - 2), t_tip], fill=(15, 15, 15), width=4)
        draw.line([(t_base_r, by2 - 2), t_tip], fill=(15, 15, 15), width=4)

    # Centered crisp comic text
    cy = by1 + (bh - th) // 2 - 2
    for ln, lh in zip(lines, lhs):
        bb = draw.textbbox((0, 0), ln, font=font)
        lw = bb[2] - bb[0]
        tx = bx1 + (bw - lw) // 2
        draw.text((tx, cy), ln, font=font, fill=(15, 15, 15))
        cy += lh + 5


def render_comic_page(page_data: dict, work_dir: Path, title: str, out_path: Path, use_face_avoid: bool = True):
    page_num = page_data["page_number"]
    canvas = make_vintage_paper(PAGE_W, PAGE_H, seed=100 + page_num)
    draw = ImageDraw.Draw(canvas)
    specs = panel_specs_for_page(page_num)

    for panel, spec in zip(page_data["panels"], specs):
        rect = spec["rect"]
        x1, y1, x2, y2 = rect
        pw, ph = x2 - x1, y2 - y1
        raw_path = work_dir / panel["raw_image"]
        face_boxes: list[tuple[int, int, int, int]] = []
        if raw_path.is_file():
            art = Image.open(raw_path).convert("RGB")
            art_fit = fit_crop(art, pw, ph)
            canvas.paste(art_fit, (x1, y1))
            if use_face_avoid:
                face_boxes = detect_face_boxes(art_fit)
        else:
            draw.rectangle(rect, fill=(40, 44, 58))

        # Bold black comic ink panel border
        draw.rectangle(rect, outline=(15, 15, 15), width=6)

        # Narrator caption box
        cap_text = panel.get("caption", "")
        bubbles = panel.get("bubbles") or []
        cap_bottom_override = panel.get("caption_pos")
        if cap_bottom_override == "bottom":
            cap_bottom = True
        elif cap_bottom_override == "top":
            cap_bottom = False
        else:
            cap_bottom = bool(cap_text and any(b.get("side") == "left" for b in bubbles) and pw < 700)
        _, cap_local = draw_caption_box(draw, rect, cap_text, bottom=cap_bottom) if cap_text else (0, None)

        occupied_local: list[tuple[int, int, int, int]] = []
        if cap_local is not None:
            occupied_local.append(cap_local)

        # Speech bubbles (face-aware + bottom-tail capable!)
        placements_log = []
        for b_idx, b in enumerate(bubbles):
            text = str(b.get("text") or "").strip()
            if not text:
                continue
            bw, bh, lines, lhs, font, th = measure_speech_bubble(draw, pw, text)
            local_box, valign, tail_dir = choose_bubble_placement(
                pw=pw,
                ph=ph,
                bw=bw,
                bh=bh,
                bubble=b,
                b_idx=b_idx,
                num_bubbles=len(bubbles),
                cap_local=cap_local,
                occupied_local=occupied_local,
                face_boxes=face_boxes,
                use_face_avoid=use_face_avoid,
            )
            occupied_local.append(local_box)
            draw_speech_bubble(
                draw=draw,
                panel_rect=rect,
                local_box=local_box,
                lines=lines,
                lhs=lhs,
                font=font,
                th=th,
                valign=valign,
                tail_dir=tail_dir,
            )
            placements_log.append(f"{b.get('speaker', '?')}:{valign}/tail={tail_dir}")
        log(f"    P{page_num}.{panel['panel_number']} faces={len(face_boxes)} -> {', '.join(placements_log) or 'no bubbles'}")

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

    overlay = Image.new("RGBA", (PAGE_W, PAGE_H), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for dy in range(280):
        alpha = int(155 * (1.0 - dy / 280.0))
        odraw.line([(art_rect[0], art_rect[1] + dy), (art_rect[2], art_rect[1] + dy)], fill=(12, 16, 28, alpha))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    draw.rectangle(art_rect, outline=(15, 15, 15), width=7)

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

    draw.text((tx + 8, ty + 8), title, font=tfont, fill=(195, 32, 28), stroke_width=6, stroke_fill=(15, 15, 15))
    draw.text((tx, ty), title, font=tfont, fill=(255, 224, 48), stroke_width=6, stroke_fill=(15, 15, 15))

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
        "model": "FLUX.2-klein-4B (Q4_0) + Qwen3-4B (Q4_K_M) + comic_book_v2",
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
        description="Face-Aware Vintage Comic Book Cover & Page Generator v2 (Ollama + FLUX.2-klein Vulkan + Pillow + OpenCV)"
    )
    p.add_argument("--prompt", type=str, help="Comic story premise")
    p.add_argument("--pages", type=int, default=1, help="Number of 4-panel interior pages (default: 1)")
    p.add_argument("--cover", action="store_true", help="Also generate a separate vintage Comic Book Cover page")
    p.add_argument("--title", type=str, default=None, help="Optional custom comic title (ALL CAPS)")
    p.add_argument("--issue", type=int, default=1, help="Issue number for cover badge (default: 1)")
    p.add_argument("--style", type=str, default="vintage60s", help="Art style preset or custom style string")
    p.add_argument("--model", type=str, default="llama3.2:3b", help="Ollama model for comic script")
    p.add_argument("--seed", type=int, default=-1, help="Base seed (-1 = random)")
    p.add_argument("--steps", type=int, default=4, help="FLUX.2-klein steps (default: 4)")
    p.add_argument("--from-json", type=str, default=None, help="Resume art + lettering from an existing comic_script.json")
    p.add_argument("--reletter", type=str, default=None, help="Re-typeset pages in ~2s from an existing comic_script.json (skips art)")
    p.add_argument("--script-only", action="store_true", help="Only write comic_script.json and exit")
    p.add_argument("--no-face-avoid", action="store_true", help="Disable OpenCV face-box avoidance")
    p.add_argument("--no-novel-images", action="store_true", help="Skip copying PNGs into novel_images/ during --reletter")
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
    use_face_avoid = (not args.no_face_avoid) and HAS_CV2

    if args.reletter:
        script_path = Path(args.reletter).resolve()
        work_dir = script_path.parent
        script = json.loads(script_path.read_text(encoding="utf-8"))
        log(f"Re-lettering v2 (face_avoid={use_face_avoid}) from {script_path} (title: {script.get('title')})...")
    else:
        if args.from_json:
            script_path = Path(args.from_json).resolve()
            work_dir = script_path.parent
            script = json.loads(script_path.read_text(encoding="utf-8"))
            base_seed = script.get("base_seed", base_seed)
            log(f"Resuming v2 from {script_path} (title: {script.get('title')})...")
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
            if args.script_only:
                log(f"Script-only complete. Edit {script_path} and re-run with --from-json.")
                return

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

    log(f"Stage 3/3: Typesetting comic pages with comic_book_v2 (face_avoid={use_face_avoid})...")
    rendered_pages: list[Path] = []
    saved_novel_outputs: list[tuple[Path, Path]] = []

    if script.get("include_cover"):
        cover_out = work_dir / "comic_cover.png"
        render_comic_cover(script, work_dir, cover_out)
        rendered_pages.append(cover_out)
        if not args.no_novel_images:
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
        render_comic_page(pg, work_dir, script["title"], page_out, use_face_avoid=use_face_avoid)
        rendered_pages.append(page_out)
        if not args.no_novel_images:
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

    # Preserve Quantum AI Extro page inside PDF if present!
    outro_png = work_dir / "comic_outro.png"
    if outro_png.is_file():
        rendered_pages.append(outro_png)
        log(f"  ✓ Preserved Quantum AI Extro in PDF: {outro_png.name}")

    pdf_path = work_dir / f"{slugify(script['title'])}_issue{script.get('issue_number', 1)}.pdf"
    if rendered_pages:
        pil_pages = [Image.open(p).convert("RGB") for p in rendered_pages]
        pil_pages[0].save(pdf_path, "PDF", resolution=150.0, save_all=True, append_images=pil_pages[1:])
        for im in pil_pages:
            im.close()
        log(f"  ✓ Saved PDF comic book ({len(rendered_pages)} pages): {pdf_path}")

    total_s = round(time.time() - t0, 1)
    print("\n" + "=" * 64)
    print(f"  COMIC v2 COMPLETE in {total_s}s!  Title: {script['title']}")
    print(f"  Project folder: {work_dir}")
    print(f"  Editable script: {script_path}")
    print(f"  PDF Comic Book:  {pdf_path} ({len(rendered_pages)} pages)")
    if saved_novel_outputs:
        print("  Saved in novel_images/ (ready on phone LAN :5000!):")
        for ip, mp in saved_novel_outputs:
            print(f"    - {ip.name}  +  {mp.name}")
    print("=" * 64)


if __name__ == "__main__":
    main()
