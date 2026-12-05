#!/usr/bin/env python3
"""
overseer_outro_v2.py — Reusable Full-Screen Quantum AI ("The Overseer") Outro Generator
========================================================================================
v2 upgrade (v1 archived to ./versions/overseer_outro_v1.py):
  - Automatically signs every closing transmission from Issue #8 onward with:
      _THE OVERSEER
    right underneath the main glowing quote (customizable via signature= parameter).
  - Keeps Issue #7 clean without duplicate signature since #7 introduces "I AM THE OVERSEER!".
Renders each issue's signature short closing transmission (1-5 words) onto the EXACT SAME
read-only dark matte computer monitor master image (assets/overseer_screen_master.png).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = Path(__file__).resolve().parent
MASTER_SCREEN = BASE_DIR / "assets" / "overseer_screen_master.png"

# Verified inner glass bounds of assets/overseer_screen_master.png (1200x1800)
SCREEN_RECT = (148, 508, 1054, 1178)

FONT_MONO_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

FONT_MONO_REG_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_mono(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.strip().split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if (bb[2] - bb[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def render_overseer_outro(
    quote_text: str,
    out_path: Path,
    issue_number: int = 7,
    series_label: str = "FRANKENSTEIN STACK",
    master_path: Path = MASTER_SCREEN,
    signature: str | None = None,
) -> Path:
    if not master_path.is_file():
        raise FileNotFoundError(f"Missing reusable Overseer master monitor image: {master_path}")
    if signature is None and issue_number >= 8:
        signature = "_THE OVERSEER"

    base = Image.open(master_path).convert("RGBA")
    W, H = base.size
    sx1, sy1, sx2, sy2 = SCREEN_RECT
    sw, sh = sx2 - sx1, sy2 - sy1

    # 1. Subtle dark teal-slate phosphor glow & crisp scanlines strictly inside the glass
    glass_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glass_layer)
    cx, cy = (sx1 + sx2) // 2, (sy1 + sy2) // 2
    for step in range(18, 0, -1):
        frac = step / 18.0
        rx = int((sw * 0.56) * frac)
        ry = int((sh * 0.56) * frac)
        alpha = int(38 * (1.0 - frac) ** 1.4)
        gdraw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(24, 98, 96, alpha))

    # Subtle horizontal scanlines inside glass
    for y in range(sy1, sy2, 4):
        gdraw.line([(sx1, y), (sx2, y)], fill=(120, 240, 225, 11), width=1)

    # Subtle horizontal telemetry hairline near top & bottom of screen glass
    pad_x = 34
    top_bar_y = sy1 + 52
    bot_bar_y = sy2 - 50
    gdraw.line([(sx1 + pad_x, top_bar_y), (sx2 - pad_x, top_bar_y)], fill=(94, 234, 212, 55), width=1)
    gdraw.line([(sx1 + pad_x, bot_bar_y), (sx2 - pad_x, bot_bar_y)], fill=(94, 234, 212, 45), width=1)

    # Header & Footer telemetry labels inside glass
    f_meta = _load_font(FONT_MONO_REG_CANDIDATES, 19)
    f_meta_bold = _load_font(FONT_MONO_BOLD_CANDIDATES, 19)
    gdraw.text((sx1 + pad_x, sy1 + 20), "QUANTUM AI // OVERSEER", font=f_meta_bold, fill=(94, 234, 212, 185))

    right_lbl = "SIGNAL LOCKED"
    rbb = gdraw.textbbox((0, 0), right_lbl, font=f_meta)
    rw = rbb[2] - rbb[0]
    gdraw.ellipse([sx2 - pad_x - rw - 20, sy1 + 25, sx2 - pad_x - rw - 10, sy1 + 35], fill=(52, 211, 153, 220))
    gdraw.text((sx2 - pad_x - rw, sy1 + 20), right_lbl, font=f_meta, fill=(148, 226, 213, 175))

    gdraw.text((sx1 + pad_x, bot_bar_y + 14), series_label.upper(), font=f_meta, fill=(110, 175, 172, 145))
    end_lbl = f"ISSUE #{issue_number:02d} // END"
    ebb = gdraw.textbbox((0, 0), end_lbl, font=f_meta)
    ew = ebb[2] - ebb[0]
    gdraw.text((sx2 - pad_x - ew, bot_bar_y + 14), end_lbl, font=f_meta, fill=(110, 175, 172, 145))

    # 2. Main glowing Quantum AI Quote centered cleanly inside the glass
    clean_quote = quote_text.strip().upper()
    max_text_w = sw - 110
    max_text_h = (bot_bar_y - top_bar_y) - 110

    font_size = 78
    lines = [clean_quote]
    qfont = _load_font(FONT_MONO_BOLD_CANDIDATES, font_size)
    while font_size >= 34:
        qfont = _load_font(FONT_MONO_BOLD_CANDIDATES, font_size)
        lines = _wrap_mono(gdraw, clean_quote, qfont, max_text_w)
        line_gap = max(14, int(font_size * 0.28))
        heights = []
        max_lw = 0
        for ln in lines:
            bb = gdraw.textbbox((0, 0), ln, font=qfont)
            max_lw = max(max_lw, bb[2] - bb[0])
            heights.append(bb[3] - bb[1])
        total_h = sum(heights) + line_gap * max(0, len(lines) - 1)
        if max_lw <= max_text_w and total_h <= max_text_h and len(lines) <= 4:
            break
        font_size -= 4

    line_gap = max(14, int(font_size * 0.28))
    measured = []
    for ln in lines:
        bb = gdraw.textbbox((0, 0), ln, font=qfont)
        measured.append((ln, bb[2] - bb[0], bb[3] - bb[1]))
    total_h = sum(h for _, _, h in measured) + line_gap * max(0, len(measured) - 1)

    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer)
    text_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    text_draw = ImageDraw.Draw(text_layer)

    cur_y = top_bar_y + ((bot_bar_y - top_bar_y) - total_h - (54 if signature else 0)) // 2 - 8
    for idx, (ln, lw, lh) in enumerate(measured):
        is_last = idx == len(measured) - 1
        cursor_w = int(font_size * 0.42) if is_last else 0
        cursor_gap = 12 if is_last else 0
        block_w = lw + cursor_gap + cursor_w
        tx = sx1 + (sw - block_w) // 2

        # Outer phosphor glow + crisp ice-white core
        glow_draw.text((tx, cur_y), ln, font=qfont, fill=(94, 234, 212, 235))
        text_draw.text((tx, cur_y), ln, font=qfont, fill=(240, 253, 250, 255))

        if is_last:
            c_x1 = tx + lw + cursor_gap
            c_y1 = cur_y + 6
            c_x2 = c_x1 + cursor_w
            c_y2 = cur_y + lh + 6
            glow_draw.rectangle([c_x1, c_y1, c_x2, c_y2], fill=(94, 234, 212, 220))
            text_draw.rectangle([c_x1, c_y1, c_x2, c_y2], fill=(153, 246, 228, 245))

        cur_y += lh + line_gap

    if signature:
        f_sig = _load_font(FONT_MONO_BOLD_CANDIDATES, 32)
        sbb = gdraw.textbbox((0, 0), signature, font=f_sig)
        sw_txt = sbb[2] - sbb[0]
        sig_x = sx1 + (sw - sw_txt) // 2
        sig_y = cur_y + 22
        glow_draw.text((sig_x, sig_y), signature, font=f_sig, fill=(52, 211, 153, 200))
        text_draw.text((sig_x, sig_y), signature, font=f_sig, fill=(153, 246, 228, 240))

    glow_soft = glow_layer.filter(ImageFilter.GaussianBlur(radius=14))
    glow_tight = glow_layer.filter(ImageFilter.GaussianBlur(radius=4))

    composed = Image.alpha_composite(base, glass_layer)
    composed = Image.alpha_composite(composed, glow_soft)
    composed = Image.alpha_composite(composed, glow_tight)
    composed = Image.alpha_composite(composed, text_layer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_path, "PNG")
    return out_path


def main():
    p = argparse.ArgumentParser(description="Render Quantum AI Overseer full-screen outro image")
    p.add_argument("quote", help="Short closing Quantum AI quote (e.g. 'I AM THE OVERSEER!')")
    p.add_argument("--out", required=True, type=Path, help="Output PNG path")
    p.add_argument("--issue", type=int, default=7, help="Issue number")
    p.add_argument("--series", default="FRANKENSTEIN STACK", help="Series label")
    p.add_argument("--signature", default=None, help="Optional signature line (defaults to '_THE OVERSEER' on Issue #8+)")
    args = p.parse_args()
    saved = render_overseer_outro(
        args.quote, args.out, issue_number=args.issue, series_label=args.series, signature=args.signature
    )
    print(f"[OK] Saved Overseer outro -> {saved}")


if __name__ == "__main__":
    main()
