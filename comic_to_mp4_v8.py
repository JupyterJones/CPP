#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python3
"""
comic_to_mp4_v8.py — Multi-Voice Animated Comic Movie Maker + Full-Screen Quantum AI Overseer Extro
====================================================================================================
Non-destructive v8 upgrade over comic_to_mp4_v7.py (v7 archived to ./versions/comic_to_mp4_v7.py):
  - NEW Full-Screen Quantum AI ("The Overseer") Outro / Extro:
      * Whenever comic_script.json includes "quantum_outro": {"text": "...", "voice": "am_onyx"},
        automatically renders/loads comic_outro.png using the single permanent master monitor
        (assets/overseer_screen_master.png via overseer_outro_v1.py).
      * Dips cleanly to black after the final story page, pushes slowly into the glowing dark
        monitor with cold server-room hum ambience, speaks the short 1-5 word transmission in
        deep deliberate am_onyx, and lingers before final fade-out!
  - Keeps ALL v7 features (clean tech-acronym TTS, deduped cover intro, 2.1x 2.5D parallax &
    glitch covers, multi-voice Kokoro ONNX, YouTube HD + Facebook exports, SRT captions).
Non-destructive v4 upgrade over comic_to_mp4_v3.py (v3 remains untouched):
  - Keeps ALL v3 capabilities (Kokoro ONNX multi-gender & locked per-bubble voices,
    3D curled-paper page-turn transitions, guided panel camera glides, SRT subtitles,
    YouTube HD 720x1080 + Facebook 512x768 exports).
  - NEW Living 2.5D Parallax Covers (--parallax-cover):
      * Uses Depth-Anything-V2-Small ONNX via depth_parallax_v1.py (~1s on CPU) to
        animate the raw FLUX.2 cover artwork in true 2.5D depth parallax with
        depth-occluded rain/dust/snow/embers and soft volumetric light glow.
      * Preserves the razor-sharp masthead, issue badge, border, and tagline cleanly
        on top of the living moving artwork (zero clipped or warped text!).
      * Lingers cinematically before (--cover-lead) and after (--cover-linger) the
        narrator's cover introduction with optional subtle rain/room-tone atmosphere,
        then hands the exact final frame seamlessly into the 3D page turn!
      * Also exports a standalone living cover teaser MP4 (parallax_cover.mp4).
"""

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from PIL import Image, ImageDraw

_BASE_DIR = Path(__file__).resolve().parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

_LOCAL_KOKORO = _BASE_DIR / "models" / "kokoro"
KOKORO_DIR = Path(os.environ.get(
    "KOKORO_DIR",
    str(_LOCAL_KOKORO if (_LOCAL_KOKORO / "kokoro-v1.0.onnx").is_file() else Path("/home/jack/Desktop/Kokoro-TTS-Pause")),
))
KOKORO_MODEL = KOKORO_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES = KOKORO_DIR / "voices-v1.0.bin"

OUT_W = 720
OUT_H = 1080
FPS = 30
SR = 24000  # Kokoro native sample rate

# Comic canvas dimensions from comic_book_v1.py
PAGE_W = 1200
PAGE_H = 1800

ALIEN_KEYWORDS = (
    "alien", "zorv", "monster", "creature", "cyborg", "robot", "android",
    "tentacle", "extraterrestrial", "martian", "demon", "dragon", "goblin",
    "mutant", "beast", "predator", "invader", "slime", "mech",
)

FEMALE_ROLE_KEYWORDS = (
    "woman", "wonder", "wife", "filipina", "girl", "girlfriend", "mother",
    "mom", "mama", "mommy", "daughter", "sister", "aunt", "auntie", "grandma",
    "grandmother", "lola", "bride", "fiancee", "queen", "princess", "empress",
    "duchess", "female", "lady", "maiden", "heroine", "supergirl", "batgirl",
    "catwoman", "witch", "goddess", "fairy", "mermaid", "nurse", "maid",
    "waitress", "actress", "widow", "mistress", "nun", "damsel", "she-hulk",
    "valkyrie", "amazon", "sorceress", "enchantress",
)

FEMALE_TITLES = ("miss", "mrs", "ms", "madam", "madame", "lady", "dame")

FEMALE_NAMES = {
    "esperanza", "jenny", "juliana", "maria", "elena", "rosa", "anna", "ana",
    "sarah", "sara", "lisa", "lina", "luz", "carmen", "clara", "sofia", "sophia",
    "isabel", "isabella", "emily", "emma", "olivia", "grace", "lily", "maya",
    "nina", "diana", "lois", "mary", "jane", "kate", "katherine", "claire",
    "rachel", "hannah", "chloe", "zoe", "ava", "mia", "ella", "alice", "helen",
    "julia", "laura", "linda", "martha", "susan", "patricia", "barbara",
    "elizabeth", "jennifer", "jessica", "ashley", "amanda", "stephanie",
    "nicole", "rebecca", "victoria", "natalie", "samantha", "valerie", "selina",
    "natasha", "wanda", "carol", "pepper", "jean", "ororo", "storm", "rogue",
    "harley", "ivy", "kara", "gwen", "mj", "tala", "angel", "joy", "mae",
}

ELDER_MALE_KEYWORDS = (
    "old man", "grandfather", "grandpa", "lolo", "elder", "wise man",
    "wizard", "sage", "professor", "santa", "patriarch", "bearded man",
    "old sailor", "old captain", "hermit", "sensei", "master",
)

MALE_ROLE_KEYWORDS = (
    "man", "husband", "boy", "boyfriend", "father", "dad", "papa", "son",
    "brother", "uncle", "king", "prince", "emperor", "duke", "knight",
    "sir", "mr", "superman", "batman", "spiderman", "spider-man", "iron man",
    "thor", "hulk", "captain", "detective", "sheriff", "officer", "soldier",
    "pirate", "villain", "gangster", "thug", "guard", "pilot", "scientist",
    "doctor", "dr", "guy", "fellow", "lad", "gentleman", "groom", "filipino",
)


def log(msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [MP4 v8] {msg}", flush=True)


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def panel_rects_for_page(page_num: int) -> list[tuple[int, int, int, int]]:
    m = 42
    g = 22
    full_w = PAGE_W - 2 * m
    half_w = (full_w - g) // 2
    if page_num % 2 == 1:
        r1_h, r2_h, r3_h = 530, 560, 550
        y1 = m
        y2 = y1 + r1_h + g
        y3 = y2 + r2_h + g
        return [
            (m, y1, m + full_w, y1 + r1_h),
            (m, y2, m + half_w, y2 + r2_h),
            (m + half_w + g, y2, m + full_w, y2 + r2_h),
            (m, y3, m + full_w, y3 + r3_h),
        ]
    else:
        r1_h, r2_h, r3_h = 550, 540, 550
        y1 = m
        y2 = y1 + r1_h + g
        y3 = y2 + r2_h + g
        return [
            (m, y1, m + half_w, y1 + r1_h),
            (m + half_w + g, y1, m + full_w, y1 + r1_h),
            (m, y2, m + full_w, y2 + r2_h),
            (m, y3, m + full_w, y3 + r3_h),
        ]


class VoiceCaster:
    """Consistent, genre-agnostic voice casting with locked per-speaker recording."""

    def __init__(
        self,
        story_context: str,
        narrator_voice: str = "bm_george",
        female_voice: str = "af_bella",
        male_voice: str = "am_michael",
        elder_voice: str = "am_adam",
        alien_voice: str = "am_fenrir",
    ):
        self.story_context = (story_context or "").lower()
        self.narrator_voice = narrator_voice
        self.alien_voice = alien_voice
        self.elder_voice = elder_voice

        self.female_pool = self._dedupe([female_voice, "af_heart", "af_sarah", "bf_emma", "af_nova"])
        self.male_pool = self._dedupe([male_voice, "am_adam", "am_eric", "am_liam", "bm_daniel"])
        self.female_idx = 0
        self.male_idx = 0

        self.cast: dict[str, tuple[str, float, bool]] = {}

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        out: list[str] = []
        for x in items:
            if x and x not in out:
                out.append(x)
        return out

    def _next_female(self) -> str:
        v = self.female_pool[self.female_idx % len(self.female_pool)]
        self.female_idx += 1
        return v

    def _next_male(self) -> str:
        v = self.male_pool[self.male_idx % len(self.male_pool)]
        self.male_idx += 1
        return v

    def _context_suggests_female(self, speaker_lower: str) -> bool:
        if not speaker_lower or len(speaker_lower) < 2:
            return False
        fem_score = 0
        male_score = 0
        for m in re.finditer(re.escape(speaker_lower), self.story_context):
            window = self.story_context[max(0, m.start() - 80): min(len(self.story_context), m.end() + 120)]
            fem_score += len(re.findall(r"\b(she|her|hers|woman|wife|girl|lady|filipina|mother|daughter|sister|heroine)\b", window))
            male_score += len(re.findall(r"\b(he|him|his|man|husband|boy|father|son|brother|beard|mustache)\b", window))
        return fem_score > male_score and fem_score > 0

    def pick(self, speaker: str, explicit_voice: str | None = None) -> tuple[str, float, bool]:
        sp_clean = (speaker or "").strip()
        sp = sp_clean.lower()

        if explicit_voice:
            res = (explicit_voice.strip(), 0.98, False)
            if sp and sp not in ("narrator", "caption"):
                self.cast[sp] = res
            return res

        if not sp or sp in ("narrator", "caption"):
            return self.narrator_voice, 0.96, False

        if sp in self.cast:
            return self.cast[sp]

        words = set(re.findall(r"[a-z]+", sp))

        if any(k in sp for k in ALIEN_KEYWORDS):
            res = (self.alien_voice, 0.96, True)
            self.cast[sp] = res
            return res

        is_female = (
            any(k in sp for k in FEMALE_ROLE_KEYWORDS)
            or bool(words & set(FEMALE_TITLES))
            or bool(words & FEMALE_NAMES)
        )
        if is_female:
            res = (self._next_female(), 1.00, False)
            self.cast[sp] = res
            return res

        if "hero" in sp:
            if re.search(r"\b(wonder woman|woman|heroine|girl|she|her|filipina|wife|queen|princess)\b", self.story_context):
                res = (self._next_female(), 1.00, False)
            else:
                res = (self._next_male(), 1.00, False)
            self.cast[sp] = res
            return res

        if any(k in sp for k in ELDER_MALE_KEYWORDS):
            res = (self.elder_voice, 0.95, False)
            self.cast[sp] = res
            return res

        if any(re.search(rf"\b{re.escape(k)}\b", sp) for k in MALE_ROLE_KEYWORDS):
            res = (self._next_male(), 0.98, False)
            self.cast[sp] = res
            return res

        if self._context_suggests_female(sp):
            res = (self._next_female(), 1.00, False)
        else:
            res = (self._next_male(), 0.98, False)
        self.cast[sp] = res
        return res

    def summary_dict(self, alien_fx_enabled: bool) -> dict[str, str]:
        out = {"Narrator": self.narrator_voice}
        for sp, (v, _spd, is_alien) in self.cast.items():
            label = sp.title()
            out[label] = f"{v}+alienFX" if (is_alien and alien_fx_enabled) else v
        return out


def apply_alien_fx(samples: np.ndarray, work_dir: Path) -> np.ndarray:
    in_wav = work_dir / "_alien_in.wav"
    out_wav = work_dir / "_alien_out.wav"
    sf.write(str(in_wav), samples, SR)
    af = (
        f"asetrate={SR}*0.90,aresample={SR},atempo=1.08,"
        "flanger=delay=2.4:depth=1.3:speed=1.3:shape=sinusoidal,"
        "aecho=0.82:0.75:26|48:0.24|0.14,"
        "bass=g=4:f=140,alimiter=limit=0.95"
    )
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(in_wav),
                "-af", af,
                "-ar", str(SR), "-ac", "1",
                str(out_wav),
            ],
            check=True,
        )
        fx_samples, _ = sf.read(str(out_wav), dtype="float32")
        return np.asarray(fx_samples, dtype=np.float32)
    finally:
        in_wav.unlink(missing_ok=True)
        out_wav.unlink(missing_ok=True)


def clean_for_tts(text: str) -> str:
    t = text.strip()
    t = re.sub(r"#(\d+)", r"issue \1", t)
    if t.isupper() and len(t) > 3:
        t = t.lower()
        t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
        t = re.sub(r"\bi\b", "I", t)
        t = re.sub(r"\bi'([a-z]+)\b", lambda m: "I'" + m.group(1), t)
        t = re.sub(
            r"\b(ai|qa|jack|jenny|juliana|esperanza|frankenstein|save-a-buck|cloudflare|linux|pacific|america|asia|earth|earthling|wonder woman|spiderman|spider-man|superman|batman|filipina|filipino)\b",
            lambda m: m.group(0).upper() if m.group(0).lower() in ("ai", "qa") else m.group(0).title(),
            t,
        )
    # Pronounce technical acronyms and units crisply in Kokoro without changing printed bubbles
    tech_subs = [
        (r"\bpro[\s-]?ftpd\b", "pro F-T-P-D"),
        (r"\bftps\b", "F-T-P-S"),
        (r"\bftp\b", "F-T-P"),
        (r"\bssh\b", "S-S-H"),
        (r"\btcp\b", "T-C-P"),
        (r"\btls\b", "T-L-S"),
        (r"\bhtml\b", "H-T-M-L"),
        (r"\bpdfs\b", "P-D-Fs"),
        (r"\bpdf\b", "P-D-F"),
        (r"\bvps\b", "V-P-S"),
        (r"\bceo\b", "C-E-O"),
        (r"\bllm\b", "L-L-M"),
        (r"\bsha[\s-]?256\b", "S-H-A two fifty-six"),
        (r"\bpgp\b", "P-G-P"),
        (r"\bvpn\b", "V-P-N"),
        (r"\bfake\s+ip\b", "fake I-P"),
        (r"\bworker\s+id\b", "worker I-D"),
        (r"\ber\s+computers\b", "E-R computers"),
        (r"\bwifi\b", "wi-fi"),
        (r"\bnginx\b", "engine-X"),
        (r"\brsync\b", "R-sync"),
        (r"\b(\d+(?:\.\d+)?)\s*mb\b", r"\1 megabytes"),
        (r"\bus\s+(shared|virtual|server|backbone|hosting|data)\b", r"U.S. \1"),
        (r"\bour\s+us\s+(server|vps|backbone)\b", r"our U.S. \1"),
        (r"\bto\s+us\s+(server|hosting|backbone)\b", r"to U.S. \1"),
    ]
    for pat, repl in tech_subs:
        t = re.sub(pat, repl, t, flags=re.IGNORECASE)
    t = t.replace("...", ", ")
    t = t.replace("—", ", ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def make_silence(seconds: float) -> np.ndarray:
    return np.zeros(max(1, int(round(seconds * SR))), dtype=np.float32)


def make_cover_ambience(duration: float, fx_mode: str) -> np.ndarray:
    """Synthesize subtle, moody rain or low cyber-noir room tone under the lingering cover."""
    n = max(1, int(round(duration * SR)))
    rng = np.random.default_rng(77)
    white = rng.standard_normal(n).astype(np.float32)

    if fx_mode == "rain":
        # Soft steady distant rainfall (filtered pink-ish hiss + gentle mid warmth)
        k1 = np.ones(5, dtype=np.float32) / 5.0
        k2 = np.ones(28, dtype=np.float32) / 28.0
        rain = np.convolve(white, k1, mode="same") - 0.55 * np.convolve(white, k2, mode="same")
        bed = rain / (float(np.max(np.abs(rain))) + 1e-6) * 0.036
    elif fx_mode in ("glitch", "dust_glitch"):
        # Quiet server-room hum + very subtle occasional digital micro-clicks
        k = np.ones(50, dtype=np.float32) / 50.0
        air = np.convolve(white, k, mode="same")
        air = air / (float(np.max(np.abs(air))) + 1e-6) * 0.014
        t = np.arange(n, dtype=np.float32) / SR
        hum = 0.014 * np.sin(2.0 * np.pi * 60.0 * t) + 0.007 * np.sin(2.0 * np.pi * 120.0 * t)
        bed = (air + hum).astype(np.float32)
        # Soft micro-static pulses synced roughly with the 1.65s visual glitch rhythm
        sec_pos = 0.45
        while sec_pos < duration - 0.3:
            i0 = int(sec_pos * SR)
            elen = int(0.055 * SR)
            if i0 + elen < n:
                burst = white[i0:i0 + elen] * 0.022 * np.sin(np.linspace(0, np.pi, elen, dtype=np.float32))
                bed[i0:i0 + elen] += burst
            sec_pos += 1.65
    else:
        # Subtle dry room tone (warm study / office stillness — ZERO rain!)
        k = np.ones(45, dtype=np.float32) / 45.0
        air = np.convolve(white, k, mode="same")
        air = air / (float(np.max(np.abs(air))) + 1e-6) * 0.015
        t = np.arange(n, dtype=np.float32) / SR
        hum = 0.010 * np.sin(2.0 * np.pi * 62.0 * t) + 0.005 * np.sin(2.0 * np.pi * 93.0 * t)
        bed = (air + hum).astype(np.float32)

    # Smooth fade-in (0.6s) and fade-out (0.8s)
    fi = min(n // 3, int(round(0.6 * SR)))
    fo = min(n // 3, int(round(0.8 * SR)))
    if fi > 1:
        bed[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        bed[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return bed.astype(np.float32)


def make_page_turn_sfx(duration: float = 0.85) -> np.ndarray:
    n = int(round(duration * SR))
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
    k_lo = 18
    k_hi = 3
    smooth_lo = np.convolve(noise, np.ones(k_lo, dtype=np.float32) / k_lo, mode="same")
    smooth_hi = np.convolve(noise, np.ones(k_hi, dtype=np.float32) / k_hi, mode="same")
    rustle = smooth_hi - smooth_lo
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    sin_env = np.maximum(0.0, np.sin(np.pi * t))
    env = (sin_env ** 1.6) * (0.65 + 0.35 * (np.sin(2.5 * np.pi * t) ** 2))
    sfx = rustle * env
    peak = float(np.max(np.abs(sfx))) + 1e-6
    return (sfx / peak * 0.20).astype(np.float32)


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3600000
    m = (ms_total % 3600000) // 60000
    s = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def camera_view_for_panel(rect: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = rect
    pw = x2 - x1
    ph = y2 - y1
    pad = 44
    bw = pw + 2 * pad
    bh = ph + 2 * pad
    target_ar = OUT_W / OUT_H

    if bw / bh > target_ar:
        bh = bw / target_ar
    else:
        bw = bh * target_ar

    bw = min(bw, float(PAGE_W))
    bh = min(bh, float(PAGE_H))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    vx1 = max(0.0, min(PAGE_W - bw, cx - bw / 2.0))
    vy1 = max(0.0, min(PAGE_H - bh, cy - bh / 2.0))
    return (vx1, vy1, vx1 + bw, vy1 + bh)


def lerp_box(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float], t: float):
    e = ease_in_out(t)
    return tuple(b1[i] + (b2[i] - b1[i]) * e for i in range(4))


def render_crop_frame(page_img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    cropped = page_img.crop((int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))))
    return cropped.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)


def fit_crop_pil(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Matches comic_book_v1.py's exact center aspect-fill crop."""
    w, h = im.size
    scale = max(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def render_page_turn_frame(front_img: Image.Image, back_img: Image.Image, p: float) -> Image.Image:
    e = ease_in_out(p)
    frame = back_img.copy().convert("RGBA")
    front = front_img.convert("RGBA")
    w, h = OUT_W, OUT_H

    fold_x = int(round(w * (1.0 - e)))

    if fold_x > 0:
        left_slice = front.crop((0, 0, fold_x, h))
        frame.paste(left_slice, (0, 0))

    curl_w = int(round(min(130, max(22, math.sin(math.pi * e) * 145))))
    shadow_w = int(round(min(95, max(12, math.sin(math.pi * e) * 95))))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    curl_right = min(w, fold_x + curl_w)
    for dx in range(shadow_w):
        sx = curl_right + dx
        if 0 <= sx < w:
            alpha = int(130 * ((1.0 - dx / max(1, shadow_w)) ** 1.8) * math.sin(math.pi * e))
            odraw.line([(sx, 0), (sx, h)], fill=(10, 10, 14, alpha))

    crease_w = 18
    for dx in range(crease_w):
        sx = fold_x - dx
        if 0 <= sx < w:
            alpha = int(85 * (1.0 - dx / crease_w) * math.sin(math.pi * e))
            odraw.line([(sx, 0), (sx, h)], fill=(0, 0, 0, alpha))

    if curl_w > 2 and -curl_w < fold_x < w:
        lift = int(round(math.sin(math.pi * e) * 14))
        for dx in range(curl_w):
            sx = fold_x + dx
            if 0 <= sx < w:
                u = dx / max(1, curl_w - 1)
                lit = 0.72 + 0.28 * math.sin(math.pi * (u ** 0.75))
                r = int(min(255, 244 * lit))
                g = int(min(255, 236 * lit))
                b = int(min(255, 214 * lit))
                y_top = int(round(lift * u))
                y_bot = h - 1 - int(round(lift * 0.5 * u))
                odraw.line([(sx, y_top), (sx, y_bot)], fill=(r, g, b, 250))

        edge_x = fold_x + curl_w - 1
        if 0 <= edge_x < w:
            odraw.line([(edge_x, lift), (edge_x, h - 1 - int(lift * 0.5))], fill=(35, 30, 25, 220), width=2)

    return Image.alpha_composite(frame, overlay).convert("RGB")


# ---------------------------------------------------------------------------
# Living 2.5D Parallax Cover Engine (Reuses depth_parallax_v1.py ONNX math)
# ---------------------------------------------------------------------------

class ParallaxCoverRenderer:
    """
    Animates raw_cover.png in true 2.5D depth parallax + depth-occluded atmospheric
    particles + highlight bloom, while keeping the cover border, badge, masthead title,
    and tagline banner razor-sharp on top!
    """

    def __init__(
        self,
        cover_img_path: Path,
        raw_cover_path: Path | None,
        motion: str = "arc",
        fx: str = "rain",
        strength: float = 1.0,
        glow: float = 0.30,
        seed: int = 42,
    ):
        import depth_parallax_v2 as dp

        self.dp = dp
        self.motion = motion
        self.fx = fx
        self.seed = int(seed)
        self.strength = float(strength)
        self.glow = float(glow)

        if not os.path.isfile(dp.DEFAULT_MODEL):
            raise FileNotFoundError(f"Depth ONNX model not found at {dp.DEFAULT_MODEL}")

        cover_full = Image.open(cover_img_path).convert("RGB")
        self.has_separate_overlay = bool(raw_cover_path and raw_cover_path.is_file())

        if self.has_separate_overlay:
            # Build exact inner artwork canvas matching comic_book_v1.py (m=36 @ 1200x1800 -> scaled to 720x1080)
            m_full = 36
            aw_full, ah_full = PAGE_W - 2 * m_full, PAGE_H - 2 * m_full
            raw_pil = fit_crop_pil(Image.open(raw_cover_path).convert("RGB"), aw_full, ah_full)

            # Scale factor from 1200x1800 to 720x1080 is exactly 0.6
            sx = OUT_W / float(PAGE_W)
            sy = OUT_H / float(PAGE_H)
            self.ax1 = int(round(m_full * sx))
            self.ay1 = int(round(m_full * sy))
            self.ax2 = OUT_W - self.ax1
            self.ay2 = OUT_H - self.ay1
            self.aw = self.ax2 - self.ax1
            self.ah = self.ay2 - self.ay1

            art_pil = raw_pil.resize((self.aw, self.ah), Image.Resampling.LANCZOS)
            self.art_bgr = cv2.cvtColor(np.array(art_pil), cv2.COLOR_RGB2BGR)

            # Build exact top scrim used by comic_book_v1.py at output resolution
            scrim_h = int(round(280 * sy))
            scrim_alpha = np.zeros((self.ah, self.aw, 1), dtype=np.float32)
            for dy in range(min(scrim_h, self.ah)):
                scrim_alpha[dy, :, 0] = (155.0 / 255.0) * (1.0 - dy / float(max(1, scrim_h)))
            self.scrim_alpha = scrim_alpha
            self.scrim_color_bgr = np.array([28.0, 16.0, 12.0], dtype=np.float32).reshape(1, 1, 3)

            # Compute exact crisp static overlay (paper frame + border + badge + giant masthead + bottom tagline)
            # by comparing the typeset cover against the static raw_art + top scrim at 1200x1800 then downscaling!
            ref_full = cover_full.copy()
            ref_arr = np.array(ref_full, dtype=np.float32)
            raw_arr = np.array(raw_pil, dtype=np.float32)
            scrim_full = np.zeros((ah_full, aw_full, 1), dtype=np.float32)
            for dy in range(min(280, ah_full)):
                scrim_full[dy, :, 0] = (155.0 / 255.0) * (1.0 - dy / 280.0)
            scrim_rgb = np.array([12.0, 16.0, 28.0], dtype=np.float32).reshape(1, 1, 3)
            expected_inner = raw_arr * (1.0 - scrim_full) + scrim_rgb * scrim_full

            inner_cover = ref_arr[m_full:PAGE_H - m_full, m_full:PAGE_W - m_full, :]
            diff = np.max(np.abs(inner_cover - expected_inner), axis=2)

            # Any pixel differing notably from raw_art+scrim is typography, border, badge, or tagline banner!
            alpha_full = np.full((PAGE_H, PAGE_W), 255, dtype=np.uint8)
            inner_mask = np.clip((diff - 10.0) * (255.0 / 18.0), 0, 255).astype(np.uint8)
            # Small morphological close keeps thin outlines/text anti-aliased and hole-free
            kernel = np.ones((3, 3), dtype=np.uint8)
            inner_mask = cv2.morphologyEx(inner_mask, cv2.MORPH_CLOSE, kernel)
            alpha_full[m_full:PAGE_H - m_full, m_full:PAGE_W - m_full] = inner_mask

            overlay_rgba = np.dstack([np.array(cover_full, dtype=np.uint8), alpha_full])
            overlay_pil = Image.fromarray(overlay_rgba, mode="RGBA").resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
            self.overlay_rgba = np.array(overlay_pil, dtype=np.uint8)
            self.overlay_alpha = (self.overlay_rgba[:, :, 3:4].astype(np.float32)) / 255.0
            self.overlay_bgr = cv2.cvtColor(self.overlay_rgba[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
        else:
            self.ax1, self.ay1, self.ax2, self.ay2 = 0, 0, OUT_W, OUT_H
            self.aw, self.ah = OUT_W, OUT_H
            art_pil = cover_full.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
            self.art_bgr = cv2.cvtColor(np.array(art_pil), cv2.COLOR_RGB2BGR)
            self.scrim_alpha = None
            self.overlay_rgba = None

        log(f"Computing 2.5D depth map for living cover (motion={self.motion}, fx={self.fx})...")
        self.depth_smooth, _ = dp.compute_depth_map(self.art_bgr, dp.DEFAULT_MODEL)

        H, W = self.ah, self.aw
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.cx = (W - 1) * 0.5
        self.cy = (H - 1) * 0.5
        self.nx = (xx - self.cx) / float(W)
        self.ny = (yy - self.cy) / float(H)
        self.max_shift_x = W * 0.068 * self.strength
        self.max_shift_y = H * 0.036 * self.strength
        self.base_overscan = 1.13
        self.particles = dp.init_particles(self.fx, W, H, seed=seed)

    def render_frame(self, u: float, t_sec: float) -> Image.Image:
        u = max(0.0, min(1.0, float(u)))
        ease = 0.5 - 0.5 * math.cos(math.pi * u)

        if self.motion == "arc":
            cam_x = math.sin((u - 0.5) * math.pi) * self.max_shift_x
            cam_y = -math.sin(u * math.pi) * (self.max_shift_y * 0.72)
            dolly = 0.105 * ease
        elif self.motion == "dolly":
            cam_x = math.sin(u * math.pi) * (self.max_shift_x * 0.45)
            cam_y = -0.45 * self.max_shift_y * ease
            dolly = 0.155 * ease
        else:  # breathe
            ph = 2.0 * math.pi * u
            cam_x = math.sin(ph) * (self.max_shift_x * 0.95)
            cam_y = math.sin(2.0 * ph) * (self.max_shift_y * 0.75)
            dolly = 0.065 * (0.5 - 0.5 * math.cos(ph))

        zoom_map = self.base_overscan + dolly * (0.30 + 1.25 * self.depth_smooth)
        map_x = self.cx + (self.nx * self.aw) / zoom_map - cam_x * (self.depth_smooth - 0.42)
        map_y = self.cy + (self.ny * self.ah) / zoom_map - cam_y * (self.depth_smooth - 0.42)

        warped = cv2.remap(self.art_bgr, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
        depth_w = cv2.remap(self.depth_smooth, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        if self.glow > 0.0:
            warped = self.dp.apply_highlight_bloom(warped, t_sec, strength=self.glow)
        if self.particles is not None:
            warped = self.dp.render_particles(warped, depth_w, self.particles, self.fx, t_sec, cam_x, cam_y)
        if self.fx in ("glitch", "dust_glitch"):
            warped = self.dp.apply_subtle_glitch(
                warped, depth_w, t_sec, seed=self.seed,
                intensity=1.0 if self.fx == "glitch" else 0.55,
            )

        if self.has_separate_overlay:
            # Apply top dark scrim over living art, then composite crisp masthead/badge/border/tagline on top
            art_f = warped.astype(np.float32)
            art_f = art_f * (1.0 - self.scrim_alpha) + self.scrim_color_bgr * self.scrim_alpha
            canvas_bgr = np.zeros((OUT_H, OUT_W, 3), dtype=np.float32)
            canvas_bgr[self.ay1:self.ay2, self.ax1:self.ax2, :] = art_f
            comp_bgr = canvas_bgr * (1.0 - self.overlay_alpha) + self.overlay_bgr * self.overlay_alpha
            rgb = cv2.cvtColor(np.clip(comp_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb, mode="RGB")

        rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb, mode="RGB")


def main():
    p = argparse.ArgumentParser(description="Turn a comic_book_v1 project into a multi-voice narrated MP4 with living 2.5D parallax covers (v4).")
    p.add_argument("script_json", type=str, help="Path to comic_script.json")
    p.add_argument("--out", type=str, default=None, help="Output MP4 path (default: <comic_dir>/comic_movie.mp4)")
    p.add_argument("--narrator-voice", type=str, default="bm_george", help="Kokoro voice for narrator (default: bm_george)")
    p.add_argument("--hero-voice", "--female-voice", dest="female_voice", type=str, default="af_bella", help="Primary Kokoro female voice")
    p.add_argument("--male-voice", type=str, default="am_michael", help="Primary Kokoro male voice")
    p.add_argument("--elder-voice", type=str, default="am_adam", help="Kokoro voice for older/elder male characters")
    p.add_argument("--alien-voice", type=str, default="am_fenrir", help="Kokoro voice for alien/creature")
    p.add_argument("--no-alien-fx", action="store_true", help="Disable sci-fi audio FX on alien lines")
    p.add_argument("--no-fb", action="store_true", help="Skip creating the 512x768 Facebook copy")
    p.add_argument("--turn-sec", type=float, default=1.0, help="Page turn transition duration in seconds (default: 1.0)")

    # Living 2.5D Parallax Cover options
    p.add_argument("--parallax-cover", action="store_true", help="Animate the cover with 2.5D depth parallax + depth-occluded effects + lingering intro")
    p.add_argument("--cover-motion", choices=["arc", "dolly", "breathe"], default="arc", help="3D camera motion on living cover (default: arc)")
    p.add_argument("--cover-fx", choices=["rain", "dust", "glitch", "dust_glitch", "embers", "snow", "none"], default="dust", help="Atmospheric particles / glitch FX on living cover (default: dust)")
    p.add_argument("--cover-strength", type=float, default=1.0, help="Parallax depth strength (default: 1.0)")
    p.add_argument("--cover-glow", type=float, default=0.30, help="Highlight bloom strength on living cover (default: 0.30)")
    p.add_argument("--cover-lead", type=float, default=1.8, help="Seconds to linger on living cover BEFORE narrator speaks (default: 1.8)")
    p.add_argument("--cover-linger", type=float, default=3.2, help="Seconds to linger on living cover AFTER narrator finishes (default: 3.2)")
    p.add_argument("--no-cover-ambient", action="store_true", help="Disable subtle rain/room-tone audio under the living cover")
    p.add_argument("--save-parallax-teaser", action="store_true", help="Also save standalone parallax_cover.mp4 teaser inside comic folder")
    args = p.parse_args()

    script_path = Path(args.script_json).resolve()
    work_dir = script_path.parent
    script = json.loads(script_path.read_text(encoding="utf-8"))
    out_mp4 = Path(args.out).resolve() if args.out else (work_dir / "comic_movie.mp4")

    t0 = time.time()
    log(f"Loading Kokoro ONNX ({KOKORO_MODEL.name})...")
    kokoro = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))

    captions_blob = " ".join(
        (pn.get("caption") or "")
        for pg in (script.get("pages") or [])
        for pn in (pg.get("panels") or [])
    )
    story_context = " ".join([
        script.get("original_prompt", ""),
        script.get("visual_bible", ""),
        script.get("cover_prompt", ""),
        captions_blob,
    ])

    caster = VoiceCaster(
        story_context=story_context,
        narrator_voice=args.narrator_voice,
        female_voice=args.female_voice,
        male_voice=args.male_voice,
        elder_voice=args.elder_voice,
        alien_voice=args.alien_voice,
    )

    def tts_line(text: str, speaker: str, explicit_voice: str | None = None) -> tuple[np.ndarray, str]:
        voice, spd, is_alien = caster.pick(speaker, explicit_voice=explicit_voice)
        cleaned = clean_for_tts(text)
        samples, sample_rate = kokoro.create(cleaned, voice=voice, speed=spd, lang="en-us")
        samples = np.asarray(samples, dtype=np.float32)
        if sample_rate != SR:
            x_old = np.linspace(0, 1, len(samples))
            x_new = np.linspace(0, 1, int(round(len(samples) * SR / sample_rate)))
            samples = np.interp(x_new, x_old, samples).astype(np.float32)
        if is_alien and not args.no_alien_fx:
            samples = apply_alien_fx(samples, work_dir)
            voice = f"{voice}+alienFX"
        return samples, voice

    audio_chunks: list[np.ndarray] = []
    srt_cues: list[str] = []
    srt_idx = 1
    cursor_s = 0.0

    def push_audio(arr: np.ndarray, subtitle_text: str | None = None):
        nonlocal cursor_s, srt_idx
        dur = len(arr) / SR
        if subtitle_text:
            srt_cues.append(
                f"{srt_idx}\n{format_srt_time(cursor_s + 0.05)} --> {format_srt_time(cursor_s + max(0.3, dur - 0.05))}\n{subtitle_text}\n"
            )
            srt_idx += 1
        audio_chunks.append(arr)
        cursor_s += dur
        return dur

    cover_img_path = work_dir / "comic_cover.png"
    has_cover = bool(script.get("include_cover") and cover_img_path.is_file())
    pages_list = script.get("pages") or []

    raw_vid_mp4 = work_dir / "_comic_video_only.mp4"
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{OUT_W}x{OUT_H}",
            "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            str(raw_vid_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    frame_count = 0
    teaser_mp4_path: Path | None = None

    def write_frame(img: Image.Image):
        nonlocal frame_count
        if img.size != (OUT_W, OUT_H):
            img = img.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
        ff.stdin.write(img.convert("RGB").tobytes())
        frame_count += 1

    def sync_frames_to_audio(render_fn, seg_dur: float) -> Image.Image | None:
        target_total_frames = int(round(cursor_s * FPS))
        n_frames = max(1, target_total_frames - frame_count)
        last_im: Image.Image | None = None
        for i in range(n_frames):
            frac = i / max(1, n_frames - 1)
            last_im = render_fn(frac)
            write_frame(last_im)
        return last_im

    prev_full_scaled: Image.Image | None = None
    full_box = (0.0, 0.0, float(PAGE_W), float(PAGE_H))
    used_parallax_cover = False

    try:
        # --- 1. COVER SEQUENCE ---
        if has_cover:
            cover_full = Image.open(cover_img_path).convert("RGB")
            cover_scaled = cover_full.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)

            issue_no = script.get("issue_number", 1)
            title = script.get("title", "COMIC")
            subtitle = script.get("subtitle", "")
            tagline = script.get("cover_tagline", "")
            is_special = bool(script.get("special_edition"))
            has_num_in_title = (f"#{issue_no}" in title) or (f"issue {issue_no}" in title.lower())
            if is_special:
                prefix = f"SPECIAL ISSUE NUMBER {issue_no}."
            elif has_num_in_title:
                prefix = ""
            else:
                prefix = f"ISSUE NUMBER {issue_no}."
            if subtitle and subtitle.lower() not in title.lower() and subtitle.lower() not in tagline.lower():
                intro_text = f"{prefix} {title}. {subtitle}. {tagline}".strip().upper()
            else:
                intro_text = f"{prefix} {title}. {tagline}".strip().upper()
            log(f"Synthesizing Cover Intro ({args.narrator_voice}): {intro_text}")

            lead_s = args.cover_lead if args.parallax_cover else 0.4
            linger_s = args.cover_linger if args.parallax_cover else 0.6

            lead_arr = make_silence(lead_s)
            wav, _ = tts_line(intro_text, "narrator")
            linger_arr = make_silence(linger_s)

            # Mix subtle atmospheric rain / cyber-noir room tone across the full cover sequence
            cover_voice_track = np.concatenate([lead_arr, wav, linger_arr])
            cover_dur = len(cover_voice_track) / SR
            if args.parallax_cover and not args.no_cover_ambient:
                amb = make_cover_ambience(cover_dur, args.cover_fx)
                min_len = min(len(cover_voice_track), len(amb))
                cover_voice_track[:min_len] = np.clip(cover_voice_track[:min_len] + amb[:min_len], -0.98, 0.98)

            # Register subtitle timed cleanly to the spoken portion
            voice_start = cursor_s + len(lead_arr) / SR
            voice_end = voice_start + len(wav) / SR
            srt_cues.append(
                f"{srt_idx}\n{format_srt_time(voice_start + 0.05)} --> {format_srt_time(max(voice_start + 0.3, voice_end - 0.05))}\n"
                f"{title} — {tagline if tagline else subtitle}\n"
            )
            srt_idx += 1
            audio_chunks.append(cover_voice_track)
            cursor_s += cover_dur

            parallax_renderer: ParallaxCoverRenderer | None = None
            if args.parallax_cover:
                raw_name = script.get("cover_raw_image")
                raw_cover_path = (work_dir / raw_name) if raw_name else None
                try:
                    parallax_renderer = ParallaxCoverRenderer(
                        cover_img_path=cover_img_path,
                        raw_cover_path=raw_cover_path,
                        motion=args.cover_motion,
                        fx=args.cover_fx,
                        strength=args.cover_strength,
                        glow=args.cover_glow,
                        seed=int(script.get("issue_number", 1)) * 101,
                    )
                    used_parallax_cover = True
                except Exception as e:
                    log(f"WARNING: Parallax cover unavailable ({e}); falling back to classic smooth cover zoom.")
                    parallax_renderer = None

            if parallax_renderer is not None:
                log(f"Rendering special lingering 2.5D parallax cover ({cover_dur:.1f}s | motion={args.cover_motion} | fx={args.cover_fx})...")
                teaser_pipe = None
                teaser_vid_tmp = work_dir / "_parallax_teaser_only.mp4"
                if args.save_parallax_teaser:
                    teaser_pipe = subprocess.Popen(
                        [
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-f", "rawvideo", "-vcodec", "rawvideo",
                            "-pix_fmt", "rgb24",
                            "-s", f"{OUT_W}x{OUT_H}",
                            "-r", str(FPS),
                            "-i", "-",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                            str(teaser_vid_tmp),
                        ],
                        stdin=subprocess.PIPE,
                    )

                def parallax_frame(f):
                    im = parallax_renderer.render_frame(f, f * cover_dur)
                    if teaser_pipe is not None and teaser_pipe.stdin is not None:
                        teaser_pipe.stdin.write(im.tobytes())
                    return im

                last_cover_frame = sync_frames_to_audio(parallax_frame, cover_dur)
                prev_full_scaled = last_cover_frame if last_cover_frame is not None else cover_scaled

                if teaser_pipe is not None:
                    teaser_pipe.stdin.close()
                    teaser_pipe.wait()
                    teaser_wav = work_dir / "_parallax_teaser_audio.wav"
                    sf.write(str(teaser_wav), cover_voice_track, SR)
                    teaser_mp4_path = work_dir / "parallax_cover.mp4"
                    fade_t = max(0.3, cover_dur - 0.5)
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(teaser_vid_tmp),
                            "-i", str(teaser_wav),
                            "-vf", f"fade=t=in:st=0:d=0.4,fade=t=out:st={fade_t:.3f}:d=0.5",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
                            str(teaser_mp4_path),
                        ],
                        check=True,
                    )
                    teaser_vid_tmp.unlink(missing_ok=True)
                    teaser_wav.unlink(missing_ok=True)
                    log(f"  ✓ Standalone living cover teaser saved -> {teaser_mp4_path.name}")
            else:
                zoom_box = (PAGE_W * 0.03, PAGE_H * 0.02, PAGE_W * 0.97, PAGE_H * 0.96)

                def cover_frame(f):
                    if f < 0.8:
                        box = lerp_box(full_box, zoom_box, f / 0.8)
                    else:
                        box = lerp_box(zoom_box, full_box, (f - 0.8) / 0.2)
                    return render_crop_frame(cover_full, box)

                sync_frames_to_audio(cover_frame, cover_dur)
                prev_full_scaled = cover_scaled

        # --- 2. INTERIOR PAGES ---
        for pg_idx, pg in enumerate(pages_list):
            pnum = pg["page_number"]
            pg_path = work_dir / f"comic_page_{pnum:02d}.png"
            if not pg_path.is_file():
                continue
            page_full = Image.open(pg_path).convert("RGB")
            page_scaled = page_full.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)

            if prev_full_scaled is not None:
                log(f"Rendering 3D page-turn transition -> Page {pnum} ({args.turn_sec}s)...")
                turn_sfx = make_page_turn_sfx(args.turn_sec)
                push_audio(turn_sfx)
                sync_frames_to_audio(
                    lambda f, a=prev_full_scaled, b=page_scaled: render_page_turn_frame(a, b, f),
                    args.turn_sec,
                )

            push_audio(make_silence(0.75))
            sync_frames_to_audio(lambda f, im=page_scaled: im, 0.75)

            rects = panel_rects_for_page(pnum)
            cur_box = full_box

            for panel, rect in zip(pg["panels"], rects):
                pn = panel["panel_number"]
                target_box = camera_view_for_panel(rect)

                glide_s = 0.55
                push_audio(make_silence(glide_s))
                start_box = cur_box
                sync_frames_to_audio(
                    lambda f, sb=start_box, tb=target_box, im=page_full: render_crop_frame(im, lerp_box(sb, tb, f)),
                    glide_s,
                )
                cur_box = target_box

                panel_start_cursor = cursor_s
                cap = (panel.get("caption") or "").strip()
                if cap:
                    wav, v = tts_line(cap, "narrator")
                    log(f"  [P{pnum}.{pn} Narrator/{v}] {cap}")
                    push_audio(wav, subtitle_text=cap)
                    push_audio(make_silence(0.30))

                for b in (panel.get("bubbles") or []):
                    txt = (b.get("text") or "").strip()
                    spk = (b.get("speaker") or "Hero").strip()
                    if not txt:
                        continue
                    wav, v = tts_line(txt, spk, explicit_voice=b.get("voice"))
                    log(f"  [P{pnum}.{pn} {spk}/{v}] {txt}")
                    push_audio(wav, subtitle_text=f"{spk}: {txt}" if spk else txt)
                    push_audio(make_silence(0.35))

                if cursor_s - panel_start_cursor < 1.2:
                    push_audio(make_silence(1.2))

                bw = cur_box[2] - cur_box[0]
                bh = cur_box[3] - cur_box[1]
                drift_box = (
                    cur_box[0] + bw * 0.018,
                    cur_box[1] + bh * 0.018,
                    cur_box[2] - bw * 0.018,
                    cur_box[3] - bh * 0.018,
                )
                sync_frames_to_audio(
                    lambda f, sb=cur_box, db=drift_box, im=page_full: render_crop_frame(im, lerp_box(sb, db, f)),
                    cursor_s - panel_start_cursor,
                )
                cur_box = drift_box

            pull_s = 0.70
            push_audio(make_silence(pull_s))
            start_box = cur_box
            sync_frames_to_audio(
                lambda f, sb=start_box, im=page_full: render_crop_frame(im, lerp_box(sb, full_box, f)),
                pull_s,
            )

            hold_s = 0.85 if (pg_idx == len(pages_list) - 1 and script.get("quantum_outro")) else (1.2 if pg_idx == len(pages_list) - 1 else 0.45)
            push_audio(make_silence(hold_s))
            sync_frames_to_audio(lambda f, im=page_scaled: im, hold_s)
            prev_full_scaled = page_scaled

        # --- 3. FULL-SCREEN QUANTUM AI ("THE OVERSEER") EXTRO ---
        q_outro = script.get("quantum_outro")
        if isinstance(q_outro, str) and q_outro.strip():
            q_outro = {"text": q_outro.strip(), "voice": "am_onyx", "speed": 0.88}
        if isinstance(q_outro, dict) and str(q_outro.get("text") or "").strip():
            q_text = str(q_outro["text"]).strip()
            q_voice = str(q_outro.get("voice") or "am_onyx").strip()
            q_speed = float(q_outro.get("speed") or 0.88)
            outro_img_path = work_dir / "comic_outro.png"
            if not outro_img_path.is_file():
                from overseer_outro_v2 import render_overseer_outro
                render_overseer_outro(
                    quote_text=q_text,
                    out_path=outro_img_path,
                    issue_number=int(script.get("issue_number", 7)),
                    series_label=str(script.get("series_title") or "FRANKENSTEIN STACK"),
                    signature=q_outro.get("signature"),
                )

            outro_full = Image.open(outro_img_path).convert("RGB")
            outro_scaled = outro_full.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
            black_frame = Image.new("RGB", (OUT_W, OUT_H), (0, 0, 0))

            # Crisp 0.55s dip-to-black cut from final story page -> Overseer screen
            if prev_full_scaled is not None:
                dip_s = 0.55
                push_audio(make_silence(dip_s))
                def dip_frame(f, a=prev_full_scaled, b=outro_scaled, blk=black_frame):
                    if f < 0.45:
                        return Image.blend(a, blk, ease_in_out(f / 0.45))
                    elif f < 0.60:
                        return blk
                    else:
                        return Image.blend(blk, b, ease_in_out((f - 0.60) / 0.40))
                sync_frames_to_audio(dip_frame, dip_s)

            # Synthesize deliberate deep Quantum AI voice over cold server-room hum
            log(f"Rendering Full-Screen Quantum AI Extro ({q_voice} @ {q_speed}x): {q_text}")
            q_spoken = clean_for_tts(q_text)
            q_samples, q_sr = kokoro.create(q_spoken, voice=q_voice, speed=q_speed, lang="en-us")
            q_wav = np.asarray(q_samples, dtype=np.float32)
            if q_sr != SR:
                x_old = np.linspace(0.0, 1.0, len(q_wav))
                x_new = np.linspace(0.0, 1.0, int(round(len(q_wav) * SR / q_sr)))
                q_wav = np.interp(x_new, x_old, q_wav).astype(np.float32)
            caster.cast["quantum ai"] = (q_voice, q_speed, False)

            lead_arr = make_silence(0.95)
            linger_arr = make_silence(2.25)
            outro_track = np.concatenate([lead_arr, q_wav, linger_arr])
            outro_dur = len(outro_track) / SR
            amb = make_cover_ambience(outro_dur, "glitch") * 1.15
            min_l = min(len(outro_track), len(amb))
            outro_track[:min_l] = np.clip(outro_track[:min_l] + amb[:min_l], -0.98, 0.98)

            v_start = cursor_s + len(lead_arr) / SR
            v_end = v_start + len(q_wav) / SR
            srt_cues.append(
                f"{srt_idx}\n{format_srt_time(v_start + 0.03)} --> {format_srt_time(max(v_start + 0.3, v_end + 0.35))}\n"
                f"QUANTUM AI: {q_text}\n"
            )
            srt_idx += 1
            audio_chunks.append(outro_track)
            cursor_s += outro_dur

            # Slow chilling push-in zoom toward the glowing monitor screen
            ow, oh = outro_full.size
            outro_start = (0.0, 0.0, float(ow), float(oh))
            outro_end = (ow * 0.024, oh * 0.020, ow * 0.976, oh * 0.972)
            sync_frames_to_audio(
                lambda f, sb=outro_start, eb=outro_end, im=outro_full: render_crop_frame(im, lerp_box(sb, eb, f)),
                outro_dur,
            )

    finally:
        ff.stdin.close()
        ret = ff.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg raw video encode failed with exit code {ret}")

    full_audio = np.concatenate(audio_chunks) if audio_chunks else make_silence(1.0)
    wav_tmp = work_dir / "_comic_audio.wav"
    sf.write(str(wav_tmp), full_audio, SR)

    full_mp3 = work_dir / "comic_audio.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(wav_tmp),
            "-ar", "44100", "-ac", "2", "-b:a", "192k",
            str(full_mp3),
        ],
        check=True,
    )

    total_dur = len(full_audio) / SR
    fade_out_st = max(0.5, total_dur - 0.6)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_vid_mp4),
            "-i", str(full_mp3),
            "-vf", f"fade=t=in:st=0:d=0.45,fade=t=out:st={fade_out_st:.3f}:d=0.6",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            str(out_mp4),
        ],
        check=True,
    )

    fb_mp4 = out_mp4.with_name(f"{out_mp4.stem}_fb_512x768.mp4")
    if not args.no_fb:
        log(f"Exporting Facebook / mobile 512x768 copy -> {fb_mp4.name}...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(out_mp4),
                "-vf", "scale=512:768:flags=lanczos",
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(fb_mp4),
            ],
            check=True,
        )

    srt_path = work_dir / "comic_movie.srt"
    srt_path.write_text("\n".join(srt_cues) + "\n", encoding="utf-8")

    voice_cast = caster.summary_dict(alien_fx_enabled=not args.no_alien_fx)
    info_path = work_dir / "comic_movie_info.json"
    info_path.write_text(
        json.dumps(
            {
                "version": "comic_to_mp4_v6",
                "parallax_cover": used_parallax_cover,
                "cover_motion": args.cover_motion if used_parallax_cover else None,
                "cover_fx": args.cover_fx if used_parallax_cover else None,
                "parallax_teaser_mp4": str(teaser_mp4_path) if (teaser_mp4_path and teaser_mp4_path.is_file()) else None,
                "title": script.get("title", ""),
                "issue_number": script.get("issue_number", 1),
                "prompt": script.get("original_prompt", ""),
                "duration_sec": round(total_dur, 2),
                "voice_cast": voice_cast,
                "youtube_mp4": str(out_mp4),
                "facebook_mp4": str(fb_mp4) if (not args.no_fb and fb_mp4.is_file()) else None,
                "audio_mp3": str(full_mp3),
                "subtitles_srt": str(srt_path),
                "rendered_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    raw_vid_mp4.unlink(missing_ok=True)
    wav_tmp.unlink(missing_ok=True)

    elapsed = round(time.time() - t0, 1)
    cast_str = ", ".join(f"{k}={v}" for k, v in voice_cast.items())
    print("\n" + "=" * 68)
    print(f"  COMIC MOVIE v6 COMPLETE in {elapsed}s!  ({total_dur:.1f}s video)")
    print(f"  Living Parallax Cover: {'YES (' + args.cover_motion + ' + ' + args.cover_fx + ')' if used_parallax_cover else 'NO'}")
    print(f"  Voice Cast:            {cast_str}")
    print(f"  YouTube HD (720x1080): {out_mp4} ({out_mp4.stat().st_size // 1024} KB)")
    if not args.no_fb and fb_mp4.is_file():
        print(f"  Facebook  (512x768):   {fb_mp4} ({fb_mp4.stat().st_size // 1024} KB)")
    if teaser_mp4_path and teaser_mp4_path.is_file():
        print(f"  Cover Teaser MP4:      {teaser_mp4_path} ({teaser_mp4_path.stat().st_size // 1024} KB)")
    print("=" * 68)


if __name__ == "__main__":
    main()
