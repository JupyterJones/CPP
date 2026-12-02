#!/usr/bin/env python3
"""
orchestrator_v5.py — Automated Prompt-to-Video Comic Application (Bubble-Free Art + Multi-Page + story.json + record.js)
========================================================================================================================
Single-command end-to-end pipeline wrapping our existing working scripts
WITHOUT modifying comic_book_v1.py or lan_gallery_v2.py:

  Stage 1: Script + Comic Art  -> Writes comic_script.json cleanly PAGE-BY-PAGE via streaming
                                  Ollama (1800s timeouts, 2500-token cap + 3x JSON auto-retry,
                                  bubble-free art style presets & prompt sanitizer so FLUX.2
                                  never draws fake speech bubbles!), unloads Ollama cleanly,
                                  then runs comic_book_v1.py --from-json to draw all art on
                                  Vulkan FLUX.2 + typeset crisp Pillow bubbles + PDF.
  Stage 2: comic_to_mp4_v3.py  -> Multi-gender & multi-voice Kokoro narration + 3D page turns
                                  + YouTube HD (720x1080) & Facebook/Mobile (512x768) MP4s
  Stage 3: Publish + record.js -> Copies uniquely named MP4s + metadata-*.json into novel_images/
                                  (for Phone LAN Gallery :5000) and logs every video to record.js

v5 Upgrades:
  - Bubble-free FLUX.2 art: removed all negative/trigger words ("comic book", "speech bubbles",
    "text", "letters", "borders") from style presets and cover prompts + sanitizes panel
    image_prompts so FLUX.2 paints pure clean artwork and Pillow draws the ONLY bubbles!
  - Eliminated mid-JSON truncation: raised num_predict to 2048 (plan) / 2500 (per page) +
    automatic 3x JSON retry with 1800s (30-minute) streaming timeouts.

Examples:
  # Run from story.json (single story or batch list of stories):
  python3 orchestrator_v5.py --prompt-file story.json
  python3 orchestrator_v5.py story.json

  # Or directly from the command line (smart defaults: Cover + 1 Page + auto Issue #):
  python3 orchestrator_v5.py --prompt "Wonder Woman and Batman team up against a giant robot" --pages 2
"""

import argparse
import datetime
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
COMIC_SCRIPT = BASE_DIR / "comic_book_v1.py"
VIDEO_SCRIPT = BASE_DIR / "comic_to_mp4_v3.py"
_LOCAL_VENV_PY = BASE_DIR / "venv" / "bin" / "python3"
KOKORO_PYTHON = Path(os.environ.get(
    "KOKORO_PYTHON",
    str(_LOCAL_VENV_PY if _LOCAL_VENV_PY.is_file() else Path("/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python3")),
))
COMICS_ROOT = BASE_DIR / "comics"
NOVEL_IMAGES_DIR = BASE_DIR / "novel_images"
DEFAULT_RECORD_JS = BASE_DIR / "record.js"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
GALLERY_PORT = int(os.environ.get("PORT", "5000"))

# Bubble-free art style presets: ZERO mention of "comic book", "speech bubbles", "text", "words", or "borders"
# so FLUX.2 paints pure clean artwork and Pillow adds the ONLY speech bubbles and panel frames.
STYLE_PRESETS = {
    "vintage60s": (
        "1960s retro gouache and bold black ink illustration, halftone dot shading, "
        "vivid warm nostalgic colors, dynamic dramatic lighting, 3D sculpted textures, "
        "expressive characters, full-bleed clean painted artwork"
    ),
    "cartoon": (
        "vibrant 2D animated feature film illustration, crisp bold ink outlines, "
        "expressive characters, bright cel shading, full-bleed clean painted artwork"
    ),
    "noir": (
        "gritty 1950s noir painted illustration, heavy ink shadows, stark chiaroscuro lighting, "
        "muted vintage palette with crimson accents, full-bleed clean painted artwork"
    ),
    "cinematic": (
        "painted cinematic film still illustration, dramatic lighting, rich atmospheric colors, "
        "detailed textures, expressive characters, full-bleed clean artwork"
    ),
}

# Patterns that accidentally trigger FLUX.2 to paint fake gibberish bubbles/text/frames
ART_TRIGGER_RE = re.compile(
    r"\b(?:strictly\s+)?(?:no\s+)?(?:speech\s+bubbles?|word\s+balloons?|thought\s+bubbles?|"
    r"dialogue\s+bubbles?|comic\s+book(?:\s+cover|\s+style|\s+panel|\s+page)?|"
    r"caption\s+box(?:es)?|text\s+box(?:es)?|panel\s+borders?|sound\s+effects?|"
    r"no\s+text|no\s+words|no\s+letters|no\s+borders|no\s+captions)\b",
    flags=re.IGNORECASE,
)


def log(msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [ORCH v5] {msg}", flush=True)


def slugify(text: str, max_len: int = 34) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").lower()).strip("_")
    return s[:max_len].strip("_") or "comic"


def sanitize_art_prompt(text: str) -> str:
    """Strip bubble/comic/text trigger phrases so FLUX.2 paints pure clean art."""
    cleaned = ART_TRIGGER_RE.sub("", text or "")
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.")
    return cleaned


def resolve_script_json(path_str: str) -> Path:
    p = Path(path_str).expanduser().resolve()
    if p.is_dir():
        candidate = p / "comic_script.json"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"No comic_script.json found inside directory: {p}")
    if p.is_file():
        return p
    raise FileNotFoundError(f"Comic script not found: {p}")


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.1.1", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def is_port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except Exception:
        return False


def http_json(url: str, payload: dict | None = None, timeout: int = 1800) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_chat_json(
    model: str,
    sys_prompt: str,
    user_msg: str,
    num_predict: int = 2500,
    timeout: int = 1800,
    max_attempts: int = 3,
) -> dict:
    """
    Call Ollama with streaming enabled, long 1800s timeouts, generous num_predict,
    and automatic retry if the model ever returns truncated or malformed JSON.
    """
    sd_already_live = False
    try:
        http_json("http://127.0.0.1:1234/sdcpp/v1/capabilities", timeout=2)
        sd_already_live = True
    except Exception:
        pass

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        cur_predict = num_predict + (attempt - 1) * 1024
        opts = {"temperature": 0.70 if attempt == 1 else 0.55, "num_predict": cur_predict}
        if sd_already_live:
            opts["num_gpu"] = 0

        cur_user_msg = user_msg
        if attempt > 1:
            cur_user_msg += (
                "\nIMPORTANT: Keep each image_prompt concise (under 35 words) and ensure "
                "every JSON quote and closing brace is complete and valid."
            )

        body = {
            "model": model,
            "stream": True,
            "format": "json",
            "options": opts,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": cur_user_msg},
            ],
        }
        if "qwen3" in model.lower():
            body["think"] = False

        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chunks: list[str] = []
        done_reason = ""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    piece = (obj.get("message") or {}).get("content", "")
                    if piece:
                        chunks.append(piece)
                    if obj.get("done"):
                        done_reason = str(obj.get("done_reason") or "")
                        break

            raw = "".join(chunks).strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            return json.loads(raw)
        except Exception as e:
            last_err = e
            log(f"  ! Ollama JSON attempt {attempt}/{max_attempts} failed ({type(e).__name__}: {e}; done_reason={done_reason or 'n/a'}). Retrying...")

    raise RuntimeError(f"Ollama failed to return valid JSON after {max_attempts} attempts: {last_err}")


def unload_ollama(model: str):
    try:
        http_json(f"{OLLAMA_URL}/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        time.sleep(3)
    except Exception:
        pass


def generate_multipage_comic_script(
    display_prompt: str,
    characters: str,
    setting: str,
    page_beats: list[str],
    num_pages: int,
    include_cover: bool,
    style_desc: str,
    ollama_model: str,
    issue_num: int,
    title_override: str | None,
    base_seed: int,
) -> Path:
    """
    Generate a cohesive comic_script.json one focused streaming Ollama call at a time
    (1 call for cover + visual bible, then 1 call per page of 4 panels).
    Uses bubble-free art descriptions so FLUX.2 never paints fake speech bubbles!
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    work_dir = COMICS_ROOT / f"{ts}_{slugify(display_prompt)}"
    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / "comic_script.json"

    log(f"Stage 1A/3: Writing script page-by-page with Ollama ({ollama_model}, cover={include_cover}, pages={num_pages}, timeout=1800s)...")

    try:
        plan_sys = (
            "You are a classic 1960s adventure and drama storyteller. Return ONLY valid JSON.\n"
            "Rules:\n"
            "1. Create a concise 'visual_bible' (under 50 words) describing exact character appearances, clothes, and setting.\n"
            "2. Create 'cover_prompt' (under 40 words, pure painted visual scene ONLY) and 'cover_tagline' (4-8 words).\n"
            "3. Create 'page_plans': a JSON array of EXACTLY the requested number of short 1-sentence story beats.\n"
            "Schema:\n"
            "{\n"
            '  "title": "SHORT TITLE",\n'
            '  "cover_tagline": "SHORT PUNCHY TAGLINE",\n'
            '  "cover_prompt": "Pure visual painted scene description...",\n'
            '  "visual_bible": "Concise consistent character and setting visual description...",\n'
            '  "page_plans": ["Page 1 beat...", "Page 2 beat..."]\n'
            "}"
        )
        plan_user = (
            f"Story premise: {display_prompt}\n"
            f"Title: {title_override or '(invent a great 2-4 word title)'}\n"
            f"Number of pages: {num_pages}\n"
            + (f"Characters: {characters}\n" if characters else "")
            + (f"Setting: {setting}\n" if setting else "")
            + (f"Suggested page beats: {json.dumps(page_beats)}\n" if page_beats else "")
            + "Return valid JSON only."
        )
        plan = ollama_chat_json(ollama_model, plan_sys, plan_user, num_predict=2048, timeout=1800)

        title = (title_override or plan.get("title") or "UNTITLED COMIC").strip().upper()
        visual_bible = sanitize_art_prompt(str(plan.get("visual_bible") or f"{characters} {setting}".strip() or display_prompt))
        if characters and characters.lower()[:20] not in visual_bible.lower():
            visual_bible = sanitize_art_prompt(f"{characters} {visual_bible}")
        if setting and setting.lower()[:20] not in visual_bible.lower():
            visual_bible = sanitize_art_prompt(f"{visual_bible}. Setting: {setting}")

        raw_plans = [str(x).strip() for x in (plan.get("page_plans") or []) if str(x).strip()]
        effective_beats: list[str] = []
        for idx in range(num_pages):
            if idx < len(page_beats) and str(page_beats[idx]).strip():
                effective_beats.append(str(page_beats[idx]).strip())
            elif idx < len(raw_plans):
                effective_beats.append(raw_plans[idx])
            else:
                effective_beats.append(f"Page {idx + 1} of {num_pages}: continue the story cleanly toward the ending.")

        log(f"  ✓ Story Bible & Cover planned -> Title: {title}")

        pages_out: list[dict] = []
        prev_summary = ""

        page_sys = (
            "You are a classic 1960s storyteller and storyboard artist. Return ONLY valid JSON.\n"
            "Rules:\n"
            "1. Write EXACTLY 4 sequential panels for THIS single page (panel_number 1, 2, 3, 4).\n"
            "2. Each panel MUST have a DIFFERENT visual moment and camera angle (wide shot, medium shot, close-up, reaction shot) and a concise 'image_prompt' (20-40 words).\n"
            "3. Keep spoken dialogue short (4-14 words), natural, grammatical English. Use clear speaker names (e.g., 'Old Man', 'Old Friend', 'Wife', 'Wonder Woman', 'Alien').\n"
            "4. In 'image_prompt', describe ONLY the live visual scene, people, clothes, pose, camera angle, and lighting—keep it a pure photograph/painting description.\n"
            "Schema:\n"
            "{\n"
            '  "panels": [\n'
            "    {\n"
            '      "panel_number": 1,\n'
            '      "caption": "SHORT NARRATOR CAPTION (0-12 WORDS)",\n'
            '      "bubbles": [\n'
            '        {"speaker": "Speaker Name", "side": "left", "text": "SHORT DIALOGUE LINE!"}\n'
            "      ],\n"
            '      "image_prompt": "Concise camera angle, characters, clothes, action, expression, lighting, setting"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        for p_idx in range(1, num_pages + 1):
            beat = effective_beats[p_idx - 1]
            log(f"  Writing Page {p_idx}/{num_pages}...")
            page_user = (
                f"Story title: {title}\n"
                f"Overall story: {display_prompt}\n"
                f"Visual bible (keep character clothes/looks consistent in every image_prompt): {visual_bible}\n"
                + (f"What already happened on previous page(s): {prev_summary}\n" if prev_summary else "")
                + f"THIS PAGE (Page {p_idx} of {num_pages}) MUST COVER: {beat}\n"
                + "Write EXACTLY 4 distinct sequential panels for this page. Return valid JSON only."
            )
            pg_raw = ollama_chat_json(ollama_model, page_sys, page_user, num_predict=2500, timeout=1800)
            panels_in = (pg_raw.get("panels") or [])[:4]
            while len(panels_in) < 4:
                panels_in.append({
                    "panel_number": len(panels_in) + 1,
                    "caption": "",
                    "bubbles": [],
                    "image_prompt": f"{beat}, cinematic medium shot, {visual_bible}",
                })

            clean_panels = []
            page_recap_bits = []
            for idx, pn in enumerate(panels_in, start=1):
                cap = str(pn.get("caption") or "").strip().upper()
                bubs = []
                for b in (pn.get("bubbles") or [])[:2]:
                    txt = str(b.get("text") or "").strip().upper()
                    if not txt:
                        continue
                    side = str(b.get("side") or ("left" if len(bubs) == 0 else "right")).lower().strip()
                    if side not in ("left", "right"):
                        side = "left" if len(bubs) == 0 else "right"
                    spk = str(b.get("speaker") or "Hero").strip()
                    bubs.append({"speaker": spk, "side": side, "text": txt})
                ip = sanitize_art_prompt(str(pn.get("image_prompt") or beat))
                full_ip = f"{ip}, {style_desc}"
                clean_panels.append({
                    "panel_number": idx,
                    "caption": cap,
                    "bubbles": bubs,
                    "image_prompt": full_ip,
                })
                b_str = " | ".join(f'{b["speaker"]}: "{b["text"]}"' for b in bubs)
                log(f"    P{p_idx}.{idx}: {cap} {b_str}".strip())
                if cap:
                    page_recap_bits.append(cap)
                elif b_str:
                    page_recap_bits.append(b_str)

            pages_out.append({"page_number": p_idx, "panels": clean_panels})
            prev_summary = (prev_summary + " " + f"Page {p_idx}: " + "; ".join(page_recap_bits[:3])).strip()

    finally:
        unload_ollama(ollama_model)

    cover_prompt_base = sanitize_art_prompt(str(plan.get("cover_prompt") or display_prompt))
    cover_prompt = (
        f"{cover_prompt_base}, {visual_bible}, dramatic vertical painted illustration composition "
        f"with wide open sky space along the top quarter, {style_desc}"
    )
    cover_tagline = str(plan.get("cover_tagline") or "AN UNFORGETTABLE TALE!").strip().upper()

    script_obj = {
        "title": title,
        "cover_tagline": cover_tagline,
        "cover_prompt": cover_prompt,
        "visual_bible": visual_bible,
        "pages": pages_out,
        "issue_number": issue_num,
        "price_badge": "12¢",
        "include_cover": include_cover,
        "original_prompt": display_prompt,
        "style_desc": style_desc,
        "ollama_model": ollama_model,
        "base_seed": base_seed,
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    script_path.write_text(json.dumps(script_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"  ✓ Script saved -> {script_path}")
    return script_path


def load_records(record_path: Path) -> list[dict]:
    if not record_path.is_file():
        return []
    raw = record_path.read_text(encoding="utf-8")
    m = re.search(r"const\s+VIDEO_RECORDS\s*=\s*(\[[\s\S]*?\])\s*;", raw)
    if not m:
        i = raw.find("[")
        j = raw.rfind("]")
        if i == -1 or j == -1 or j < i:
            return []
        arr_text = raw[i: j + 1]
    else:
        arr_text = m.group(1)
    try:
        data = json.loads(arr_text)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        log(f"WARNING: Could not parse existing {record_path}; preserving backup and starting fresh list.")
        backup = record_path.with_suffix(".js.bak")
        shutil.copy2(record_path, backup)
        return []


def save_records(record_path: Path, records: list[dict]):
    record_path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(records, indent=2, ensure_ascii=False)
    js_content = (
        "// record.js — Auto-maintained log of all comic videos created by orchestrator_v5.py\n"
        "// Valid JavaScript (browser & Node.js) with embedded JSON array.\n"
        f"const VIDEO_RECORDS = {body};\n\n"
        'if (typeof window !== "undefined") {\n'
        "  window.VIDEO_RECORDS = VIDEO_RECORDS;\n"
        "}\n"
        'if (typeof module !== "undefined" && module.exports) {\n'
        "  module.exports = VIDEO_RECORDS;\n"
        "}\n"
    )
    tmp = record_path.with_name(f".{record_path.name}.tmp.{os.getpid()}")
    tmp.write_text(js_content, encoding="utf-8")
    os.replace(tmp, record_path)


def next_issue_number(records: list[dict]) -> int:
    highest = 0
    for rec in records:
        try:
            n = int(rec.get("issue_number", 0))
            if n > highest:
                highest = n
        except (TypeError, ValueError):
            continue
    return highest + 1


def run_streaming(cmd: list[str], capture_regex: re.Pattern | None = None) -> tuple[int, str | None, str]:
    matched: str | None = None
    tail_lines: list[str] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail_lines.append(line)
            if len(tail_lines) > 40:
                tail_lines.pop(0)
            if capture_regex is not None:
                m = capture_regex.search(line)
                if m:
                    matched = m.group(1).strip()
    except KeyboardInterrupt:
        proc.terminate()
        raise
    ret = proc.wait()
    return ret, matched, "".join(tail_lines)


def find_newest_script_since(since_ts: float) -> Path | None:
    if not COMICS_ROOT.is_dir():
        return None
    candidates = []
    for p in COMICS_ROOT.glob("*/comic_script.json"):
        try:
            mt = p.stat().st_mtime
            if mt >= since_ts - 2.0:
                candidates.append((mt, p))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def atomic_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def publish_video_to_dir(
    src_mp4: Path,
    dest_dir: Path,
    stem: str,
    variant_label: str,
    width: int,
    height: int,
    script_data: dict,
    script_path: Path,
    display_prompt: str,
    voice_cast: dict | None = None,
    write_metadata: bool = True,
) -> tuple[Path, Path | None]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    vid_name = f"{stem}.mp4"
    dst_vid = dest_dir / vid_name
    atomic_copy(src_mp4, dst_vid)

    dst_meta: Path | None = None
    if write_metadata:
        meta_name = f"metadata-{stem}.json"
        dst_meta = dest_dir / meta_name
        title = script_data.get("title", "COMIC")
        issue_no = script_data.get("issue_number", 1)
        meta = {
            "video_file": vid_name,
            "metadata_file": meta_name,
            "video_path": str(dst_vid),
            "metadata_path": str(dst_meta),
            "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "model": "comic_book_v1 + comic_to_mp4_v3 (Kokoro ONNX) + orchestrator_v5",
            "prompt": f"[ISSUE #{issue_no} | {title} ({variant_label})] {display_prompt}".strip(),
            "original_prompt": display_prompt,
            "comic_title": title,
            "issue_number": issue_no,
            "variant": variant_label,
            "width": width,
            "height": height,
            "seed": script_data.get("base_seed", ""),
            "voice_cast": voice_cast or {},
            "file_size_bytes": dst_vid.stat().st_size,
            "source_mp4": str(src_mp4),
            "comic_script_path": str(script_path),
        }
        tmp_meta = dst_meta.with_name(f".{meta_name}.tmp.{os.getpid()}")
        tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_meta, dst_meta)

    return dst_vid, dst_meta


def load_story_jobs(prompt_file_path: Path) -> list[dict]:
    raw = json.loads(prompt_file_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "stories" in raw and isinstance(raw["stories"], list):
            jobs = raw["stories"]
        else:
            jobs = [raw]
    elif isinstance(raw, list):
        jobs = raw
    else:
        raise ValueError(f"Expected JSON object or list in {prompt_file_path}")
    return [j for j in jobs if isinstance(j, dict)]


def run_single_job(job: dict, cli_args, record_path: Path, source_json_file: Path | None = None):
    t0 = time.time()
    records = load_records(record_path)
    auto_issue = next_issue_number(records)

    voices_cfg = job.get("voices") if isinstance(job.get("voices"), dict) else {}
    video_cfg = job.get("video") if isinstance(job.get("video"), dict) else {}

    pages = cli_args.pages if cli_args.pages is not None else int(job.get("pages", 1))
    cover = cli_args.cover if cli_args.cover is not None else bool(job.get("cover", True))
    title = cli_args.title if cli_args.title is not None else (job.get("title") or None)

    job_issue = job.get("issue")
    if cli_args.issue is not None:
        chosen_issue = cli_args.issue
    elif job_issue is not None:
        chosen_issue = int(job_issue)
    else:
        chosen_issue = auto_issue

    style = cli_args.style if cli_args.style is not None else str(job.get("style") or "vintage60s")
    style_desc = STYLE_PRESETS.get(style.lower().strip(), sanitize_art_prompt(style))
    model = cli_args.model if cli_args.model is not None else str(job.get("model") or "llama3.2:3b")
    seed = cli_args.seed if cli_args.seed is not None else int(job.get("seed", -1))
    base_seed = random.randint(1000, 2000000000) if seed < 0 else seed
    steps = cli_args.steps if cli_args.steps is not None else int(job.get("steps", 4))

    narrator_voice = cli_args.narrator_voice or str(voices_cfg.get("narrator") or "bm_george")
    female_voice = cli_args.female_voice or str(voices_cfg.get("female") or "af_bella")
    male_voice = cli_args.male_voice or str(voices_cfg.get("male") or "am_michael")
    elder_voice = cli_args.elder_voice or str(voices_cfg.get("elder") or "am_adam")
    alien_voice = cli_args.alien_voice or str(voices_cfg.get("alien") or "am_fenrir")
    no_alien_fx = cli_args.no_alien_fx or (voices_cfg.get("alien_fx") is False)

    turn_sec = cli_args.turn_sec if cli_args.turn_sec is not None else float(video_cfg.get("turn_sec", 1.0))
    no_fb = cli_args.no_fb or (video_cfg.get("create_facebook_copy") is False)
    no_video = cli_args.no_video
    no_publish = cli_args.no_publish or (video_cfg.get("publish_to_phone") is False)
    publish_mode = str(video_cfg.get("publish_mode") or "both").lower()
    yt_only = cli_args.yt_only or (publish_mode == "yt_only")
    fb_only = cli_args.fb_only or (publish_mode == "fb_only")

    display_prompt = str(job.get("prompt") or "").strip()
    characters = str(job.get("characters") or "").strip()
    setting = str(job.get("setting") or "").strip()
    page_beats = [str(b).strip() for b in (job.get("page_beats") or []) if str(b).strip()]

    script_path: Path | None = None

    print("=" * 72)
    print("  ORCHESTRATOR v5 — Automated Prompt-to-Video Comic Pipeline")
    if source_json_file:
        print(f"  Story File: {source_json_file}")
    if display_prompt:
        print(f"  Prompt:     {display_prompt}")
        print(f"  Title:      {title or '(auto-generated)'}  |  Issue #: {chosen_issue}  |  Cover: {cover}  |  Pages: {pages}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # STAGE 1: Comic Script + Artwork + Typesetting (comic_book_v1.py untouched)
    # ------------------------------------------------------------------
    if cli_args.publish_only:
        script_path = resolve_script_json(cli_args.publish_only)
        log(f"Stage 1/3: Skipped (--publish-only using {script_path})")
    elif cli_args.from_comic:
        script_path = resolve_script_json(cli_args.from_comic)
        log(f"Stage 1/3: Skipped (--from-comic using {script_path})")
    elif cli_args.reletter:
        script_path = resolve_script_json(cli_args.reletter)
        log(f"Stage 1/3: Re-lettering comic via comic_book_v1.py ({script_path.parent.name})...")
        ret1, _, _ = run_streaming([sys.executable, str(COMIC_SCRIPT), "--reletter", str(script_path)])
        if ret1 != 0:
            sys.exit(ret1)
    elif cli_args.from_json:
        script_path = resolve_script_json(cli_args.from_json)
        log(f"Stage 1/3: Resuming comic via comic_book_v1.py --from-json ({script_path.parent.name})...")
        ret1, _, _ = run_streaming([sys.executable, str(COMIC_SCRIPT), "--from-json", str(script_path), "--steps", str(steps)])
        if ret1 != 0:
            sys.exit(ret1)
    else:
        # Always use streaming + 1800s-timeout + bubble-free page-by-page scriptwriter!
        if pages >= 1 or cover:
            script_path = generate_multipage_comic_script(
                display_prompt=display_prompt,
                characters=characters,
                setting=setting,
                page_beats=page_beats,
                num_pages=max(0, pages),
                include_cover=cover,
                style_desc=style_desc,
                ollama_model=model,
                issue_num=chosen_issue,
                title_override=title,
                base_seed=base_seed,
            )
            log(f"Stage 1B/3: Drawing clean bubble-free art & typesetting via comic_book_v1.py --from-json ({script_path.parent.name})...")
            ret1, _, _ = run_streaming([
                sys.executable, str(COMIC_SCRIPT),
                "--from-json", str(script_path),
                "--steps", str(steps),
            ])
            if ret1 != 0:
                log(f"ERROR: comic_book_v1.py exited with code {ret1}. Stopping pipeline.")
                sys.exit(ret1)
        log(f"Stage 1/3 complete -> {script_path}")

    assert script_path is not None
    work_dir = script_path.parent
    script_data = json.loads(script_path.read_text(encoding="utf-8"))
    comic_title = script_data.get("title", "COMIC")
    if not display_prompt:
        display_prompt = str(script_data.get("original_prompt") or "").splitlines()[0].strip()

    if cli_args.from_comic or cli_args.publish_only or cli_args.reletter or cli_args.from_json:
        record_issue = cli_args.issue if cli_args.issue is not None else int(script_data.get("issue_number", chosen_issue))
    else:
        record_issue = int(script_data.get("issue_number", chosen_issue))

    log(f"Active Prompt: {display_prompt}")

    if no_video:
        elapsed = round(time.time() - t0, 1)
        log(f"Done in {elapsed}s (--no-video set). Comic saved at {work_dir}")
        return

    # ------------------------------------------------------------------
    # STAGE 2: Video Generation (comic_to_mp4_v3.py — multi-gender voices)
    # ------------------------------------------------------------------
    yt_mp4 = work_dir / "comic_movie.mp4"
    fb_mp4 = work_dir / "comic_movie_fb_512x768.mp4"

    if cli_args.publish_only:
        log("Stage 2/3: Skipped (--publish-only)")
    else:
        log(f"Stage 2/3: Creating multi-voice video for Issue #{record_issue} '{comic_title}' via comic_to_mp4_v3.py...")
        cmd2 = [
            str(KOKORO_PYTHON),
            str(VIDEO_SCRIPT),
            str(script_path),
            "--narrator-voice", narrator_voice,
            "--female-voice", female_voice,
            "--male-voice", male_voice,
            "--elder-voice", elder_voice,
            "--alien-voice", alien_voice,
            "--turn-sec", str(turn_sec),
        ]
        if no_alien_fx:
            cmd2.append("--no-alien-fx")
        if no_fb:
            cmd2.append("--no-fb")

        ret2, _, _ = run_streaming(cmd2)
        if ret2 != 0:
            log(f"ERROR: comic_to_mp4_v3.py exited with code {ret2}. Stopping pipeline.")
            sys.exit(ret2)
        log("Stage 2/3 complete!")

    movie_info_path = work_dir / "comic_movie_info.json"
    movie_info = {}
    if movie_info_path.is_file():
        try:
            movie_info = json.loads(movie_info_path.read_text(encoding="utf-8"))
        except Exception:
            movie_info = {}
    voice_cast = movie_info.get("voice_cast") or {}
    duration_sec = movie_info.get("duration_sec")

    # ------------------------------------------------------------------
    # STAGE 3: Publish MP4s + Metadata to novel_images/ & Append record.js
    # ------------------------------------------------------------------
    published: list[tuple[Path, Path | None]] = []
    extra_copied: list[Path] = []

    if no_publish:
        log("Stage 3/3: Skipped publishing to novel_images/ (--no-publish)")
    else:
        log(f"Stage 3/3: Publishing video(s) to {NOVEL_IMAGES_DIR} for Phone LAN Gallery...")
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        title_slug = slugify(comic_title, max_len=28)
        issue_tag = f"issue{record_issue:02d}"

        targets: list[tuple[Path, str, str, int, int]] = []
        if not fb_only and yt_mp4.is_file():
            targets.append((yt_mp4, f"video-{ts}_{issue_tag}_{title_slug}_youtube_720x1080", "YouTube HD 720x1080", 720, 1080))
        if not yt_only and not no_fb and fb_mp4.is_file():
            targets.append((fb_mp4, f"video-{ts}_{issue_tag}_{title_slug}_facebook_512x768", "Facebook 512x768", 512, 768))

        if not targets:
            log(f"ERROR: No rendered MP4 files found in {work_dir} to publish!")
            sys.exit(1)

        for src, stem, label, w, h in targets:
            dst_vid, dst_meta = publish_video_to_dir(
                src_mp4=src,
                dest_dir=NOVEL_IMAGES_DIR,
                stem=stem,
                variant_label=label,
                width=w,
                height=h,
                script_data=script_data,
                script_path=script_path,
                display_prompt=display_prompt,
                voice_cast=voice_cast,
                write_metadata=True,
            )
            published.append((dst_vid, dst_meta))
            kb = dst_vid.stat().st_size // 1024
            log(f"  ✓ Published {label}: {dst_vid.name} ({kb} KB)")

            for extra in cli_args.extra_dir:
                ed = Path(extra).expanduser().resolve()
                e_dst, _ = publish_video_to_dir(
                    src_mp4=src,
                    dest_dir=ed,
                    stem=stem,
                    variant_label=label,
                    width=w,
                    height=h,
                    script_data=script_data,
                    script_path=script_path,
                    display_prompt=display_prompt,
                    voice_cast=voice_cast,
                    write_metadata=False,
                )
                extra_copied.append(e_dst)
                log(f"  ✓ Also copied to: {e_dst}")

    records = load_records(record_path)
    new_entry = {
        "record_id": len(records) + 1,
        "issue_number": record_issue,
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "title": comic_title,
        "prompt": display_prompt,
        "story_file": str(source_json_file) if source_json_file else None,
        "pages": len(script_data.get("pages") or []),
        "has_cover": bool(script_data.get("include_cover", False)),
        "duration_sec": duration_sec,
        "voice_cast": voice_cast,
        "comic_folder": str(work_dir),
        "comic_script": str(script_path),
        "youtube_mp4": str(yt_mp4) if yt_mp4.is_file() else None,
        "facebook_mp4": str(fb_mp4) if fb_mp4.is_file() else None,
        "published_novel_images": [str(vp) for vp, _ in published],
    }
    records.append(new_entry)
    save_records(record_path, records)
    log(f"  ✓ Logged Issue #{record_issue} to {record_path} (total records: {len(records)})")

    elapsed = round(time.time() - t0, 1)
    lan_ip = detect_lan_ip()
    gallery_live = is_port_open(GALLERY_PORT)
    next_iss = next_issue_number(records)
    cast_str = ", ".join(f"{k}={v}" for k, v in voice_cast.items()) if voice_cast else "(see log)"

    print("\n" + "=" * 72)
    print(f"  ALL DONE in {elapsed}s!   Issue #{record_issue}: {comic_title}")
    print(f"  Prompt:          {display_prompt}")
    print(f"  Voice Cast:      {cast_str}")
    print(f"  Project folder:  {work_dir}")
    print(f"  Comic script:    {script_path}")
    print(f"  Record log:      {record_path}  ({len(records)} video(s) logged; next auto Issue #{next_iss})")
    if published:
        print(f"  Published to Phone Gallery ({NOVEL_IMAGES_DIR}):")
        for vp, _mp in published:
            print(f"    - {vp.name} ({vp.stat().st_size // 1024} KB)")
    if extra_copied:
        print("  Extra copies:")
        for ep in extra_copied:
            print(f"    - {ep}")
    if gallery_live:
        print(f"  Phone Gallery LIVE: http://{lan_ip}:{GALLERY_PORT}/")
    else:
        print(f"  Phone Gallery NOT running — start it with: ./lan_gallery_v2.py")
    print("=" * 72)


def parse_args():
    p = argparse.ArgumentParser(
        description="Automated Prompt-to-Video Comic Application v5 (Bubble-Free Art + Multi-Page + story.json + record.js)"
    )

    p.add_argument("story_file", nargs="?", default=None, help="Optional positional path to story.json (same as --prompt-file)")
    p.add_argument("--prompt-file", type=str, default=None, help="Path to a story.json file (single story object or list of stories)")
    p.add_argument("--prompt", type=str, default=None, help="Story premise to turn into a comic book + narrated video")
    p.add_argument("--from-comic", type=str, default=None, help="Skip comic generation; render video + publish from an existing comic_script.json (or comic folder)")
    p.add_argument("--publish-only", type=str, default=None, help="Skip comic & video generation; publish existing MP4s from comic_script.json (or folder) to novel_images/ + record.js")
    p.add_argument("--from-json", type=str, default=None, help="Resume art + lettering via comic_book_v1.py --from-json, then make video + publish")
    p.add_argument("--reletter", type=str, default=None, help="Re-typeset pages via comic_book_v1.py --reletter, then make video + publish")

    p.add_argument("--pages", type=int, default=None, help="Number of 4-panel interior pages (default: 1, or value from story.json)")
    cover_grp = p.add_mutually_exclusive_group()
    cover_grp.add_argument("--cover", dest="cover", action="store_true", help="Include a vintage comic book cover (default: ON)")
    cover_grp.add_argument("--no-cover", dest="cover", action="store_false", help="Skip generating a comic book cover")
    p.set_defaults(cover=None)
    p.add_argument("--title", type=str, default=None, help="Optional custom comic title (auto-generated if omitted)")
    p.add_argument("--issue", type=int, default=None, help="Optional explicit issue number (default: auto-increment from record.js)")
    p.add_argument("--style", type=str, default=None, help="Art style preset (vintage60s, cartoon, noir, cinematic) or custom string")
    p.add_argument("--model", type=str, default=None, help="Ollama model for comic script (default: llama3.2:3b)")
    p.add_argument("--seed", type=int, default=None, help="Base seed (-1 = random)")
    p.add_argument("--steps", type=int, default=None, help="FLUX.2-klein steps (default: 4)")

    p.add_argument("--no-video", action="store_true", help="Stop after comic_book_v1.py (skip video creation)")
    p.add_argument("--narrator-voice", type=str, default=None, help="Kokoro voice for narrator (default: bm_george)")
    p.add_argument("--hero-voice", "--female-voice", dest="female_voice", type=str, default=None, help="Primary Kokoro female voice (default: af_bella)")
    p.add_argument("--male-voice", type=str, default=None, help="Primary Kokoro male voice (default: am_michael)")
    p.add_argument("--elder-voice", type=str, default=None, help="Kokoro voice for older/elder male characters (default: am_adam)")
    p.add_argument("--alien-voice", type=str, default=None, help="Kokoro voice for alien/creature (default: am_fenrir)")
    p.add_argument("--no-alien-fx", action="store_true", help="Disable sci-fi audio FX on alien lines")
    p.add_argument("--turn-sec", type=float, default=None, help="Page turn duration in seconds (default: 1.0)")
    p.add_argument("--no-fb", action="store_true", help="Skip creating the 512x768 Facebook MP4")

    pub_grp = p.add_mutually_exclusive_group()
    pub_grp.add_argument("--yt-only", action="store_true", help="Copy only the YouTube 720x1080 MP4 to novel_images/")
    pub_grp.add_argument("--fb-only", action="store_true", help="Copy only the Facebook 512x768 MP4 to novel_images/")
    p.add_argument("--no-publish", action="store_true", help="Do not copy MP4s into novel_images/")
    p.add_argument("--extra-dir", action="append", default=[], help="Optional extra folder(s) to also copy finished MP4s into")
    p.add_argument("--record-file", type=str, default=str(DEFAULT_RECORD_JS), help=f"Path to record.js (default: {DEFAULT_RECORD_JS})")

    return p.parse_args()


def main():
    args = parse_args()
    prompt_file = args.prompt_file or args.story_file

    if not any([prompt_file, args.prompt, args.from_comic, args.publish_only, args.from_json, args.reletter]):
        print(
            'Error: Provide story.json, --prompt-file story.json, --prompt "...", or --from-comic / --publish-only.',
            file=sys.stderr,
        )
        sys.exit(1)

    if not COMIC_SCRIPT.is_file():
        print(f"Error: Missing {COMIC_SCRIPT}", file=sys.stderr)
        sys.exit(1)
    if not args.no_video and not args.publish_only:
        if not VIDEO_SCRIPT.is_file():
            print(f"Error: Missing {VIDEO_SCRIPT}", file=sys.stderr)
            sys.exit(1)
        if not KOKORO_PYTHON.is_file():
            print(f"Error: Missing Kokoro venv python at {KOKORO_PYTHON}", file=sys.stderr)
            sys.exit(1)

    record_path = Path(args.record_file).expanduser().resolve()

    if prompt_file:
        pf = Path(prompt_file).expanduser().resolve()
        if not pf.is_file():
            print(f"Error: Story JSON file not found: {pf}", file=sys.stderr)
            sys.exit(1)
        jobs = load_story_jobs(pf)
        if not jobs:
            print(f"Error: No story entries found in {pf}", file=sys.stderr)
            sys.exit(1)
        log(f"Loaded {len(jobs)} story job(s) from {pf.name}")
        for idx, job in enumerate(jobs, start=1):
            if len(jobs) > 1:
                log(f"=== Running batch story {idx}/{len(jobs)} ===")
            run_single_job(job, args, record_path, source_json_file=pf)
    else:
        job = {"prompt": args.prompt or ""}
        run_single_job(job, args, record_path, source_json_file=None)


if __name__ == "__main__":
    main()
