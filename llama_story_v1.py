#!/usr/bin/env python3
"""
llama_story_v1.py — Automated End-to-End Local AI Story Video Generator
=======================================================================
One CLI command turns a prompt into a narrated Ken Burns HD MP4:
  1. Story & Scene Script   -> Ollama (default: qwen3:4b)
  2. Consistent Scene Art   -> Vulkan FLUX.2-klein-4B (Radeon Vega 11)
  3. Cloned Voice Narration -> F5-TTS (Jack's voice blueprint) -> scene MP3s + story_full.mp3
  4. Ken Burns HD Video     -> ffmpeg (smooth zoom/pan, crossfades, story.srt, optional --burnsub)

Usage:
  ./llama_story_v1.py --prompt "a captain is on an old wooden schooner..." --images 4
  ./llama_story_v1.py --prompt "..." --images 4 --style cartoon --size 512x512 --burnsub
"""

import argparse
import base64
import datetime
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path("/home/jack/Desktop/CPP")
SD_SERVER_BIN = BASE_DIR / "sd-vulkan" / "bin" / "sd-server"
MODEL_DIR = Path("/media/jack/OLD_HDD/home/jack/models/flux2-klein")
STORIES_ROOT = BASE_DIR / "stories"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
F5_CLI = Path("/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/f5-tts_infer-cli")
REF_AUDIO = Path("/home/jack/Desktop/CPP/jack_voice_reference.wav")
REF_TEXT = (
    "Hello, this is my voice reference recording. The quick brown fox jumps over "
    "the lazy dog. I am creating a clean audio sample to capture my natural tone, "
    "pitch and cadence of voice"
)

STYLE_PRESETS = {
    "cinematic": (
        "cinematic 35mm movie still, dramatic natural lighting, rich atmospheric depth, "
        "photorealistic textures, shallow depth of field, film grain, masterful composition"
    ),
    "photo": (
        "candid natural-light photograph, 35mm lens, sharp authentic textures, realistic lighting, "
        "subtle film grain"
    ),
    "cartoon": (
        "vibrant 2D Saturday-morning cartoon illustration, clean bold ink outlines, expressive "
        "characters, bright cel shading, painterly background"
    ),
    "comic": (
        "classic graphic novel comic book illustration, dynamic ink linework, dramatic shadows, "
        "rich retro color palette"
    ),
    "3d": (
        "3D animated feature film still, expressive stylized characters, cinematic studio "
        "volumetric lighting, lush detail"
    ),
}

CAMERAS = ["zoom_in", "pan_right", "zoom_out", "pan_left"]


def log(msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return (s[:max_len].strip("_") or "story")


def http_json(url: str, payload: dict | None = None, timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3600000
    m = (ms_total % 3600000) // 60000
    s = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


# ---------------------------------------------------------------------------
# Stage 1: Story & Scene Breakdown via Ollama
# ---------------------------------------------------------------------------
def generate_story_script(prompt: str, num_images: int, style_desc: str, ollama_model: str) -> dict:
    log(f"Stage 1/4: Writing {num_images}-scene story with Ollama ({ollama_model})...")

    sys_prompt = (
        "You are a cinematic storyboard director and narrator. "
        "Given a story premise and scene count N, break the story into EXACTLY N sequential scenes "
        "that flow smoothly from beginning to climax/ending.\n"
        "Rules:\n"
        "1. Return ONLY valid JSON matching the exact schema below.\n"
        "2. Each scene's 'narration' must be 1 to 2 natural spoken sentences (~14-26 words) "
        "with plain punctuation only (NO stage directions, NO asterisks, NO brackets, NO markdown) "
        "so a text-to-speech narrator reads it cleanly.\n"
        "3. Create a consistent 'visual_bible' (main characters' clothing/appearance, setting, lighting) "
        "and include those consistent visual details inside EVERY scene's 'image_prompt' so all images "
        "look like shots from the exact same film.\n"
        "4. Each 'image_prompt' should be a rich, clear visual description (35-70 words) with camera "
        "framing (wide shot, medium shot, close-up, etc.) and zero text/watermarks.\n"
        "5. Choose 'camera' from: zoom_in, zoom_out, pan_right, pan_left.\n"
        "Schema:\n"
        "{\n"
        '  "title": "Short Story Title",\n'
        '  "visual_bible": "Consistent character, setting, and lighting notes",\n'
        '  "scenes": [\n'
        "    {\n"
        '      "scene_number": 1,\n'
        '      "narration": "Spoken narration for scene 1.",\n'
        '      "image_prompt": "Detailed visual description for scene 1...",\n'
        '      "camera": "zoom_in"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    user_msg = (
        f"Story premise: {prompt}\n"
        f"Number of scenes: {num_images}\n"
        f"Visual style to blend into every image_prompt: {style_desc}\n"
        f"Return JSON with EXACTLY {num_images} scenes."
    )

    body = {
        "model": ollama_model,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0.7, "num_predict": 2048},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
    }

    try:
        resp = http_json(f"{OLLAMA_URL}/api/chat", body, timeout=180)
    except Exception as e:
        raise RuntimeError(f"Ollama request failed ({OLLAMA_URL}): {e}") from e
    finally:
        # Unload Ollama model immediately so Radeon Vega 11 VRAM is 100% free for Stage 2
        try:
            http_json(f"{OLLAMA_URL}/api/generate", {"model": ollama_model, "keep_alive": 0}, timeout=15)
            log(f"Unloaded Ollama ({ollama_model}) to free RAM/VRAM for image generation.")
        except Exception:
            pass

    content = (resp.get("message") or {}).get("content", "").strip()
    # Strip markdown fences if present
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
    story = json.loads(content)

    scenes = story.get("scenes") or []
    if len(scenes) < num_images:
        raise RuntimeError(f"Ollama returned {len(scenes)} scenes instead of {num_images}")
    scenes = scenes[:num_images]

    for idx, sc in enumerate(scenes, start=1):
        sc["scene_number"] = idx
        narr = str(sc.get("narration", "")).strip()
        # Clean stray formatting characters that trip TTS
        narr = re.sub(r"[*_`#\[\]]+", "", narr)
        narr = re.sub(r"\s+", " ", narr).strip()
        sc["narration"] = narr
        ip = str(sc.get("image_prompt", "")).strip()
        if style_desc.lower()[:18] not in ip.lower():
            ip = f"{ip}, {style_desc}"
        sc["image_prompt"] = ip
        cam = str(sc.get("camera", "")).strip().lower()
        if cam not in CAMERAS:
            cam = CAMERAS[(idx - 1) % len(CAMERAS)]
        sc["camera"] = cam

    story["scenes"] = scenes
    story["original_prompt"] = prompt
    story["style"] = style_desc
    story["ollama_model"] = ollama_model
    return story


# ---------------------------------------------------------------------------
# Stage 2: Vulkan FLUX.2-klein-4B Image Generation (Warm Internal sd-server)
# ---------------------------------------------------------------------------
def generate_scene_images(
    story: dict,
    out_dir: Path,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    base_seed: int,
    port: int,
    overwrite: bool,
):
    scenes = story["scenes"]
    pending = []
    for sc in scenes:
        img_path = out_dir / f"scene_{sc['scene_number']:02d}.png"
        sc["image_file"] = img_path.name
        if overwrite or not img_path.is_file():
            pending.append((sc, img_path))

    if not pending:
        log("Stage 2/4: All scene images already exist; skipping image generation.")
        return

    for f in (
        SD_SERVER_BIN,
        MODEL_DIR / "flux-2-klein-4b-Q4_0.gguf",
        MODEL_DIR / "Qwen3-4B-Q4_K_M.gguf",
        MODEL_DIR / "full_encoder_small_decoder.safetensors",
    ):
        if not f.is_file():
            raise FileNotFoundError(f"Missing required FLUX.2 file: {f}")

    log(f"Stage 2/4: Starting temporary Vulkan sd-server on 127.0.0.1:{port} for {len(pending)} image(s) ({width}x{height})...")
    sd_log_path = out_dir / "sd_server.log"
    sd_log = sd_log_path.open("wb")
    sd_cmd = [
        str(SD_SERVER_BIN),
        "--listen-ip", "127.0.0.1",
        "--listen-port", str(port),
        "--diffusion-model", str(MODEL_DIR / "flux-2-klein-4b-Q4_0.gguf"),
        "--llm", str(MODEL_DIR / "Qwen3-4B-Q4_K_M.gguf"),
        "--vae", str(MODEL_DIR / "full_encoder_small_decoder.safetensors"),
        "--cfg-scale", str(cfg),
        "--steps", str(steps),
        "-W", str(width),
        "-H", str(height),
        "-t", "4",
        "--params-backend", "cpu",
        "--offload-to-cpu",
    ]
    if width * height > 512 * 512:
        sd_cmd.append("--vae-tiling")
    proc = subprocess.Popen(
        sd_cmd,
        stdout=sd_log,
        stderr=subprocess.STDOUT,
    )

    base_url = f"http://127.0.0.1:{port}"
    try:
        # Wait for sd-server readiness
        ready = False
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError(f"sd-server exited prematurely (see {sd_log_path})")
            try:
                http_json(f"{base_url}/sdcpp/v1/capabilities", timeout=5)
                ready = True
                break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Timed out waiting for sd-server to listen")

        for idx, (sc, img_path) in enumerate(pending, start=1):
            seed = base_seed + sc["scene_number"]
            sc["seed"] = seed
            sc["width"] = width
            sc["height"] = height
            log(f"  [Image {idx}/{len(pending)}] Scene {sc['scene_number']} (seed {seed})...")

            payload = {
                "prompt": sc["image_prompt"],
                "width": width,
                "height": height,
                "seed": seed,
                "batch_count": 1,
                "preview": "none",
                "output_format": "png",
                "sample_params": {
                    "sample_steps": steps,
                    "guidance": {"txt_cfg": cfg},
                },
            }
            sub = http_json(f"{base_url}/sdcpp/v1/img_gen", payload, timeout=30)
            poll_url = f"{base_url}{sub['poll_url']}"
            t0 = time.time()
            last_note = ""

            while True:
                time.sleep(2.5)
                job = http_json(poll_url, timeout=30)
                st = job.get("status")
                p = job.get("progress") or {}
                note = f"{p.get('stage')} {p.get('completed')}/{p.get('total')}"
                if note != last_note:
                    log(f"    [{time.time() - t0:5.1f}s] {st}: {note}")
                    last_note = note
                if st == "completed":
                    b64 = job["result"]["images"][0]["b64_json"]
                    img_bytes = base64.b64decode(b64)
                    img_path.write_bytes(img_bytes)
                    elapsed = round(
                        (job["completed"] - job["started"]) / 1000.0
                        if job.get("started") and job.get("completed")
                        else (time.time() - t0),
                        2,
                    )
                    sc["image_elapsed_s"] = elapsed
                    meta_path = out_dir / f"metadata-scene_{sc['scene_number']:02d}.json"
                    meta = {
                        "image_file": img_path.name,
                        "metadata_file": meta_path.name,
                        "scene_number": sc["scene_number"],
                        "narration": sc["narration"],
                        "prompt": sc["image_prompt"],
                        "width": width,
                        "height": height,
                        "steps": steps,
                        "cfg_scale": cfg,
                        "seed": seed,
                        "elapsed_seconds": elapsed,
                        "model": "FLUX.2-klein-4B (Q4_0) + Qwen3-4B (Q4_K_M) + FLUX.2-small-decoder",
                        "backend": "Vulkan0 (AMD Radeon Vega 11)",
                    }
                    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    log(f"    ✓ Saved {img_path.name} ({len(img_bytes)//1024} KB) in {elapsed}s")
                    break
                if st in ("failed", "cancelled"):
                    raise RuntimeError(f"Scene {sc['scene_number']} failed: {job.get('error')}")
    finally:
        log("Stopping temporary Vulkan sd-server to free RAM/VRAM...")
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        sd_log.close()


# ---------------------------------------------------------------------------
# Stage 3: Cloned Voice Narration via F5-TTS
# ---------------------------------------------------------------------------
def generate_scene_audio(story: dict, out_dir: Path, pad_sec: float, overwrite: bool):
    if not F5_CLI.is_file():
        raise FileNotFoundError(f"F5-TTS CLI not found at {F5_CLI}")
    if not REF_AUDIO.is_file():
        raise FileNotFoundError(f"Reference voice WAV not found at {REF_AUDIO}")

    log(f"Stage 3/4: Generating cloned voice narration for {len(story['scenes'])} scenes via F5-TTS...")
    env = os.environ.copy()
    env["HF_HOME"] = "/home/jack/.cache/huggingface"

    for sc in story["scenes"]:
        n = sc["scene_number"]
        mp3_path = out_dir / f"scene_{n:02d}.mp3"
        raw_wav = out_dir / f"_raw_scene_{n:02d}.wav"
        sc["audio_file"] = mp3_path.name

        if overwrite or not mp3_path.is_file():
            log(f"  [Voice {n}/{len(story['scenes'])}] \"{sc['narration']}\"")
            t0 = time.time()
            subprocess.run(
                [
                    str(F5_CLI),
                    "-r", str(REF_AUDIO),
                    "-s", REF_TEXT,
                    "-t", sc["narration"],
                    "-w", raw_wav.name,
                    "-o", str(out_dir),
                    "--remove_silence",
                ],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if not raw_wav.is_file():
                raise RuntimeError(f"F5-TTS did not produce {raw_wav}")

            # Normalize to clean 44.1kHz stereo MP3 with brief start/end breathing room
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(raw_wav),
                    "-af", f"adelay=200|200,apad=pad_dur={pad_sec:.2f}",
                    "-ar", "44100", "-ac", "2", "-b:a", "192k",
                    str(mp3_path),
                ],
                check=True,
            )
            raw_wav.unlink(missing_ok=True)
            dur = ffprobe_duration(mp3_path)
            sc["audio_duration_s"] = round(dur, 3)
            log(f"    ✓ Saved {mp3_path.name} ({dur:.2f}s audio, synthesized in {time.time() - t0:.1f}s)")
        else:
            dur = ffprobe_duration(mp3_path)
            sc["audio_duration_s"] = round(dur, 3)
            log(f"  [Voice {n}] Reusing existing {mp3_path.name} ({dur:.2f}s)")

    # Concatenate combined full story MP3
    concat_list = out_dir / "_audio_concat.txt"
    concat_list.write_text(
        "".join(f"file '{(out_dir / sc['audio_file']).resolve()}'\n" for sc in story["scenes"]),
        encoding="utf-8",
    )
    full_mp3 = out_dir / "story_full.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(full_mp3),
        ],
        check=True,
    )
    concat_list.unlink(missing_ok=True)
    story["full_audio_file"] = full_mp3.name
    log(f"  ✓ Combined full narration: {full_mp3.name} ({ffprobe_duration(full_mp3):.2f}s)")


# ---------------------------------------------------------------------------
# Stage 4: Ken Burns Video + Crossfades + Subtitles via ffmpeg
# ---------------------------------------------------------------------------
def build_ken_burns_video(
    story: dict,
    out_dir: Path,
    img_w: int,
    img_h: int,
    fps: int,
    crossfade: float,
    write_subtitles: bool,
    burn_subtitles: bool,
):
    scenes = story["scenes"]
    num = len(scenes)
    # Output clean HD resolution matching image aspect ratio (1.5x upscale for crisp Ken Burns)
    out_w = int(round((img_w * 1.5) / 2) * 2)
    out_h = int(round((img_h * 1.5) / 2) * 2)
    # 2x supersample input before zoompan so subpixel pans stay silky smooth
    work_w = out_w * 2
    work_h = out_h * 2

    log(f"Stage 4/4: Rendering Ken Burns video ({out_w}x{out_h} @ {fps}fps, crossfade={crossfade}s)...")

    clip_paths: list[Path] = []
    clip_durations: list[float] = []
    srt_entries: list[str] = []
    timeline_cursor = 0.0

    for idx, sc in enumerate(scenes):
        n = sc["scene_number"]
        audio_dur = max(2.5, float(sc["audio_duration_s"]))
        # Give each scene except the last an extra crossfade tail so narration finishes cleanly before transition
        extra_tail = crossfade if idx < num - 1 else 0.4
        clip_dur = audio_dur + extra_tail
        total_frames = max(1, int(round(clip_dur * fps)))

        # Record SRT cue aligned to this scene's spoken audio window
        start_t = timeline_cursor + 0.15
        end_t = timeline_cursor + max(0.8, audio_dur - 0.15)
        srt_entries.append(
            f"{n}\n{format_srt_time(start_t)} --> {format_srt_time(end_t)}\n{sc['narration']}\n"
        )
        # Next scene starts at clip_dur - crossfade (which equals audio_dur!)
        timeline_cursor += (clip_dur - crossfade) if idx < num - 1 else clip_dur

        cam = sc.get("camera", "zoom_in")
        z_max = 1.16
        # Smooth linear progress p in [0, 1] using on/(N-1)
        denom = max(1, total_frames - 1)
        if cam == "zoom_in":
            z_expr = f"1+{(z_max - 1):.4f}*on/{denom}"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif cam == "zoom_out":
            z_expr = f"{z_max:.4f}-{(z_max - 1):.4f}*on/{denom}"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif cam == "pan_right":
            z_expr = f"{z_max:.4f}"
            x_expr = f"(iw-iw/zoom)*on/{denom}"
            y_expr = "ih/2-(ih/zoom/2)"
        else:  # pan_left
            z_expr = f"{z_max:.4f}"
            x_expr = f"(iw-iw/zoom)*(1-on/{denom})"
            y_expr = "ih/2-(ih/zoom/2)"

        vf = (
            f"scale={work_w}:{work_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={work_w}:{work_h},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={out_w}x{out_h}:fps={fps},"
            f"format=yuv420p"
        )

        img_path = out_dir / sc["image_file"]
        clip_path = out_dir / f"_clip_{n:02d}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-i", str(img_path),
                "-vf", vf,
                "-t", f"{clip_dur:.3f}",
                "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                str(clip_path),
            ],
            check=True,
        )
        clip_paths.append(clip_path)
        clip_durations.append(clip_dur)
        log(f"  ✓ Rendered Ken Burns clip {n}/{num} ({cam}, {clip_dur:.2f}s)")

    # Write story.srt
    srt_path = out_dir / "story.srt"
    if write_subtitles or burn_subtitles:
        srt_path.write_text("\n".join(srt_entries) + "\n", encoding="utf-8")
        story["subtitles_file"] = srt_path.name
        log(f"  ✓ Wrote subtitles: {srt_path.name}")

    # Stitch video clips with xfade + mix per-scene audio aligned with exact offsets
    final_mp4 = out_dir / "story_final.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for cp in clip_paths:
        cmd += ["-i", str(cp)]
    for sc in scenes:
        cmd += ["-i", str(out_dir / sc["audio_file"])]

    filter_parts = []
    if num == 1:
        v_out = "[0:v]fade=t=in:st=0:d=0.4,fade=t=out:st={:.3f}:d=0.5[vpre]".format(
            max(0.5, clip_durations[0] - 0.5)
        )
        filter_parts.append(v_out)
        filter_parts.append(f"[{num}:a]anull[aout]")
    else:
        # Video xfade chain
        prev_v = "0:v"
        offset = 0.0
        for i in range(1, num):
            offset += clip_durations[i - 1] - crossfade
            next_label = f"vx{i}" if i < num - 1 else "vmerged"
            filter_parts.append(
                f"[{prev_v}][{i}:v]xfade=transition=fade:duration={crossfade:.3f}:offset={offset:.3f}[{next_label}]"
            )
            prev_v = next_label
        total_video_dur = offset + clip_durations[-1]
        filter_parts.append(
            f"[vmerged]fade=t=in:st=0:d=0.4,fade=t=out:st={max(0.5, total_video_dur - 0.5):.3f}:d=0.5[vpre]"
        )

        # Audio exact-offset delay + amix (zero audio clipping, 100% synced to scene visual starts)
        a_labels = []
        a_offset_ms = 0
        for i in range(num):
            in_idx = num + i
            lbl = f"a{i}"
            if a_offset_ms == 0:
                filter_parts.append(f"[{in_idx}:a]anull[{lbl}]")
            else:
                filter_parts.append(f"[{in_idx}:a]adelay={a_offset_ms}|{a_offset_ms}[{lbl}]")
            a_labels.append(f"[{lbl}]")
            a_offset_ms += int(round((clip_durations[i] - crossfade) * 1000))
        filter_parts.append(
            f"{''.join(a_labels)}amix=inputs={num}:duration=longest:dropout_transition=0:normalize=0[aout]"
        )

    if burn_subtitles:
        # Escape path characters for ffmpeg subtitles filter
        esc_srt = str(srt_path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        style_str = (
            "FontName=DejaVu Sans,FontSize=14,PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=1,Outline=2,Shadow=1,"
            "Alignment=2,MarginV=26"
        )
        filter_parts.append(f"[vpre]subtitles='{esc_srt}':force_style='{style_str}'[vfinal]")
        v_map = "[vfinal]"
    else:
        v_map = "[vpre]"

    filter_complex = ";".join(filter_parts)
    cmd += [
        "-filter_complex", filter_complex,
        "-map", v_map,
        "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(final_mp4),
    ]
    subprocess.run(cmd, check=True)

    # Clean up temporary per-scene video clips
    for cp in clip_paths:
        cp.unlink(missing_ok=True)

    story["video_file"] = final_mp4.name
    story["video_resolution"] = f"{out_w}x{out_h}"
    story["burned_subtitles"] = burn_subtitles
    story["total_video_duration_s"] = round(ffprobe_duration(final_mp4), 2)
    log(f"  ✓ Final HD video saved: {final_mp4} ({story['total_video_duration_s']}s, {final_mp4.stat().st_size // 1024} KB)")


def parse_args():
    p = argparse.ArgumentParser(
        description="Automated CLI Story-to-Video Generator (Ollama + FLUX.2-klein Vulkan + F5-TTS + ffmpeg Ken Burns)"
    )
    p.add_argument("--prompt", type=str, help="Story premise / idea")
    p.add_argument("--images", type=int, default=4, help="Number of scenes/images to generate (default: 4)")
    p.add_argument(
        "--style",
        type=str,
        default="cinematic",
        help="Visual style preset (cinematic, photo, cartoon, comic, 3d) or custom style string (default: cinematic)",
    )
    p.add_argument("--size", type=str, default=None, help="Optional WxH shorthand (e.g. 512x768, 512x512, 768x512)")
    p.add_argument("--width", type=int, default=512, help="Image width (default: 512)")
    p.add_argument("--height", type=int, default=768, help="Image height (default: 768)")
    p.add_argument("--steps", type=int, default=4, help="FLUX.2-klein steps (default: 4)")
    p.add_argument("--cfg", type=float, default=1.0, help="FLUX.2-klein CFG scale (default: 1.0)")
    p.add_argument("--seed", type=int, default=-1, help="Base RNG seed (-1 = random)")
    p.add_argument("--model", type=str, default="qwen3:4b", help="Ollama model for story writing (default: qwen3:4b)")
    p.add_argument("--fps", type=int, default=30, help="Output video FPS (default: 30)")
    p.add_argument("--crossfade", type=float, default=0.6, help="Crossfade seconds between scenes (default: 0.6)")
    p.add_argument("--pad", type=float, default=0.45, help="Breathing silence after each scene's narration (default: 0.45)")
    p.add_argument("--subtitles", dest="subtitles", action="store_true", default=True, help="Write story.srt subtitle file (default: ON)")
    p.add_argument("--no-subtitles", dest="subtitles", action="store_false", help="Skip writing story.srt")
    p.add_argument("--burnsub", action="store_true", default=False, help="Burn subtitles directly into story_final.mp4")
    p.add_argument("--out-dir", type=str, default=None, help="Output project folder (default: stories/<timestamp>_<slug>/)")
    p.add_argument("--from-json", type=str, default=None, help="Resume or re-render from an existing story.json")
    p.add_argument("--script-only", action="store_true", help="Only generate story.json and exit")
    p.add_argument("--overwrite", action="store_true", help="Re-generate existing images/audio when using --from-json")
    p.add_argument("--sd-port", type=int, default=1239, help="Internal temporary sd-server port (default: 1239)")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.from_json and not args.prompt:
        print("Error: Provide --prompt \"...\" or --from-json path/to/story.json", file=sys.stderr)
        sys.exit(1)

    if args.size:
        m = re.match(r"^(\d+)x(\d+)$", args.size.lower().strip())
        if not m:
            print(f"Error: Invalid --size '{args.size}'. Use format WxH like 512x768.", file=sys.stderr)
            sys.exit(1)
        width, height = int(m.group(1)), int(m.group(2))
    else:
        width, height = args.width, args.height

    style_desc = STYLE_PRESETS.get(args.style.lower().strip(), args.style)
    base_seed = random.randint(1000, 2000000000) if args.seed < 0 else args.seed

    total_t0 = time.time()

    if args.from_json:
        story_json_path = Path(args.from_json).resolve()
        out_dir = Path(args.out_dir).resolve() if args.out_dir else story_json_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        story = json.loads(story_json_path.read_text(encoding="utf-8"))
        log(f"Loaded existing storyboard: {story_json_path} ({len(story['scenes'])} scenes)")
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(args.out_dir).resolve() if args.out_dir else (STORIES_ROOT / f"{ts}_{slugify(args.prompt)}")
        out_dir.mkdir(parents=True, exist_ok=True)
        story = generate_story_script(args.prompt, args.images, style_desc, args.model)
        story["created_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        story["base_seed"] = base_seed
        (out_dir / "story.json").write_text(json.dumps(story, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"  ✓ Story title: {story.get('title')}")
        for sc in story["scenes"]:
            log(f"    Scene {sc['scene_number']} [{sc['camera']}]: {sc['narration']}")

    if args.script_only:
        log(f"Script-only mode complete. Edit {out_dir / 'story.json'} and re-run with --from-json.")
        return

    generate_scene_images(
        story=story,
        out_dir=out_dir,
        width=width,
        height=height,
        steps=args.steps,
        cfg=args.cfg,
        base_seed=story.get("base_seed", base_seed),
        port=args.sd_port,
        overwrite=args.overwrite,
    )
    (out_dir / "story.json").write_text(json.dumps(story, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    generate_scene_audio(story=story, out_dir=out_dir, pad_sec=args.pad, overwrite=args.overwrite)
    (out_dir / "story.json").write_text(json.dumps(story, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    build_ken_burns_video(
        story=story,
        out_dir=out_dir,
        img_w=width,
        img_h=height,
        fps=args.fps,
        crossfade=args.crossfade,
        write_subtitles=args.subtitles,
        burn_subtitles=args.burnsub,
    )
    story["total_pipeline_seconds"] = round(time.time() - total_t0, 1)
    (out_dir / "story.json").write_text(json.dumps(story, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 64)
    print(f"  STORY COMPLETE in {story['total_pipeline_seconds']}s!")
    print(f"  Title:     {story.get('title')}")
    print(f"  Folder:    {out_dir}")
    print(f"  Video MP4: {out_dir / story['video_file']}")
    print(f"  Full MP3:  {out_dir / story['full_audio_file']}")
    if story.get("subtitles_file"):
        print(f"  Subtitles: {out_dir / story['subtitles_file']} (burned={args.burnsub})")
    print("=" * 64)


if __name__ == "__main__":
    main()
