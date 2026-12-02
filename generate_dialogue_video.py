#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
generate_dialogue_video.py - Master 512x768 dual-avatar dialogue video renderer.
Features:
  - True neural lip-sync (Wav2Lip ONNX) for Jack Northrup (jack.png) and Esperanza (esperanza_avatar.png).
  - Lip-only feathered compositing: 100% pin-sharp beard, mustache, and skin preservation.
  - Chunked streaming pipeline directly into FFmpeg (constant <200MB RAM footprint).
  - Real-time audio-reactive visualizer bars & dynamic vocal aura.
  - Synchronized live subtitles time-aligned to each spoken sentence.
"""

import os
import sys
import json
import math
import subprocess
import time
import cv2
import numpy as np
import librosa
import soundfile as sf
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/home/jack/Desktop/CPP"
JACK_IMG_PATH = os.path.join(BASE_DIR, "jack.png")
ESP_IMG_PATH = os.path.join(BASE_DIR, "esperanza_avatar.png")
AUDIO_PATH = os.path.join(BASE_DIR, "how_it_works.mp3")
SUBS_PATH = os.path.join(BASE_DIR, "how_it_works_subtitles.json")
MODEL_PATH = "/media/jack/9930-14E1/huggingface_cache/hub/models--bluefoxcreation--Wav2lip-Onnx/snapshots/921db35c2c6acdeb4c21c773e4342c00e8985bae/wav2lip.onnx"
OUT_MP4 = os.path.join(BASE_DIR, "how_it_works.mp4")

W, H = 512, 768
FPS = 25
AVATAR_SIZE = 250
RADIUS = 20
CHUNK_SIZE = 64  # Process in 64-frame batches for optimal ONNX throughput & minimal RAM

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def audio_to_mel(audio_path):
    wav, sr = librosa.load(audio_path, sr=16000)
    wav_pre = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
    D = librosa.stft(wav_pre, n_fft=800, hop_length=200, win_length=800, window="hann")
    mel_basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    mel = np.dot(mel_basis, np.abs(D))
    min_level = np.exp(-100 / 20 * np.log(10))
    mel_db = 20 * np.log10(np.maximum(min_level, mel)) - 20
    norm_mel = np.clip((2 * 4.0) * ((mel_db - (-100)) / 100.0) - 4.0, -4.0, 4.0)
    return norm_mel

def make_rounded_avatar(cv_img, size=250, radius=20):
    pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)).resize((size, size), Image.Resampling.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, size, size], radius=radius, fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(pil_img, (0, 0), mask)
    return out

def wrap_text(text, max_chars=54):
    words = text.split()
    lines = []
    cur = []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + 1 <= max_chars:
            cur.append(w)
            cur_len += len(w) + 1
        else:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
    if cur:
        lines.append(" ".join(cur))
    return lines

def get_speaker_for_time(t):
    # Precise turn timestamps
    if t < 24.48: return "Jack"
    elif t < 134.52: return "Esperanza"
    elif t < 150.64: return "Jack"
    elif t < 341.32: return "Esperanza"
    elif t < 362.40: return "Jack"
    elif t < 467.88: return "Esperanza"
    elif t < 478.20: return "Jack"
    elif t < 522.36: return "Esperanza"
    elif t < 534.40: return "Jack"
    else: return "Esperanza"

def main():
    total_start_time = time.time()
    print("=" * 70)
    print("   Master Dual-Avatar Neural Dialogue Video Renderer (512x768)")
    print("   Starring: Jack Northrup & Esperanza (Full 9-Minute Production)")
    print("=" * 70)

    if not os.path.exists(AUDIO_PATH):
        print(f"[!] Audio not found: {AUDIO_PATH}")
        sys.exit(1)

    # 1. Load Audio and Mel-Spectrogram
    print("[+] Loading master audio and computing normalized mel-spectrogram...")
    mel = audio_to_mel(AUDIO_PATH)
    audio_full, sr_full = sf.read(AUDIO_PATH)
    if len(audio_full.shape) > 1:
        audio_full = audio_full.mean(axis=1)

    total_duration = len(audio_full) / sr_full
    total_frames = int(total_duration * FPS)
    samples_per_frame = int(sr_full / FPS)
    print(f"[+] Total Duration: {total_duration:.2f}s ({total_frames} frames at {FPS} fps)")

    # 2. Setup ONNX Inference Session
    print(f"[+] Initializing Wav2Lip ONNX runtime engine...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])

    # 3. Prepare Jack Data
    print("[+] Preparing Jack avatar and lip synthesis pipeline...")
    jack_img = cv2.imread(JACK_IMG_PATH)
    jx1, jy1, jx2, jy2 = 113, 137, 328, 352
    jw, jh = jx2 - jx1, jy2 - jy1
    j_face_crop = jack_img[jy1:jy2, jx1:jx2]
    j_face_96 = cv2.resize(j_face_crop, (96, 96))
    j_face_rgb = cv2.cvtColor(j_face_96, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    j_masked = j_face_rgb.copy()
    j_masked[48:, :] = 0.0
    j_vid_single = np.concatenate([j_masked.transpose(2, 0, 1), j_face_rgb.transpose(2, 0, 1)], axis=0)

    j_lip_mask = np.zeros((jh, jw), dtype=np.float32)
    cv2.ellipse(j_lip_mask, (107, 151), (38, 15), 0, 0, 360, 1.0, -1)
    j_lip_mask = cv2.GaussianBlur(j_lip_mask, (9, 9), 0)
    jack_resting_avatar = make_rounded_avatar(jack_img, size=AVATAR_SIZE, radius=RADIUS)

    # 4. Prepare Esperanza Data
    print("[+] Preparing Esperanza avatar and lip synthesis pipeline...")
    esp_img = cv2.imread(ESP_IMG_PATH)
    ex1, ey1, ex2, ey2 = 332, 247, 718, 632
    ew, eh = ex2 - ex1, ey2 - ey1
    e_face_crop = esp_img[ey1:ey2, ex1:ex2]
    e_face_96 = cv2.resize(e_face_crop, (96, 96))
    e_face_rgb = cv2.cvtColor(e_face_96, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    e_masked = e_face_rgb.copy()
    e_masked[48:, :] = 0.0
    e_vid_single = np.concatenate([e_masked.transpose(2, 0, 1), e_face_rgb.transpose(2, 0, 1)], axis=0)

    e_lip_mask = np.zeros((eh, ew), dtype=np.float32)
    cv2.ellipse(e_lip_mask, (193, 295), (65, 30), 0, 0, 360, 1.0, -1)
    e_lip_mask = cv2.GaussianBlur(e_lip_mask, (15, 15), 0)
    esp_resting_avatar = make_rounded_avatar(esp_img, size=AVATAR_SIZE, radius=RADIUS)

    # 5. Load Subtitles
    print("[+] Loading time-aligned subtitles...")
    with open(SUBS_PATH, "r", encoding="utf-8") as f:
        subtitles = json.load(f)

    # 6. Launch FFmpeg Streaming Pipe
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-i", AUDIO_PATH,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "19",
        "-c:a", "aac",
        "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-shortest",
        OUT_MP4
    ]

    print(f"[🎬] Initializing streaming encoding pipeline to: {OUT_MP4}...")
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    font_title = ImageFont.truetype(FONT_BOLD, 15)
    font_badge = ImageFont.truetype(FONT_BOLD, 9)
    font_state = ImageFont.truetype(FONT_BOLD, 11)
    font_sub = ImageFont.truetype(FONT_PATH, 13)
    font_spk = ImageFont.truetype(FONT_BOLD, 12)

    bg_color = (14, 16, 22)
    card_bg = (20, 24, 34)
    card_border = (42, 50, 68)

    sub_idx = 0
    num_subs = len(subtitles)
    smoothed_rms = 0.0

    mel_step_size = 16
    mel_idx_multiplier = 80.0 / FPS

    print("[🚀] Starting master frame rendering loop...")

    # Process in chunks of CHUNK_SIZE frames
    for chunk_start in range(0, total_frames, CHUNK_SIZE):
        chunk_end = min(total_frames, chunk_start + CHUNK_SIZE)
        chunk_len = chunk_end - chunk_start

        # Pre-extract mel chunks for this block
        chunk_mels = []
        chunk_speakers = []
        for f in range(chunk_start, chunk_end):
            t = f / FPS
            spk = get_speaker_for_time(t)
            chunk_speakers.append(spk)

            s_idx = int(f * mel_idx_multiplier)
            if s_idx + mel_step_size > mel.shape[1]:
                m_chunk = mel[:, -mel_step_size:]
            else:
                m_chunk = mel[:, s_idx : s_idx + mel_step_size]
            chunk_mels.append(m_chunk)

        # Batch inference according to speaker
        # Group indices by speaker to batch ONNX calls
        jack_indices = [i for i, s in enumerate(chunk_speakers) if s == "Jack"]
        esp_indices = [i for i, s in enumerate(chunk_speakers) if s == "Esperanza"]

        jack_preds = {}
        if jack_indices:
            b_mels = np.stack([chunk_mels[i] for i in jack_indices], axis=0)[:, np.newaxis, :, :].astype(np.float32)
            b_vids = np.repeat(j_vid_single[np.newaxis, :, :, :], len(jack_indices), axis=0).astype(np.float32)
            res = session.run(["gen"], {"mel": b_mels, "vid": b_vids})[0]
            for local_idx, orig_sub_idx in enumerate(jack_indices):
                jack_preds[orig_sub_idx] = res[local_idx]

        esp_preds = {}
        if esp_indices:
            b_mels = np.stack([chunk_mels[i] for i in esp_indices], axis=0)[:, np.newaxis, :, :].astype(np.float32)
            b_vids = np.repeat(e_vid_single[np.newaxis, :, :, :], len(esp_indices), axis=0).astype(np.float32)
            res = session.run(["gen"], {"mel": b_mels, "vid": b_vids})[0]
            for local_idx, orig_sub_idx in enumerate(esp_indices):
                esp_preds[orig_sub_idx] = res[local_idx]

        # Composite and stream frames for this chunk
        for i, f in enumerate(range(chunk_start, chunk_end)):
            t = f / FPS
            cur_speaker = chunk_speakers[i]

            # Subtitle tracking
            while sub_idx < num_subs - 1 and subtitles[sub_idx]["end"] < t:
                sub_idx += 1
            active_sub = subtitles[sub_idx]
            is_sub_active = active_sub["start"] <= t <= active_sub["end"] + 0.35

            # RMS tracking
            s_start = f * samples_per_frame
            s_end = min(len(audio_full), s_start + samples_per_frame)
            if s_end > s_start:
                frame_rms = float(np.sqrt(np.mean(audio_full[s_start:s_end]**2)))
            else:
                frame_rms = 0.0

            smoothed_rms = 0.60 * smoothed_rms + 0.40 * frame_rms
            rms_norm = min(1.0, smoothed_rms * 8.0)
            is_speaking = rms_norm > 0.04

            jack_speaking = (cur_speaker == "Jack") and is_speaking
            esp_speaking = (cur_speaker == "Esperanza") and is_speaking

            # Jack Avatar
            if cur_speaker == "Jack" and i in jack_preds and is_speaking:
                pred_rgb = jack_preds[i].transpose(1, 2, 0)
                pred_bgr = cv2.cvtColor((pred_rgb * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                gen_face = cv2.resize(pred_bgr, (jw, jh), interpolation=cv2.INTER_LANCZOS4)
                res_face = j_face_crop.copy()
                for c in range(3):
                    res_face[:, :, c] = np.uint8(j_face_crop[:, :, c] * (1.0 - j_lip_mask) + gen_face[:, :, c] * j_lip_mask)
                f_jack = jack_img.copy()
                f_jack[jy1:jy2, jx1:jx2] = res_face
                jack_av = make_rounded_avatar(f_jack, size=AVATAR_SIZE, radius=RADIUS)
            else:
                jack_av = jack_resting_avatar

            # Esperanza Avatar
            if cur_speaker == "Esperanza" and i in esp_preds and is_speaking:
                pred_rgb = esp_preds[i].transpose(1, 2, 0)
                pred_bgr = cv2.cvtColor((pred_rgb * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                gen_face = cv2.resize(pred_bgr, (ew, eh), interpolation=cv2.INTER_LANCZOS4)
                res_face = e_face_crop.copy()
                for c in range(3):
                    res_face[:, :, c] = np.uint8(e_face_crop[:, :, c] * (1.0 - e_lip_mask) + gen_face[:, :, c] * e_lip_mask)
                f_esp = esp_img.copy()
                f_esp[ey1:ey2, ex1:ex2] = res_face
                esp_av = make_rounded_avatar(f_esp, size=AVATAR_SIZE, radius=RADIUS)
            else:
                esp_av = esp_resting_avatar

            # Frame Assembly
            canvas = Image.new("RGB", (W, H), bg_color)
            draw = ImageDraw.Draw(canvas)

            # --- TOP SECTION: JACK ---
            canvas.paste(jack_av, (131, 44), jack_av)
            draw.text((30, 16), "JACK", font=font_title, fill=(255, 255, 255))
            draw.rounded_rectangle([85, 16, 245, 32], radius=4, fill=(24, 40, 56), outline=(0, 150, 200))
            draw.text((92, 19), "NEURAL CLONE | F5-TTS", font=font_badge, fill=(0, 210, 255))

            if jack_speaking:
                glow_val = int(180 + 75 * math.sin(f * 0.4))
                draw.rounded_rectangle([129, 42, 383, 296], radius=22, outline=(0, glow_val, 255), width=3)
                draw.text((355, 18), "● SPEAKING", font=font_state, fill=(0, 255, 160))
                for b in range(5):
                    h_bar = max(3, int((10 + 10 * math.sin(f * 0.6 + b * 1.2)) * rms_norm))
                    draw.rectangle([450 + b*8, 30 - h_bar, 454 + b*8, 30], fill=(0, 210, 255))
            else:
                draw.rounded_rectangle([129, 42, 383, 296], radius=22, outline=(48, 56, 74), width=2)
                draw.text((355, 18), "○ LISTENING" if cur_speaker == "Esperanza" else "○ READY", font=font_state, fill=(110, 125, 145))

            # --- CENTER DIVIDER ---
            draw.line([(30, 348), (482, 348)], fill=(32, 38, 52), width=1)

            # --- BOTTOM SECTION: ESPERANZA ---
            canvas.paste(esp_av, (131, 390), esp_av)
            draw.text((30, 362), "ESPERANZA", font=font_title, fill=(255, 255, 255))
            draw.rounded_rectangle([140, 362, 280, 378], radius=4, fill=(22, 44, 40), outline=(0, 160, 120))
            draw.text((147, 365), "AI ASSISTANT | KOKORO", font=font_badge, fill=(0, 220, 160))

            if esp_speaking:
                glow_val = int(180 + 75 * math.sin(f * 0.4))
                draw.rounded_rectangle([129, 388, 383, 642], radius=22, outline=(0, 240, glow_val), width=3)
                draw.text((355, 364), "● SPEAKING", font=font_state, fill=(0, 255, 160))
                for b in range(5):
                    h_bar = max(3, int((10 + 10 * math.sin(f * 0.6 + b * 1.2)) * rms_norm))
                    draw.rectangle([450 + b*8, 376 - h_bar, 454 + b*8, 376], fill=(0, 240, 170))
            else:
                draw.rounded_rectangle([129, 388, 383, 642], radius=22, outline=(48, 56, 74), width=2)
                draw.text((355, 364), "○ LISTENING" if cur_speaker == "Jack" else "○ READY", font=font_state, fill=(110, 125, 145))

            # --- SUBTITLE CARD ---
            draw.rounded_rectangle([24, 660, 488, 750], radius=12, fill=card_bg, outline=card_border, width=1)
            if is_sub_active:
                spk_name = active_sub["speaker"]
                spk_color = (0, 210, 255) if spk_name == "Jack" else (0, 230, 160)
                draw.text((38, 668), f"{spk_name}:", font=font_spk, fill=spk_color)
                sub_lines = wrap_text(active_sub["text"], max_chars=54)
                for l_idx, line in enumerate(sub_lines[:3]):
                    draw.text((38, 688 + l_idx * 17), line, font=font_sub, fill=(235, 240, 250))

            pipe.stdin.write(canvas.tobytes())

        if chunk_end % 256 == 0 or chunk_end == total_frames:
            elapsed = time.time() - total_start_time
            fps_speed = chunk_end / elapsed if elapsed > 0 else 0
            eta_sec = (total_frames - chunk_end) / fps_speed if fps_speed > 0 else 0
            print(f"  [>] Rendered {chunk_end}/{total_frames} frames ({chunk_end/total_frames*100:.1f}%) | Speed: {fps_speed:.1f} fps | ETA: {eta_sec/60:.1f} min")

    pipe.stdin.close()
    pipe.wait()

    total_time = time.time() - total_start_time
    print("=" * 70)
    print(f"[🎉] Full Master Dialogue Video Successfully Rendered in {total_time/60:.2f} minutes!")
    print(f"[🎬] Saved directly to: {OUT_MP4}")
    print("=" * 70)

if __name__ == "__main__":
    main()
