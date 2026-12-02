#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
render_lip_sync_turn1_test.py - Renders a 24.5s test video (Turn 1) using neural Wav2Lip ONNX
with lip-only feathered compositing to verify lip synchronization and visual quality.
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
OUT_TEST_MP4 = os.path.join(BASE_DIR, "test_lip_sync_turn1.mp4")

W, H = 512, 768
FPS = 25
AVATAR_SIZE = 250
RADIUS = 20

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

def main():
    start_time = time.time()
    print("=" * 65)
    print("   Rendering Neural Lip-Sync Test (Turn 1: Jack Northrup)")
    print("   Model: Wav2Lip ONNX with Lip-Only Feathered Compositing")
    print("=" * 65)

    turn1_end = 24.50
    total_frames = int(turn1_end * FPS)
    print(f"[+] Turn 1 duration: {turn1_end:.2f}s ({total_frames} frames at {FPS} fps)")

    # 1. Load Audio
    print("[+] Loading master audio and generating mel spectrogram...")
    mel = audio_to_mel(AUDIO_PATH)
    audio_full, sr_full = sf.read(AUDIO_PATH)
    if len(audio_full.shape) > 1:
        audio_full = audio_full.mean(axis=1)
    samples_per_frame = int(sr_full / FPS)

    # 2. Extract Turn 1 Audio slice for test video
    turn1_samples = int(turn1_end * sr_full)
    turn1_audio = audio_full[:turn1_samples]
    turn1_audio_path = "/tmp/turn1_audio_test.wav"
    sf.write(turn1_audio_path, turn1_audio, sr_full)
    print(f"[+] Saved temporary audio snippet to {turn1_audio_path}")

    # 3. Load ONNX Session
    print(f"[+] Loading Wav2Lip ONNX model from {MODEL_PATH}...")
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

    # 4. Prepare Jack image & face crop
    jack_img = cv2.imread(JACK_IMG_PATH)
    jx1, jy1, jx2, jy2 = 113, 137, 328, 352
    jw, jh = jx2 - jx1, jy2 - jy1
    j_face_crop = jack_img[jy1:jy2, jx1:jx2]
    j_face_96 = cv2.resize(j_face_crop, (96, 96))
    j_face_rgb = cv2.cvtColor(j_face_96, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    j_masked = j_face_rgb.copy()
    j_masked[48:, :] = 0.0

    j_vid_single = np.concatenate([j_masked.transpose(2, 0, 1), j_face_rgb.transpose(2, 0, 1)], axis=0) # shape (6, 96, 96)

    # Jack Lip-Only Feathered Mask
    # In face crop (215x215), mouth center is (107, 151)
    j_lip_mask = np.zeros((jh, jw), dtype=np.float32)
    cv2.ellipse(j_lip_mask, (107, 151), (38, 15), 0, 0, 360, 1.0, -1)
    j_lip_mask = cv2.GaussianBlur(j_lip_mask, (9, 9), 0)

    # Pre-render Esperanza resting avatar
    esp_img = cv2.imread(ESP_IMG_PATH)
    esp_resting_avatar = make_rounded_avatar(esp_img, size=AVATAR_SIZE, radius=RADIUS)

    # 5. Extract Mel chunks for Turn 1
    mel_step_size = 16
    mel_idx_multiplier = 80.0 / FPS

    mel_chunks = []
    for i in range(total_frames):
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > mel.shape[1]:
            chunk = mel[:, -mel_step_size:]
        else:
            chunk = mel[:, start_idx : start_idx + mel_step_size]
        mel_chunks.append(chunk)

    print(f"[+] Extracted {len(mel_chunks)} mel chunks. Starting batch neural inference...")

    # 6. Run Wav2Lip inference in batches
    batch_size = 64
    animated_jack_frames = []

    for b_start in range(0, total_frames, batch_size):
        b_end = min(total_frames, b_start + batch_size)
        cur_batch_len = b_end - b_start

        b_mels = np.stack(mel_chunks[b_start:b_end], axis=0)[:, np.newaxis, :, :].astype(np.float32)
        b_vids = np.repeat(j_vid_single[np.newaxis, :, :, :], cur_batch_len, axis=0).astype(np.float32)

        preds = session.run(["gen"], {"mel": b_mels, "vid": b_vids})[0]

        for idx in range(cur_batch_len):
            pred_rgb = preds[idx].transpose(1, 2, 0)
            pred_bgr = cv2.cvtColor((pred_rgb * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            gen_face = cv2.resize(pred_bgr, (jw, jh), interpolation=cv2.INTER_LANCZOS4)

            # Feathered lip-only blend: 100% sharp beard, mustache, and skin
            res_face = j_face_crop.copy()
            for c in range(3):
                res_face[:, :, c] = np.uint8(j_face_crop[:, :, c] * (1.0 - j_lip_mask) + gen_face[:, :, c] * j_lip_mask)

            full_jack = jack_img.copy()
            full_jack[jy1:jy2, jx1:jx2] = res_face
            animated_jack_frames.append(full_jack)

        print(f"  -> Processed {b_end}/{total_frames} frames ({b_end/total_frames*100:.1f}%)")

    # 7. Setup Subtitles
    with open(SUBS_PATH, "r", encoding="utf-8") as f:
        subtitles = json.load(f)

    # 8. Launch FFmpeg Pipe for test clip
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-i", turn1_audio_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-shortest",
        OUT_TEST_MP4
    ]

    print(f"[🎬] Compositing and encoding test video to {OUT_TEST_MP4}...")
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

    for f in range(total_frames):
        t = f / FPS

        # Update active subtitle
        while sub_idx < num_subs - 1 and subtitles[sub_idx]["end"] < t:
            sub_idx += 1
        active_sub = subtitles[sub_idx]
        is_sub_active = active_sub["start"] <= t <= active_sub["end"] + 0.35

        # Audio RMS for reactive glow/meters
        s_start = f * samples_per_frame
        s_end = min(len(turn1_audio), s_start + samples_per_frame)
        if s_end > s_start:
            frame_rms = float(np.sqrt(np.mean(turn1_audio[s_start:s_end]**2)))
        else:
            frame_rms = 0.0
        smoothed_rms = 0.60 * smoothed_rms + 0.40 * frame_rms
        rms_norm = min(1.0, smoothed_rms * 8.0)
        is_speaking = rms_norm > 0.05

        # Get animated Jack avatar for this frame
        jack_cv = animated_jack_frames[f]
        jack_av = make_rounded_avatar(jack_cv, size=AVATAR_SIZE, radius=RADIUS)

        # Assemble Frame Canvas
        canvas = Image.new("RGB", (W, H), bg_color)
        draw = ImageDraw.Draw(canvas)

        # ---------------- Jack (Top) ----------------
        canvas.paste(jack_av, (131, 44), jack_av)
        draw.text((30, 16), "JACK", font=font_title, fill=(255, 255, 255))
        draw.rounded_rectangle([85, 16, 245, 32], radius=4, fill=(24, 40, 56), outline=(0, 150, 200))
        draw.text((92, 19), "NEURAL CLONE | F5-TTS", font=font_badge, fill=(0, 210, 255))

        if is_speaking:
            glow_val = int(180 + 75 * math.sin(f * 0.4))
            draw.rounded_rectangle([129, 42, 383, 296], radius=22, outline=(0, glow_val, 255), width=3)
            draw.text((355, 18), "● SPEAKING", font=font_state, fill=(0, 255, 160))
            for b in range(5):
                h_bar = max(3, int((10 + 10 * math.sin(f * 0.6 + b * 1.2)) * rms_norm))
                draw.rectangle([450 + b*8, 30 - h_bar, 454 + b*8, 30], fill=(0, 210, 255))
        else:
            draw.rounded_rectangle([129, 42, 383, 296], radius=22, outline=(48, 56, 74), width=2)
            draw.text((355, 18), "○ READY", font=font_state, fill=(110, 125, 145))

        # Divider
        draw.line([(30, 348), (482, 348)], fill=(32, 38, 52), width=1)

        # ---------------- Esperanza (Bottom) ----------------
        canvas.paste(esp_resting_avatar, (131, 390), esp_resting_avatar)
        draw.text((30, 362), "ESPERANZA", font=font_title, fill=(255, 255, 255))
        draw.rounded_rectangle([140, 362, 280, 378], radius=4, fill=(22, 44, 40), outline=(0, 160, 120))
        draw.text((147, 365), "AI ASSISTANT | KOKORO", font=font_badge, fill=(0, 220, 160))
        draw.rounded_rectangle([129, 388, 383, 642], radius=22, outline=(48, 56, 74), width=2)
        draw.text((355, 364), "○ LISTENING", font=font_state, fill=(110, 125, 145))

        # ---------------- Subtitles ----------------
        draw.rounded_rectangle([24, 660, 488, 750], radius=12, fill=card_bg, outline=card_border, width=1)
        if is_sub_active:
            spk_name = active_sub["speaker"]
            spk_color = (0, 210, 255) if spk_name == "Jack" else (0, 230, 160)
            draw.text((38, 668), f"{spk_name}:", font=font_spk, fill=spk_color)
            sub_lines = wrap_text(active_sub["text"], max_chars=54)
            for l_idx, line in enumerate(sub_lines[:3]):
                draw.text((38, 688 + l_idx * 17), line, font=font_sub, fill=(235, 240, 250))

        pipe.stdin.write(canvas.tobytes())

    pipe.stdin.close()
    pipe.wait()

    if os.path.exists(turn1_audio_path):
        os.remove(turn1_audio_path)

    elapsed = time.time() - start_time
    print(f"[✅] Completed Turn 1 Lip-Sync test in {elapsed:.1f}s!")
    print(f"[🎬] Output saved to: {OUT_TEST_MP4}")

if __name__ == "__main__":
    main()
