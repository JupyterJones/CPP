#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
render_circle_preview.py - Renders a lightly feathered 250x250 circular lip-sync preview
from newjack_cropped.mp4 + newjack_lipsync_data.json.
Supports swapping in wav2lip_gan.onnx and optional gfpgan_1.4.onnx once downloaded.
"""

import os
import sys
import json
import time
import argparse
import subprocess
import cv2
import librosa
import soundfile as sf
import numpy as np
import onnxruntime as ort

BASE_DIR = "/home/jack/Desktop/CPP"
DEFAULT_VID = os.path.join(BASE_DIR, "newjack_cropped.mp4")
DEFAULT_DATA = os.path.join(BASE_DIR, "newjack_lipsync_data.json")
DEFAULT_AUDIO = os.path.join(BASE_DIR, "how_it_works.mp3")
DEFAULT_MODEL = "/media/jack/9930-14E1/huggingface_cache/hub/models--bluefoxcreation--Wav2lip-Onnx/snapshots/921db35c2c6acdeb4c21c773e4342c00e8985bae/wav2lip.onnx"

def audio_to_mel(audio_path, duration=None):
    wav, sr = librosa.load(audio_path, sr=16000, duration=duration)
    wav_pre = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
    D = librosa.stft(wav_pre, n_fft=800, hop_length=200, win_length=800, window="hann")
    mel_basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    mel = np.dot(mel_basis, np.abs(D))
    min_level = np.exp(-100 / 20 * np.log(10))
    mel_db = 20 * np.log10(np.maximum(min_level, mel)) - 20
    return np.clip((2 * 4.0) * ((mel_db - (-100)) / 100.0) - 4.0, -4.0, 4.0)

def restore_face_gfpgan(gfp_sess, bgr_img):
    # GFPGAN ONNX expects 512x512 RGB normalized to [-1, 1]
    h, w = bgr_img.shape[:2]
    inp = cv2.resize(bgr_img, (512, 512), interpolation=cv2.INTER_LANCZOS4)
    rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    tensor = rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)
    inp_name = gfp_sess.get_inputs()[0].name
    out = gfp_sess.run(None, {inp_name: tensor})[0][0]
    out = out.transpose(1, 2, 0)
    out = ((out * 0.5 + 0.5).clip(0, 1) * 255.0).astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    return cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_AREA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=DEFAULT_VID)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--audio", default=DEFAULT_AUDIO)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gfpgan", default=None)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--circle_size", type=int, default=250)
    ap.add_argument("--canvas_size", type=int, default=280)
    ap.add_argument("--feather", type=float, default=4.0)
    ap.add_argument("--transparent", action="store_true", help="Output transparent alpha video (.webm VP9 or .mov ProRes 4444)")
    ap.add_argument("--greenscreen", action="store_true", help="Output standard H.264 .mp4 on pure #00FF00 chroma green with crisp circle edge (no feather)")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "test_newjack_circle_preview.mp4"))
    args = ap.parse_args()

    t0 = time.time()
    with open(args.data) as f:
        meta = json.load(f)
    boxes = meta["face_boxes"]
    fps = meta["fps"]

    cap = cv2.VideoCapture(args.video)
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret: break
        frames.append(fr)
    cap.release()
    n_vid = len(frames)

    total_frames = int(args.duration * fps)
    mel = audio_to_mel(args.audio, duration=args.duration + 1.0)
    wav_full, sr_full = sf.read(args.audio)
    if wav_full.ndim > 1:
        wav_full = wav_full.mean(axis=1)
    tmp_wav = "/tmp/circle_preview_audio.wav"
    sf.write(tmp_wav, wav_full[:int(args.duration * sr_full)], sr_full)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.model, opts, providers=["CPUExecutionProvider"])
    gfp_sess = ort.InferenceSession(args.gfpgan, opts, providers=["CPUExecutionProvider"]) if args.gfpgan else None

    # Precompute circular mask on canvas_size x canvas_size
    C = args.canvas_size
    R = args.circle_size // 2
    if args.greenscreen:
        bg_color = np.array([0, 255, 0], dtype=np.float32)  # Pure #00FF00 chroma key green (BGR)
        feather = 0.0  # Hard crisp edge so chroma-keying leaves zero green fringe
    else:
        bg_color = np.array([22, 16, 14], dtype=np.float32)  # BGR dark studio bg matching our layout (14,16,22 RGB)
        feather = args.feather
    yy, xx = np.ogrid[:C, :C]
    dist = np.sqrt((xx - C / 2.0) ** 2 + (yy - C / 2.0) ** 2)
    if feather <= 0.0:
        circle_alpha = (dist <= R).astype(np.float32)[..., None]
    else:
        circle_alpha = np.clip((R - dist) / feather, 0.0, 1.0)[..., None].astype(np.float32)

    def vid_idx(i):
        cycle = max(1, 2 * n_vid - 2)
        p = i % cycle
        return p if p < n_vid else cycle - p

    if args.transparent:
        ext = os.path.splitext(args.out)[1].lower()
        if ext == ".mov":
            v_args = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-c:a", "aac", "-b:a", "192k"]
        else:
            if ext != ".webm":
                args.out = os.path.splitext(args.out)[0] + ".webm"
            v_args = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "1M", "-crf", "24", "-deadline", "good", "-cpu-used", "4", "-auto-alt-ref", "0", "-c:a", "libopus", "-b:a", "128k"]
        in_pix_fmt = "bgra"
    else:
        v_args = ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p"]
        in_pix_fmt = "bgr24"

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{C}x{C}", "-pix_fmt", in_pix_fmt, "-r", str(fps), "-i", "-",
        "-i", tmp_wav,
        *v_args, "-shortest",
        args.out
    ]
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    mel_step_size = 16
    mel_mult = 80.0 / fps
    batch_size = 64
    samples = []

    for b_start in range(0, total_frames, batch_size):
        b_end = min(total_frames, b_start + batch_size)
        b_mels, b_vids, b_meta = [], [], []
        for i in range(b_start, b_end):
            vi = vid_idx(i)
            x1, y1, x2, y2 = boxes[vi]
            face = frames[vi][y1:y2, x1:x2]
            f96 = cv2.resize(face, (96, 96))
            f_rgb = cv2.cvtColor(f96, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            masked = f_rgb.copy()
            masked[48:, :] = 0.0
            vid_t = np.concatenate([masked.transpose(2, 0, 1), f_rgb.transpose(2, 0, 1)], axis=0)
            s_idx = int(i * mel_mult)
            m_chunk = mel[:, -mel_step_size:] if s_idx + mel_step_size > mel.shape[1] else mel[:, s_idx:s_idx + mel_step_size]
            b_mels.append(m_chunk)
            b_vids.append(vid_t)
            b_meta.append((i, vi, x1, y1, x2, y2))

        preds = sess.run(["gen"], {
            "mel": np.stack(b_mels)[:, None, :, :].astype(np.float32),
            "vid": np.stack(b_vids).astype(np.float32)
        })[0]

        for j, (fi, vi, x1, y1, x2, y2) in enumerate(b_meta):
            fr_out = frames[vi].copy()
            w, h = x2 - x1, y2 - y1
            pred_rgb = (preds[j].transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
            gen_face = cv2.resize(cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_LANCZOS4)

            face_orig = fr_out[y1:y2, x1:x2]
            # Feathered mouth + lower-lip/upper-chin mask
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(mask, (int(w * 0.50), int(h * 0.72)), (int(w * 0.27), int(h * 0.16)), 0, 0, 360, 1.0, -1)
            k = max(13, (int(w * 0.09) | 1))
            mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]

            if gfp_sess is not None:
                # Paste Wav2Lip-GAN mouth onto crisp original face FIRST so GFPGAN has full HD context,
                # then blend restored HD lips/mustache back inside the mouth mask (keeping original eyes 100% authentic)
                pre_gfp = (face_orig.astype(np.float32) * (1.0 - mask) + gen_face.astype(np.float32) * mask).clip(0, 255).astype(np.uint8)
                restored = restore_face_gfpgan(gfp_sess, pre_gfp)
                fr_out[y1:y2, x1:x2] = (face_orig.astype(np.float32) * (1.0 - mask) + restored.astype(np.float32) * mask).clip(0, 255).astype(np.uint8)
                if (fi + 1) % 25 == 0 or (fi + 1) == total_frames:
                    print(f"  [GFPGAN] {fi + 1}/{total_frames} frames ({(fi + 1)/total_frames*100:.1f}%) | elapsed {time.time() - t0:.0f}s", flush=True)
            else:
                blur = cv2.GaussianBlur(gen_face, (0, 0), 1.2)
                gen_face = cv2.addWeighted(gen_face, 1.4, blur, -0.4, 0)
                fr_out[y1:y2, x1:x2] = (face_orig.astype(np.float32) * (1.0 - mask) + gen_face.astype(np.float32) * mask).clip(0, 255).astype(np.uint8)

            # Scale to canvas_size and apply lightly feathered circle
            fr_small = cv2.resize(fr_out, (C, C), interpolation=cv2.INTER_AREA).astype(np.float32)
            if args.transparent:
                alpha_u8 = (circle_alpha[:, :, 0] * 255.0).clip(0, 255).astype(np.uint8)
                bgr_u8 = fr_small.clip(0, 255).astype(np.uint8)
                comp = np.dstack([bgr_u8, alpha_u8])
                pipe.stdin.write(comp.tobytes())
                if fi in (35, 85, 160, 240):
                    samples.append(bgr_u8)
            else:
                comp = (fr_small * circle_alpha + bg_color * (1.0 - circle_alpha)).clip(0, 255).astype(np.uint8)
                pipe.stdin.write(comp.tobytes())
                if fi in (35, 85, 160, 240):
                    samples.append(comp)

    pipe.stdin.close()
    pipe.wait()
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)
    if samples:
        cv2.imwrite("/tmp/test_circle_preview_strip.jpg", np.hstack(samples))
    print(f"[✅] Rendered {total_frames} frames in {time.time() - t0:.1f}s -> {args.out}")

if __name__ == "__main__":
    main()
