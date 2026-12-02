#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
prepare_jack_video_lipsync.py - Crops jack.mp4 cleanly, extracts smoothed per-frame
face/lip tracking data (jack_lipsync_data.json), and renders a Turn 1 lip-sync test
(test_jack_video_lipsync.mp4) using the living video base.
"""

import os
import json
import time
import subprocess
import cv2
import dlib
import librosa
import soundfile as sf
import numpy as np
import onnxruntime as ort

BASE_DIR = "/home/jack/Desktop/CPP"
SRC_VIDEO = os.path.join(BASE_DIR, "jack.mp4")
CROPPED_VIDEO = os.path.join(BASE_DIR, "jack_cropped.mp4")
LIPSYNC_DATA = os.path.join(BASE_DIR, "jack_lipsync_data.json")
AUDIO_PATH = os.path.join(BASE_DIR, "how_it_works.mp3")
MODEL_PATH = "/media/jack/9930-14E1/huggingface_cache/hub/models--bluefoxcreation--Wav2lip-Onnx/snapshots/921db35c2c6acdeb4c21c773e4342c00e8985bae/wav2lip.onnx"
OUT_TEST_MP4 = os.path.join(BASE_DIR, "test_jack_video_lipsync.mp4")

FPS = 25
SIZE = 512

def audio_to_mel(audio_path, duration=None):
    wav, sr = librosa.load(audio_path, sr=16000, duration=duration)
    wav_pre = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
    D = librosa.stft(wav_pre, n_fft=800, hop_length=200, win_length=800, window="hann")
    mel_basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    mel = np.dot(mel_basis, np.abs(D))
    min_level = np.exp(-100 / 20 * np.log(10))
    mel_db = 20 * np.log10(np.maximum(min_level, mel)) - 20
    norm_mel = np.clip((2 * 4.0) * ((mel_db - (-100)) / 100.0) - 4.0, -4.0, 4.0)
    return norm_mel

def crop_source_video():
    print(f"[1/3] Cropping {SRC_VIDEO} -> {CROPPED_VIDEO} (512x512 @ {FPS}fps)...")
    # ffmpeg auto-rotates portrait metadata before filters: 1080x1920 -> crop 1080x1080 at y=60 -> scale 512x512
    cmd = [
        "ffmpeg", "-y",
        "-i", SRC_VIDEO,
        "-vf", f"crop=1080:1080:0:60,scale={SIZE}:{SIZE}:flags=lanczos,fps={FPS}",
        "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
        CROPPED_VIDEO
    ]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)

def extract_lipsync_data():
    print(f"[2/3] Extracting smoothed face/lip tracking data -> {LIPSYNC_DATA}...")
    cap = cv2.VideoCapture(CROPPED_VIDEO)
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(fr)
    cap.release()
    n = len(frames)

    det = dlib.get_frontal_face_detector()
    raw_boxes = [None] * n
    last_box = [85, 145, 425, 505]

    # Detect on every 3rd frame for speed, then interpolate + smooth
    step = 3
    for i in range(0, n, step):
        gray = cv2.cvtColor(cv2.resize(frames[i], (256, 256)), cv2.COLOR_BGR2GRAY)
        rects = det(gray, 0)
        if rects:
            r = max(rects, key=lambda b: (b.right() - b.left()) * (b.bottom() - b.top()))
            x1, y1, x2, y2 = r.left() * 2, r.top() * 2, r.right() * 2, r.bottom() * 2
            # Add Wav2Lip standard chin padding so mouth sits at ~72% height
            h = y2 - y1
            y1_p = max(0, int(y1 - 0.05 * h))
            y2_p = min(SIZE, int(y2 + 0.14 * h))
            x1_p = max(0, int(x1 - 0.04 * (x2 - x1)))
            x2_p = min(SIZE, int(x2 + 0.04 * (x2 - x1)))
            last_box = [x1_p, y1_p, x2_p, y2_p]
        raw_boxes[i] = last_box

    # Fill intermediate frames via linear interpolation
    known = [i for i in range(n) if raw_boxes[i] is not None]
    interp_boxes = np.zeros((n, 4), dtype=np.float32)
    for k in range(4):
        vals = [raw_boxes[i][k] for i in known]
        interp_boxes[:, k] = np.interp(np.arange(n), known, vals)

    # Temporal Gaussian-like smoothing (window=15 frames) to eliminate box jitter
    kernel_size = 15
    pad = kernel_size // 2
    smooth_boxes = np.zeros_like(interp_boxes)
    for k in range(4):
        padded = np.pad(interp_boxes[:, k], pad, mode="edge")
        smooth_boxes[:, k] = np.convolve(padded, np.ones(kernel_size) / kernel_size, mode="valid")

    boxes_int = np.round(smooth_boxes).astype(int).tolist()
    data = {
        "source_video": os.path.basename(SRC_VIDEO),
        "cropped_video": os.path.basename(CROPPED_VIDEO),
        "width": SIZE,
        "height": SIZE,
        "fps": FPS,
        "frame_count": n,
        "crop_rect_in_source": {"x": 0, "y": 60, "w": 1080, "h": 1080},
        "face_boxes": boxes_int,
    }
    with open(LIPSYNC_DATA, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"      Tracked {n} frames ({n/FPS:.2f}s). Median face box: {np.median(smooth_boxes, axis=0).astype(int).tolist()}")
    return frames, boxes_int

def render_turn1_test(frames, boxes):
    t0 = time.time()
    turn1_dur = 24.48
    total_frames = int(turn1_dur * FPS)
    print(f"[3/3] Rendering Turn 1 ({turn1_dur:.2f}s, {total_frames} frames) -> {OUT_TEST_MP4}...")

    mel = audio_to_mel(AUDIO_PATH, duration=turn1_dur + 1.0)
    wav_full, sr_full = sf.read(AUDIO_PATH)
    if wav_full.ndim > 1:
        wav_full = wav_full.mean(axis=1)
    turn1_wav = wav_full[:int(turn1_dur * sr_full)]
    tmp_wav = "/tmp/turn1_jack_video_test.wav"
    sf.write(tmp_wav, turn1_wav, sr_full)
    samples_per_frame = int(sr_full / FPS)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])

    # Ping-pong index helper if audio > video length
    n_vid = len(frames)
    def vid_idx(i):
        cycle = max(1, 2 * n_vid - 2)
        p = i % cycle
        return p if p < n_vid else cycle - p

    mel_step_size = 16
    mel_mult = 80.0 / FPS
    batch_size = 64

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{SIZE}x{SIZE}", "-pix_fmt", "bgr24", "-r", str(FPS),
        "-i", "-",
        "-i", tmp_wav,
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p", "-shortest",
        OUT_TEST_MP4
    ]
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for b_start in range(0, total_frames, batch_size):
        b_end = min(total_frames, b_start + batch_size)
        b_mels, b_vids, b_meta = [], [], []

        for i in range(b_start, b_end):
            vi = vid_idx(i)
            fr = frames[vi]
            x1, y1, x2, y2 = boxes[vi]
            face = fr[y1:y2, x1:x2]
            f96 = cv2.resize(face, (96, 96))
            f_rgb = cv2.cvtColor(f96, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            masked = f_rgb.copy()
            masked[48:, :] = 0.0
            vid_t = np.concatenate([masked.transpose(2, 0, 1), f_rgb.transpose(2, 0, 1)], axis=0)

            s_idx = int(i * mel_mult)
            m_chunk = mel[:, -mel_step_size:] if s_idx + mel_step_size > mel.shape[1] else mel[:, s_idx:s_idx + mel_step_size]

            b_mels.append(m_chunk)
            b_vids.append(vid_t)
            b_meta.append((vi, x1, y1, x2, y2))

        mels_np = np.stack(b_mels, axis=0)[:, None, :, :].astype(np.float32)
        vids_np = np.stack(b_vids, axis=0).astype(np.float32)
        preds = sess.run(["gen"], {"mel": mels_np, "vid": vids_np})[0]

        for j, (vi, x1, y1, x2, y2) in enumerate(b_meta):
            fr_out = frames[vi].copy()
            w, h = x2 - x1, y2 - y1
            pred_rgb = (preds[j].transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
            pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
            gen_face = cv2.resize(pred_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

            # Mild unsharp mask to match camera crispness
            blur = cv2.GaussianBlur(gen_face, (0, 0), 1.5)
            gen_sharp = cv2.addWeighted(gen_face, 1.35, blur, -0.35, 0)

            # Feathered mouth + lower-lip/jaw mask (keeps eyes, nose, forehead, outer beard 100% camera-sharp)
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(mask, (int(w * 0.50), int(h * 0.74)), (int(w * 0.28), int(h * 0.17)), 0, 0, 360, 1.0, -1)
            k = max(15, (int(w * 0.09) | 1))
            mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]

            face_orig = fr_out[y1:y2, x1:x2]
            blended = (face_orig.astype(np.float32) * (1.0 - mask) + gen_sharp.astype(np.float32) * mask).clip(0, 255).astype(np.uint8)
            fr_out[y1:y2, x1:x2] = blended
            pipe.stdin.write(fr_out.tobytes())

    pipe.stdin.close()
    pipe.wait()
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)
    print(f"[✅] Done in {time.time() - t0:.1f}s -> {OUT_TEST_MP4}")

if __name__ == "__main__":
    crop_source_video()
    frames, boxes = extract_lipsync_data()
    render_turn1_test(frames, boxes)
