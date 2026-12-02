#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
prepare_jack_orange_lipsync.py - Builds full-beard + orange t-shirt video from jack.mp4,
extracts smoothed per-frame face/lip tracking data, and renders Turn 1 lip-sync test.
"""

import os
import json
import time
import shutil
import subprocess
import cv2
import dlib
import librosa
import soundfile as sf
import numpy as np
import onnxruntime as ort

BASE_DIR = "/home/jack/Desktop/CPP"
SRC_VIDEO = os.path.join(BASE_DIR, "jack.mp4")
SHIRT_ART = "/home/jack/.gemini/antigravity-cli/brain/a4c3bdbf-7f4b-42e8-a5fa-ea61bd719e11/jack_orange_shirt_base_v2_1796173355271.jpg"
SHIRT_BASE_PNG = os.path.join(BASE_DIR, "jack_orange_shirt_base.png")
CROPPED_VIDEO = os.path.join(BASE_DIR, "jack_cropped_v2.mp4")
LIPSYNC_DATA = os.path.join(BASE_DIR, "jack_lipsync_data_v2.json")
AUDIO_PATH = os.path.join(BASE_DIR, "how_it_works.mp3")
MODEL_PATH = "/media/jack/9930-14E1/huggingface_cache/hub/models--bluefoxcreation--Wav2lip-Onnx/snapshots/921db35c2c6acdeb4c21c773e4342c00e8985bae/wav2lip.onnx"
OUT_TEST_MP4 = os.path.join(BASE_DIR, "test_jack_orange_lipsync.mp4")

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

def build_orange_shirt_video():
    print(f"[1/3] Building full-beard + orange t-shirt video -> {CROPPED_VIDEO}...")
    shirt_1024 = cv2.imread(SHIRT_ART)
    shirt_1024 = cv2.resize(shirt_1024, (1024, 1024), interpolation=cv2.INTER_AREA)
    cv2.imwrite(SHIRT_BASE_PNG, shirt_1024)
    shirt_512 = cv2.resize(shirt_1024, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    # Extract clean orange shirt mask from shirt_512 in HSV space (only in lower region y >= 320)
    hsv = cv2.cvtColor(shirt_512, cv2.COLOR_BGR2HSV)
    # Orange hue in OpenCV HSV is ~5..25, saturation > 80
    orange_raw = ((hsv[:, :, 0] >= 4) & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 40)).astype(np.float32)
    orange_raw[:325, :] = 0.0
    # Clean small specks & gently feather
    orange_raw = cv2.morphologyEx(orange_raw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    shirt_mask_base = cv2.GaussianBlur(orange_raw, (5, 5), 0)

    # Side padding blend mask: video occupies x=[85..427] in 512x512 (1080/1620 * 512 = 341.3 px centered)
    # Use shirt_512 clean wall outside x=[96..416] with smooth 20px feather
    x_grid = np.arange(SIZE, dtype=np.float32)
    side_keep_vid = np.clip((x_grid - 88.0) / 22.0, 0.0, 1.0) * np.clip((424.0 - x_grid) / 22.0, 0.0, 1.0)
    side_wall_mask = (1.0 - side_keep_vid)[None, :].repeat(SIZE, axis=0)

    # Convert source video to 25fps raw frames in memory (679 frames at 512x512 is small, ~500MB; stream via ffmpeg)
    # First normalize source video to 25fps cropped 1080x1620 -> scaled to 342x512
    tmp_vid = "/tmp/jack_1620_25fps.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", SRC_VIDEO,
        "-vf", f"crop=1080:1620:0:0,scale=342:{SIZE}:flags=lanczos,fps={FPS}",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        tmp_vid
    ], check=True, stderr=subprocess.DEVNULL)

    cap = cv2.VideoCapture(tmp_vid)
    raw_frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        raw_frames.append(fr)
    cap.release()
    os.remove(tmp_vid)

    # Reference gray face region from shirt_512 for sub-pixel tracking
    ref_face = cv2.cvtColor(shirt_512[110:310, 140:370], cv2.COLOR_BGR2GRAY).astype(np.float32)
    hanning = cv2.createHanningWindow((230, 200), cv2.CV_32F)

    # Pre-compute frame-by-frame (dx, dy) shifts and smooth them
    shifts = []
    for fr in raw_frames:
        canvas = shirt_512.copy()
        canvas[:, 85:427] = fr
        cur_face = cv2.cvtColor(canvas[110:310, 140:370], cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(ref_face, cur_face, hanning)
        # Clamp unrealistic jumps
        dx = float(np.clip(dx, -25.0, 25.0))
        dy = float(np.clip(dy, -25.0, 25.0))
        shifts.append((dx, dy))

    shifts_arr = np.array(shifts, dtype=np.float32)
    # Smooth shifts slightly to keep shirt rock-steady yet naturally coupled to body
    ks = 9
    for k in range(2):
        padded = np.pad(shifts_arr[:, k], ks // 2, mode="edge")
        shifts_arr[:, k] = np.convolve(padded, np.ones(ks) / ks, mode="valid")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{SIZE}x{SIZE}", "-pix_fmt", "bgr24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
        CROPPED_VIDEO
    ]
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    comp_frames = []
    for idx, fr in enumerate(raw_frames):
        dx, dy = shifts_arr[idx]
        # Place live video (342x512) centered in 512x512
        vid_canvas = shirt_512.copy()
        vid_canvas[:, 85:427] = fr

        # Match brightness slightly on side wall to live frame wall
        # Warp shirt_512 and shirt_mask_base by (dx, dy) so collar follows Jack's beard/neck naturally
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shirt_shifted = cv2.warpAffine(shirt_512, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        smask_shifted = cv2.warpAffine(shirt_mask_base, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # In the shirt boundary zone, preserve bright white/gray moving beard hairs over the shirt
        # Skin is warm (R - B > 30); white/silver beard has low R-B and high luminance
        b_ch = vid_canvas[:, :, 0].astype(np.float32)
        r_ch = vid_canvas[:, :, 2].astype(np.float32)
        beard_prob = np.clip((32.0 - (r_ch - b_ch)) / 18.0, 0.0, 1.0) * np.clip((b_ch - 125.0) / 45.0, 0.0, 1.0)
        # Only protect beard in the beard zone (x=130..382, y=325..465)
        beard_zone = np.zeros((SIZE, SIZE), dtype=np.float32)
        cv2.ellipse(beard_zone, (int(256 + dx), int(385 + dy)), (120, 75), 0, 0, 360, 1.0, -1)
        beard_zone = cv2.GaussianBlur(beard_zone, (15, 15), 0)
        beard_override = beard_prob * beard_zone

        # Final alpha for shirt + clean side walls
        shirt_alpha = np.clip(smask_shifted * (1.0 - 0.85 * beard_override), 0.0, 1.0)
        total_overlay_alpha = np.maximum(shirt_alpha, side_wall_mask)

        # Blend: side walls come from static shirt_512 (rock-steady wall), shirt comes from shirt_shifted
        overlay_img = np.where(side_wall_mask[..., None] > shirt_alpha[..., None], shirt_512, shirt_shifted)
        out = (vid_canvas.astype(np.float32) * (1.0 - total_overlay_alpha[..., None]) +
               overlay_img.astype(np.float32) * total_overlay_alpha[..., None]).clip(0, 255).astype(np.uint8)

        comp_frames.append(out)
        pipe.stdin.write(out.tobytes())

    pipe.stdin.close()
    pipe.wait()
    print(f"      Built {len(comp_frames)} frames -> {CROPPED_VIDEO}")
    return comp_frames

def extract_lipsync_data(frames):
    print(f"[2/3] Extracting smoothed face/lip tracking data -> {LIPSYNC_DATA}...")
    n = len(frames)
    det = dlib.get_frontal_face_detector()
    raw_boxes = [None] * n
    last_box = [135, 115, 375, 365]

    step = 3
    for i in range(0, n, step):
        gray = cv2.cvtColor(cv2.resize(frames[i], (256, 256)), cv2.COLOR_BGR2GRAY)
        rects = det(gray, 0)
        if rects:
            r = max(rects, key=lambda b: (b.right() - b.left()) * (b.bottom() - b.top()))
            x1, y1, x2, y2 = r.left() * 2, r.top() * 2, r.right() * 2, r.bottom() * 2
            h = y2 - y1
            w = x2 - x1
            # Standard Wav2Lip chin padding so mouth sits at ~70-73% of face box
            y1_p = max(0, int(y1 - 0.04 * h))
            y2_p = min(SIZE, int(y2 + 0.14 * h))
            x1_p = max(0, int(x1 - 0.04 * w))
            x2_p = min(SIZE, int(x2 + 0.04 * w))
            last_box = [x1_p, y1_p, x2_p, y2_p]
        raw_boxes[i] = last_box

    known = [i for i in range(n) if raw_boxes[i] is not None]
    interp_boxes = np.zeros((n, 4), dtype=np.float32)
    for k in range(4):
        vals = [raw_boxes[i][k] for i in known]
        interp_boxes[:, k] = np.interp(np.arange(n), known, vals)

    ks = 15
    smooth_boxes = np.zeros_like(interp_boxes)
    for k in range(4):
        padded = np.pad(interp_boxes[:, k], ks // 2, mode="edge")
        smooth_boxes[:, k] = np.convolve(padded, np.ones(ks) / ks, mode="valid")

    boxes_int = np.round(smooth_boxes).astype(int).tolist()
    data = {
        "source_video": os.path.basename(SRC_VIDEO),
        "cropped_video": os.path.basename(CROPPED_VIDEO),
        "shirt_base": os.path.basename(SHIRT_BASE_PNG),
        "width": SIZE,
        "height": SIZE,
        "fps": FPS,
        "frame_count": n,
        "face_boxes": boxes_int,
    }
    with open(LIPSYNC_DATA, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"      Tracked {n} frames. Median face box: {np.median(smooth_boxes, axis=0).astype(int).tolist()}")
    return boxes_int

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
    tmp_wav = "/tmp/turn1_jack_orange_test.wav"
    sf.write(tmp_wav, turn1_wav, sr_full)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])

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

    sample_frames = []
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
            b_meta.append((i, vi, x1, y1, x2, y2))

        mels_np = np.stack(b_mels, axis=0)[:, None, :, :].astype(np.float32)
        vids_np = np.stack(b_vids, axis=0).astype(np.float32)
        preds = sess.run(["gen"], {"mel": mels_np, "vid": vids_np})[0]

        for j, (fi, vi, x1, y1, x2, y2) in enumerate(b_meta):
            fr_out = frames[vi].copy()
            w, h = x2 - x1, y2 - y1
            pred_rgb = (preds[j].transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
            pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
            gen_face = cv2.resize(pred_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

            # Gentle sharpen
            blur = cv2.GaussianBlur(gen_face, (0, 0), 1.3)
            gen_sharp = cv2.addWeighted(gen_face, 1.35, blur, -0.35, 0)

            # Feathered mouth + lower-lip/upper-chin mask (preserves full beard, eyes, hair 100% sharp)
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(mask, (int(w * 0.50), int(h * 0.72)), (int(w * 0.28), int(h * 0.16)), 0, 0, 360, 1.0, -1)
            k = max(13, (int(w * 0.09) | 1))
            mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]

            face_orig = fr_out[y1:y2, x1:x2]
            blended = (face_orig.astype(np.float32) * (1.0 - mask) + gen_sharp.astype(np.float32) * mask).clip(0, 255).astype(np.uint8)
            fr_out[y1:y2, x1:x2] = blended
            pipe.stdin.write(fr_out.tobytes())
            if fi in (35, 85, 160, 260):
                sample_frames.append(cv2.resize(fr_out, (256, 256)))

    pipe.stdin.close()
    pipe.wait()
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)
    if sample_frames:
        cv2.imwrite("/tmp/test_jack_orange_strip.jpg", np.hstack(sample_frames))
    print(f"[✅] Done in {time.time() - t0:.1f}s -> {OUT_TEST_MP4}")

if __name__ == "__main__":
    frames = build_orange_shirt_video()
    boxes = extract_lipsync_data(frames)
    render_turn1_test(frames, boxes)
