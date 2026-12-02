#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
render_toon_circle_v1.py - Razor-sharp 2D cel-shaded toon lip-sync & blinking
circular talking-head renderer for jack_semitoon_base.png (zero Wav2Lip blur!).

Features:
  - Draws crisp cel-shaded 2D animated mouth shapes (dark ink outline, warm shadow
    interior, subtle upper teeth, soft tongue peek, and gentle jaw/beard drop)
    strictly matching the art style of jack_semitoon_base.png.
  - Preserves the crisp white mustache as a foreground layer on top of the upper lip.
  - Audio-driven multi-viseme lip-sync (fast-attack RMS openness + spectral vowel width
    so "EE/AY" opens wider, "OH/OO" rounds narrower, and silence snaps cleanly closed).
  - Seamless periodic cel-shaded eye blinks + organic head sway & breathing.
  - Outputs feathered circle MP4 (default 250x250 or --size 512), --greenscreen,
    or alpha --transparent (.mov / .webm).

Usage:
  ./render_toon_circle_v1.py --audio comic_intro.mp3 --out test_jack_semitoon_sharp_circle.mp4
  ./render_toon_circle_v1.py --audio comic_intro.mp3 --size 512 --out intro_hd.mp4
  ./render_toon_circle_v1.py --audio comic_intro.mp3 --greenscreen --out intro_green.mp4
"""

import argparse
import math
import os
import subprocess
import sys
import time

import cv2
import dlib
import librosa
import numpy as np
import soundfile as sf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMG = os.path.join(BASE_DIR, "jack_semitoon_base.png")
DEFAULT_AUDIO = os.path.join(BASE_DIR, "comic_intro.mp3")
DEFAULT_OUT = os.path.join(BASE_DIR, "test_jack_semitoon_sharp_circle.mp4")
_LOCAL_DLIB = os.path.join(BASE_DIR, "models", "shape_predictor_68_face_landmarks.dat")
LANDMARK_DAT = os.environ.get(
    "DLIB_LANDMARKS",
    _LOCAL_DLIB if os.path.isfile(_LOCAL_DLIB) else "/home/jack/Desktop/Media_Studio/BLINK/shape_predictor_68_face_landmarks.dat",
)

SIZE = 512
FPS = 25


def detect_landmarks(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    det = dlib.get_frontal_face_detector()
    rects = det(gray, 1)
    if not rects:
        raise RuntimeError("No face detected in portrait.")
    rect = max(rects, key=lambda r: (r.right() - r.left()) * (r.bottom() - r.top()))
    if not os.path.isfile(LANDMARK_DAT):
        raise FileNotFoundError(f"Missing dlib landmark predictor: {LANDMARK_DAT}")
    pred = dlib.shape_predictor(LANDMARK_DAT)
    shape = pred(gray, rect)
    pts = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.float32)
    return pts


def extract_speech_features(audio_path, fps=FPS, duration=None):
    """Extract per-frame speech openness (0..1) and vowel width factor (0.55..1.05)."""
    wav, sr = librosa.load(audio_path, sr=16000, duration=duration)
    total_sec = len(wav) / float(sr)
    total_frames = max(1, int(round(total_sec * fps)))
    hop = max(1, int(round(sr / float(fps))))

    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=hop, center=True)[0]
    cent = librosa.feature.spectral_centroid(y=wav, sr=sr, n_fft=1024, hop_length=hop, center=True)[0]

    # Resample feature arrays cleanly to exact total_frames
    xs_src = np.linspace(0, 1, len(rms))
    xs_dst = np.linspace(0, 1, total_frames)
    rms = np.interp(xs_dst, xs_src, rms)
    cent = np.interp(xs_dst, np.linspace(0, 1, len(cent)), cent)

    # Adaptive noise floor & peak normalization (95th percentile so loud peaks don't crush normal speech)
    noise_floor = max(float(np.percentile(rms, 12)) * 1.35, 0.006)
    peak = max(float(np.percentile(rms, 96)), noise_floor + 0.02)
    raw_open = np.clip((rms - noise_floor) / (peak - noise_floor), 0.0, 1.0)
    # Gentle gamma curve so natural syllables pop expressively
    raw_open = np.power(raw_open, 0.72)

    # Fast attack, smooth natural release so syllables snap without jitter
    openness = np.zeros(total_frames, dtype=np.float32)
    cur = 0.0
    for i in range(total_frames):
        target = float(raw_open[i])
        alpha = 0.72 if target > cur else 0.48
        cur = cur + alpha * (target - cur)
        openness[i] = 0.0 if cur < 0.06 else cur

    # Spectral centroid -> vowel shape: higher freq ("EE/S/AY") = wider; lower freq ("OO/OH") = rounder/narrower
    c_lo, c_hi = 700.0, 2600.0
    norm_c = np.clip((cent - c_lo) / (c_hi - c_lo), 0.0, 1.0)
    # Smooth centroid slightly
    width_factor = np.zeros(total_frames, dtype=np.float32)
    wc = 0.5
    for i in range(total_frames):
        wc = wc * 0.55 + float(norm_c[i]) * 0.45
        width_factor[i] = 0.62 + 0.38 * wc  # 0.62 ("OO") -> 1.00 ("EE/AH")

    return wav, sr, total_frames, openness, width_factor


def build_mustache_mask(bgr, pts):
    """Extract crisp white/light-gray mustache mask directly above the mouth so it stays razor-sharp on top."""
    H, W = bgr.shape[:2]
    mouth = pts[48:68]
    mx1 = max(0, int(np.min(mouth[:, 0])) - 18)
    mx2 = min(W, int(np.max(mouth[:, 0])) + 18)
    my_line = int(round((mouth[14, 1] + mouth[18, 1]) * 0.5))
    my1 = max(0, my_line - 36)
    my2 = min(H, my_line + 1)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # White/silver-gray hair has high brightness and low saturation
    white_hair = ((hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 48)).astype(np.float32)

    # Restrict strictly to the mustache region above the inner mouth slit
    region = np.zeros((H, W), dtype=np.float32)
    region[my1:my2, mx1:mx2] = 1.0
    # Soft fade on the bottom 3px edge right at the upper lip line
    for dy in range(3):
        yy = my2 - 1 - dy
        if 0 <= yy < H:
            region[yy, mx1:mx2] *= (dy + 1) / 3.0

    mask = white_hair * region
    # Tiny anti-aliasing blur (keeps ink crisp)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    return mask[..., None]


def apply_eye_blink(bgr, eyes, amount):
    """Draw a clean cel-shaded descending upper eyelid + crisp ink lash line."""
    if amount <= 0.02:
        return bgr
    out = bgr.copy()
    H, W = out.shape[:2]

    for eye_pts in eyes:
        p0, p1, p2, p3, p4, p5 = [eye_pts[k].copy() for k in range(6)]
        upper_mid_x = int(round((p1[0] + p2[0]) * 0.5))
        upper_top_y = int(round(min(p1[1], p2[1])))
        sy1, sy2 = max(0, upper_top_y - 11), max(1, upper_top_y - 4)
        sx1, sx2 = max(0, upper_mid_x - 8), min(W, upper_mid_x + 8)
        patch = out[sy1:sy2, sx1:sx2]
        if patch.size > 0:
            lid_color = tuple(int(np.clip(c * 0.94, 0, 255)) for c in np.median(patch.reshape(-1, 3), axis=0))
        else:
            lid_color = (165, 205, 240)

        top1 = p1 + np.array([0.0, -3.5], dtype=np.float32)
        top2 = p2 + np.array([0.0, -3.5], dtype=np.float32)
        bot1 = p5 + np.array([0.0, 2.0], dtype=np.float32)
        bot2 = p4 + np.array([0.0, 2.0], dtype=np.float32)

        cur1 = p1 + (bot1 - p1) * amount
        cur2 = p2 + (bot2 - p2) * amount

        lid_poly = np.array([p0, top1, top2, p3, cur2, cur1], dtype=np.int32)
        cv2.fillPoly(out, [lid_poly], lid_color, lineType=cv2.LINE_AA)

        lash_curve = np.array([p0, cur1, cur2, p3], dtype=np.int32)
        cv2.polylines(out, [lash_curve], False, (34, 28, 30), thickness=2, lineType=cv2.LINE_AA)

    return out


def apply_toon_mouth(bgr, orig_bgr, pts, mustache_mask, openness, width_factor):
    """Draw a crisp cel-shaded 2D animated mouth + subtle jaw/beard drop, preserving mustache on top."""
    if openness < 0.06:
        return bgr

    out = bgr.copy()
    H, W = out.shape[:2]
    mouth = pts[48:68]

    # Exact anchor coordinates from dlib mouth landmarks
    left_c = mouth[0]
    right_c = mouth[6]
    cx = float((left_c[0] + right_c[0]) * 0.5)
    top_y = float((mouth[14, 1] + mouth[18, 1]) * 0.5) - 1.5
    full_half_w = float(np.linalg.norm(right_c - left_c)) * 0.5

    # Dynamic mouth dimensions driven by audio openness + vowel width
    # Keep width comfortably inside mustache span so corners never stick out awkwardly
    rx = full_half_w * (0.48 + 0.34 * width_factor) * (0.78 + 0.22 * openness)
    open_h = 3.0 + 23.0 * openness  # 3px slight part -> 26px big expressive open vowel

    # 1. Subtle crisp jaw & beard drop below the mouth line (up to ~7px on big vowels)
    jaw_drop = 7.0 * openness
    if jaw_drop > 0.4:
        y_start = int(round(top_y + 4))
        y_end = min(H, int(round(pts[8, 1])) + 52)
        x_start = max(0, int(round(cx - full_half_w * 2.1)))
        x_end = min(W, int(round(cx + full_half_w * 2.1)))

        roi = out[y_start:y_end, x_start:x_end]
        rh, rw = roi.shape[:2]
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)

        # Horizontal bell curve centered on jaw so cheeks blend smoothly with zero seam
        x_norm = (xx - (cx - x_start)) / max(1.0, rw * 0.46)
        wx = np.clip(1.0 - x_norm ** 2, 0.0, 1.0) ** 1.5
        # Vertical bell curve peaking right below lower lip and tapering to 0 at collar/bottom
        y_norm = yy / max(1.0, float(rh - 1))
        wy = np.maximum(0.0, np.sin(np.clip(y_norm, 0.0, 1.0) * math.pi)) ** 0.85

        dy_field = jaw_drop * wx * wy
        map_x = xx
        map_y = np.clip(yy - dy_field, 0, rh - 1)
        out[y_start:y_end, x_start:x_end] = cv2.remap(
            roi, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
        )

    # 2. Construct crisp cel-shaded mouth cavity polygon (smooth upper arch + expressive lower U-curve)
    n_pts = 28
    # Upper curve: slightly gently arched just under the mustache
    upper_pts = []
    for k in range(n_pts + 1):
        t = k / float(n_pts)  # 0 (left) -> 1 (right)
        x = cx - rx + 2.0 * rx * t
        arch = -2.2 * math.sin(t * math.pi)
        upper_pts.append((x, top_y + arch))

    # Lower curve: expressive rounded U-bowl going down by open_h
    lower_pts = []
    for k in range(n_pts, -1, -1):
        t = k / float(n_pts)  # 1 (right) -> 0 (left)
        x = cx - rx + 2.0 * rx * t
        # Rounded bowl profile (rounder on OO, wider on AH/EE)
        bowl = open_h * (math.sin(t * math.pi) ** (1.05 - 0.25 * width_factor))
        lower_pts.append((x, top_y + bowl))

    mouth_poly = np.array(upper_pts + lower_pts, dtype=np.int32)

    # Create supersampled (2x) mouth layer for ultra-crisp anti-aliased cartoon ink!
    pad = 16
    bx1 = max(0, int(np.min(mouth_poly[:, 0])) - pad)
    by1 = max(0, int(np.min(mouth_poly[:, 1])) - pad)
    bx2 = min(W, int(np.max(mouth_poly[:, 0])) + pad)
    by2 = min(H, int(np.max(mouth_poly[:, 1])) + pad)
    bw, bh = bx2 - bx1, by2 - by1
    if bw < 6 or bh < 6:
        return out

    S = 2
    sub_bg = cv2.resize(out[by1:by2, bx1:bx2], (bw * S, bh * S), interpolation=cv2.INTER_LANCZOS4)
    poly_s = ((mouth_poly - np.array([bx1, by1])) * S).astype(np.int32)

    # Cavity mask at 2x
    cavity_mask = np.zeros((bh * S, bw * S), dtype=np.uint8)
    cv2.fillPoly(cavity_mask, [poly_s], 255, lineType=cv2.LINE_AA)

    # Layer inside the cavity
    interior = sub_bg.copy()
    # Deep warm cel-shaded mouth interior (BGR)
    cv2.fillPoly(interior, [poly_s], (46, 30, 56), lineType=cv2.LINE_AA)

    # Subtle warm coral-rose tongue peeking at bottom on medium-to-wide open vowels
    if open_h > 9.5:
        t_cx = int(round((cx - bx1) * S))
        t_cy = int(round((top_y + open_h * 0.96 - by1) * S))
        t_rx = max(4, int(round(rx * 0.62 * S)))
        t_ry = max(3, int(round(open_h * 0.36 * S)))
        cv2.ellipse(interior, (t_cx, t_cy), (t_rx, t_ry), 0, 180, 360, (112, 118, 205), -1, lineType=cv2.LINE_AA)
        # Subtle warm highlight on tongue curve
        cv2.ellipse(interior, (t_cx, t_cy), (int(t_rx * 0.72), int(t_ry * 0.62)), 0, 195, 345, (138, 146, 224), 2, lineType=cv2.LINE_AA)

    # Clean warm ivory upper teeth strip just beneath the mustache on open vowels
    if open_h > 7.0:
        teeth_h = min(open_h * 0.34, 7.5)
        teeth_poly = []
        for k in range(n_pts + 1):
            t = k / float(n_pts)
            x = (cx - rx * 0.82 + 1.64 * rx * t - bx1) * S
            y = (top_y - 2.0 - by1) * S
            teeth_poly.append((x, y))
        for k in range(n_pts, -1, -1):
            t = k / float(n_pts)
            x = (cx - rx * 0.82 + 1.64 * rx * t - bx1) * S
            curve = teeth_h * (0.72 + 0.28 * math.sin(t * math.pi))
            y = (top_y + curve - by1) * S
            teeth_poly.append((x, y))
        tp = np.array(teeth_poly, dtype=np.int32)
        cv2.fillPoly(interior, [tp], (232, 240, 246), lineType=cv2.LINE_AA)
        cv2.polylines(interior, [tp], True, (75, 65, 72), thickness=2, lineType=cv2.LINE_AA)

    # Composite interior strictly inside cavity mask
    cm = (cavity_mask.astype(np.float32) / 255.0)[..., None]
    comp = (sub_bg.astype(np.float32) * (1.0 - cm) + interior.astype(np.float32) * cm).astype(np.uint8)

    # Soft warm lower lip shading right below the lower curve
    lip_pts = np.array([(p - np.array([bx1, by1])) * S for p in lower_pts], dtype=np.int32)
    lip_shadow = lip_pts.copy()
    lip_shadow[:, 1] += int(round(3.2 * S))
    cv2.polylines(comp, [lip_shadow], False, (132, 162, 214), thickness=int(round(3.0 * S)), lineType=cv2.LINE_AA)

    # Crisp dark ink cartoon outline around the mouth (matches portrait's ink line weight!)
    cv2.polylines(comp, [poly_s], True, (36, 28, 32), thickness=int(round(2.1 * S)), lineType=cv2.LINE_AA)

    # Downsample 2x -> 1x with Lanczos for razor-sharp anti-aliased ink
    out[by1:by2, bx1:bx2] = cv2.resize(comp, (bw, bh), interpolation=cv2.INTER_AREA)

    # 3. Restore original razor-sharp white mustache pixels on TOP so mustache naturally overlaps upper lip
    out = (out.astype(np.float32) * (1.0 - mustache_mask) + orig_bgr.astype(np.float32) * mustache_mask).astype(np.uint8)
    return out


def blink_envelope(frame_idx, blink_centers):
    best = 0.0
    for c in blink_centers:
        d = abs(frame_idx - c)
        if d <= 3.5:
            val = math.cos((d / 3.5) * (math.pi / 2.0)) ** 1.6
            if val > best:
                best = val
    return best


def main():
    ap = argparse.ArgumentParser(description="Razor-sharp 2D cel-shaded toon lip-sync circle renderer.")
    ap.add_argument("--image", default=DEFAULT_IMG, help="Semi-toon 512x512 portrait PNG")
    ap.add_argument("--audio", default=DEFAULT_AUDIO, help="Input speech MP3/WAV")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output video path")
    ap.add_argument("--duration", type=float, default=None, help="Optional max duration in seconds")
    ap.add_argument("--size", type=int, default=250, help="Final output diameter/size in px (default: 250)")
    ap.add_argument("--feather", type=float, default=7.0, help="Circle edge feather in px (default: 7.0)")
    ap.add_argument("--bg-color", default="10,12,18", help="RGB background color (default: 10,12,18)")
    ap.add_argument("--greenscreen", action="store_true", help="Bright chroma-key green background (#00FF00)")
    ap.add_argument("--transparent", action="store_true", help="True alpha channel (.mov ProRes 4444 or .webm VP9)")
    args = ap.parse_args()

    t0 = time.time()
    if not os.path.isfile(args.image):
        print(f"[!] Portrait not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.audio):
        print(f"[!] Audio not found: {args.audio}", file=sys.stderr)
        sys.exit(1)

    orig_img = cv2.imread(args.image)
    if orig_img.shape[0] != SIZE or orig_img.shape[1] != SIZE:
        orig_img = cv2.resize(orig_img, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)

    pts = detect_landmarks(orig_img)
    eyes = [pts[36:42], pts[42:48]]
    mustache_mask = build_mustache_mask(orig_img, pts)

    wav, sr, total_frames, openness, width_factor = extract_speech_features(args.audio, FPS, args.duration)
    dur_s = total_frames / float(FPS)
    print(f"[+] Portrait: {os.path.basename(args.image)} | Audio: {os.path.basename(args.audio)} ({dur_s:.2f}s, {total_frames} frames)")

    # Write clean temp WAV for FFmpeg muxing
    tmp_wav = "/tmp/toon_circle_audio.wav"
    sf.write(tmp_wav, wav, sr)

    # Pre-compute circular feather mask at output size
    C = args.size
    yy, xx = np.mgrid[0:C, 0:C].astype(np.float32)
    dist = np.sqrt((xx - (C - 1) / 2.0) ** 2 + (yy - (C - 1) / 2.0) ** 2)
    outer_r = (C / 2.0) - 2.0
    if args.greenscreen:
        feather = min(args.feather, 2.0)
        bg_bgr = np.array([0.0, 255.0, 0.0], dtype=np.float32)
    else:
        feather = args.feather
        r_c, g_c, b_c = [float(x) for x in args.bg_color.split(",")]
        bg_bgr = np.array([b_c, g_c, r_c], dtype=np.float32)

    alpha = np.clip((outer_r - dist) / max(0.5, feather), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    alpha_u8 = np.round(alpha * 255.0).astype(np.uint8)[..., None]
    alpha_3 = alpha[..., None]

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
        v_args = ["-c:v", "libx264", "-preset", "fast", "-crf", "16", "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p"]
        in_pix_fmt = "bgr24"

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{C}x{C}", "-pix_fmt", in_pix_fmt, "-r", str(FPS), "-i", "-",
        "-i", tmp_wav,
        *v_args, "-shortest",
        args.out,
    ]
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # Natural blinks every ~3.2s
    blink_centers = [int(round(t * FPS)) for t in np.arange(1.6, dur_s - 0.5, 3.2)]
    pivot = (SIZE * 0.5, SIZE * 0.86)
    loop_period = 10.0 * FPS  # 10s smooth organic sway cycle

    for i in range(total_frames):
        # 1. Start from crisp 512x512 portrait
        fr = orig_img

        # 2. Apply crisp cel-shaded eye blink
        b_amt = blink_envelope(i, blink_centers)
        if b_amt > 0.02:
            fr = apply_eye_blink(fr, eyes, b_amt)

        # 3. Apply crisp cel-shaded animated toon mouth (mustache preserved razor-sharp on top)
        if openness[i] >= 0.06:
            fr = apply_toon_mouth(fr, orig_img, pts, mustache_mask, float(openness[i]), float(width_factor[i]))

        # 4. Gentle organic head sway & subtle speaking nod
        phase = (2.0 * math.pi * i) / loop_period
        speak_nod = -0.8 * float(openness[i])
        angle_deg = 1.0 * math.sin(phase) + 0.35 * math.sin(2.0 * phase)
        scale = 1.035 + 0.007 * math.sin(2.0 * phase)
        dx = 2.4 * math.sin(phase + 0.4)
        dy = 2.0 * math.sin(2.0 * phase) + speak_nod

        M = cv2.getRotationMatrix2D(pivot, angle_deg, scale)
        M[0, 2] += dx
        M[1, 2] += dy

        warped = cv2.warpAffine(
            fr, M, (SIZE, SIZE),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # 5. Crisp downscale to target circle diameter & composite
        small = cv2.resize(warped, (C, C), interpolation=cv2.INTER_AREA)
        if args.transparent:
            out_fr = np.concatenate([small, alpha_u8], axis=2)
        else:
            out_fr = (small.astype(np.float32) * alpha_3 + bg_bgr * (1.0 - alpha_3)).clip(0, 255).astype(np.uint8)
        pipe.stdin.write(out_fr.tobytes())

    pipe.stdin.close()
    pipe.wait()

    elapsed = time.time() - t0
    print(f"[✅] Rendered {total_frames} razor-sharp toon frames in {elapsed:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
