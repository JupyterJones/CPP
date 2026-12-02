#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
prepare_jack_semitoon_lipsync.py - Turns a FLUX.2 semi-toon portrait of Jack
(jack_semitoon_base.png) into a seamlessly loopable, living 512x512 @ 25fps
base video with natural periodic eye blinks and gentle head sway/breathing,
plus exact per-frame Wav2Lip face tracking data (jack_semitoon_lipsync_data.json).

Plug directly into render_circle_preview.py or make_jack_circle_video.py:
  ./render_circle_preview.py \
      --video /home/jack/Desktop/CPP/jack_semitoon_living.mp4 \
      --data /home/jack/Desktop/CPP/jack_semitoon_lipsync_data.json \
      --audio /home/jack/Desktop/CPP/how_it_works.mp3 \
      --duration 6 \
      --out /home/jack/Desktop/CPP/test_jack_semitoon_circle.mp4
"""

import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import dlib
import numpy as np

BASE_DIR = "/home/jack/Desktop/CPP"
DEFAULT_IMG = os.path.join(BASE_DIR, "jack_semitoon_base.png")
DEFAULT_VID = os.path.join(BASE_DIR, "jack_semitoon_living.mp4")
DEFAULT_DATA = os.path.join(BASE_DIR, "jack_semitoon_lipsync_data.json")
LANDMARK_DAT = "/home/jack/Desktop/Media_Studio/BLINK/shape_predictor_68_face_landmarks.dat"

SIZE = 512
FPS = 25


def detect_face_and_eyes(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    det = dlib.get_frontal_face_detector()
    rects = det(gray, 1)
    if not rects:
        raise RuntimeError("No face detected in portrait! Try a clearer forward-facing portrait.")
    rect = max(rects, key=lambda r: (r.right() - r.left()) * (r.bottom() - r.top()))

    x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
    h = y2 - y1
    w = x2 - x1
    # Standard Wav2Lip chin padding so mouth sits at ~72% height
    base_box = [
        max(0, int(x1 - 0.04 * w)),
        max(0, int(y1 - 0.05 * h)),
        min(SIZE, int(x2 + 0.04 * w)),
        min(SIZE, int(y2 + 0.14 * h)),
    ]

    eyes = []
    if os.path.isfile(LANDMARK_DAT):
        predictor = dlib.shape_predictor(LANDMARK_DAT)
        shape = predictor(gray, rect)
        pts = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.float32)
        eyes = [pts[36:42], pts[42:48]]
    return base_box, eyes


def apply_eye_blink(bgr, eyes, amount):
    """Draw a clean cel-shaded descending upper eyelid + crisp ink lash line (amount in 0..1)."""
    if amount <= 0.02 or not eyes:
        return bgr
    out = bgr.copy()
    H, W = out.shape[:2]

    for eye_pts in eyes:
        # dlib eye landmark order: 0=outer/inner corner, 1,2=upper lid, 3=other corner, 4,5=lower lid
        p0, p1, p2, p3, p4, p5 = [eye_pts[k].copy() for k in range(6)]
        # Sample warm upper-eyelid skin color cleanly just above the upper lid crease
        upper_mid_x = int(round((p1[0] + p2[0]) * 0.5))
        upper_top_y = int(round(min(p1[1], p2[1])))
        sy1, sy2 = max(0, upper_top_y - 11), max(1, upper_top_y - 4)
        sx1, sx2 = max(0, upper_mid_x - 8), min(W, upper_mid_x + 8)
        patch = out[sy1:sy2, sx1:sx2]
        if patch.size > 0:
            # Slightly warmer/shaded lid tone (0.94x) like cel-shaded animation
            lid_color = tuple(int(np.clip(c * 0.94, 0, 255)) for c in np.median(patch.reshape(-1, 3), axis=0))
        else:
            lid_color = (165, 205, 240)

        # Interpolate moving upper-lid edge points down toward lower-lid points
        # Slight upward expand on top boundary so the original black upper lash line gets cleanly covered
        top1 = p1 + np.array([0.0, -3.5], dtype=np.float32)
        top2 = p2 + np.array([0.0, -3.5], dtype=np.float32)
        bot1 = p5 + np.array([0.0, 2.0], dtype=np.float32)
        bot2 = p4 + np.array([0.0, 2.0], dtype=np.float32)

        cur1 = p1 + (bot1 - p1) * amount
        cur2 = p2 + (bot2 - p2) * amount

        # Polygon covering the closed portion of the eye from upper arch down to cur1/cur2
        lid_poly = np.array([p0, top1, top2, p3, cur2, cur1], dtype=np.int32)
        cv2.fillPoly(out, [lid_poly], lid_color, lineType=cv2.LINE_AA)

        # Crisp semi-toon dark ink lash curve along the descending lid edge
        lash_curve = np.array([p0, cur1, cur2, p3], dtype=np.int32)
        cv2.polylines(out, [lash_curve], False, (34, 28, 30), thickness=2, lineType=cv2.LINE_AA)

    return out


def blink_envelope(frame_idx, blink_centers):
    """Smooth 7-frame natural blink curve (0 -> 1 -> 0)."""
    best = 0.0
    for c in blink_centers:
        d = abs(frame_idx - c)
        if d <= 3.5:
            val = math.cos((d / 3.5) * (math.pi / 2.0)) ** 1.6
            if val > best:
                best = val
    return best


def transform_box(box, M):
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float32)
    tx = corners @ M.T
    nx1 = max(0, int(round(float(np.min(tx[:, 0])))))
    ny1 = max(0, int(round(float(np.min(tx[:, 1])))))
    nx2 = min(SIZE, int(round(float(np.max(tx[:, 0])))))
    ny2 = min(SIZE, int(round(float(np.max(tx[:, 1])))))
    return [nx1, ny1, nx2, ny2]


def main():
    ap = argparse.ArgumentParser(description="Build living semi-toon base video + face tracking JSON.")
    ap.add_argument("--image", default=DEFAULT_IMG, help="Input 512x512 semi-toon portrait PNG")
    ap.add_argument("--out-video", default=DEFAULT_VID, help="Output living base MP4")
    ap.add_argument("--out-data", default=DEFAULT_DATA, help="Output face tracking JSON")
    ap.add_argument("--seconds", type=float, default=10.0, help="Loop duration in seconds (default: 10.0)")
    args = ap.parse_args()

    if not os.path.isfile(args.image):
        print(f"[!] Portrait not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError(f"Failed to read {args.image}")
    if img.shape[0] != SIZE or img.shape[1] != SIZE:
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)

    base_box, eyes = detect_face_and_eyes(img)
    print(f"[+] Detected face box: {base_box} | Eye landmarks: {'YES (68-pt dlib)' if eyes else 'NO'}")

    total_frames = int(round(args.seconds * FPS))
    # Place natural blinks spaced every ~3.2s (avoiding loop boundary)
    blink_centers = [int(round(t * FPS)) for t in np.arange(1.8, args.seconds - 0.8, 3.2)]
    print(f"[+] Rendering {total_frames} frames ({args.seconds:.1f}s @ {FPS}fps) with blinks at frames {blink_centers}...")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{SIZE}x{SIZE}", "-pix_fmt", "bgr24", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        args.out_video,
    ]
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    face_boxes = []
    # Pivot near lower neck so subtle tilt looks like natural head movement
    pivot = (SIZE * 0.5, SIZE * 0.86)

    for i in range(total_frames):
        phase = (2.0 * math.pi * i) / total_frames  # exact seamless loop!

        # 1. Apply eye blink on base frame before affine sway
        b_amt = blink_envelope(i, blink_centers)
        fr = apply_eye_blink(img, eyes, b_amt)

        # 2. Gentle organic head sway + breathing (overscan 1.035 so borders never clip)
        angle_deg = 1.05 * math.sin(phase) + 0.35 * math.sin(2.0 * phase)
        scale = 1.035 + 0.008 * math.sin(2.0 * phase)
        dx = 2.6 * math.sin(phase + 0.4)
        dy = 2.2 * math.sin(2.0 * phase)

        M = cv2.getRotationMatrix2D(pivot, angle_deg, scale)
        M[0, 2] += dx
        M[1, 2] += dy

        warped = cv2.warpAffine(
            fr, M, (SIZE, SIZE),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pipe.stdin.write(warped.tobytes())
        face_boxes.append(transform_box(base_box, M))

    pipe.stdin.close()
    pipe.wait()

    data = {
        "source_video": os.path.basename(args.image),
        "cropped_video": os.path.basename(args.out_video),
        "width": SIZE,
        "height": SIZE,
        "fps": FPS,
        "frame_count": total_frames,
        "face_boxes": face_boxes,
    }
    with open(args.out_data, "w", encoding="utf-8") as f:
        json.dump(data, f)

    print(f"[✅] Saved living semi-toon video -> {args.out_video}")
    print(f"[✅] Saved face tracking data     -> {args.out_data}")


if __name__ == "__main__":
    main()
