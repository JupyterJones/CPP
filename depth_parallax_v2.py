#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
depth_parallax_v2.py - 2.5D Depth Parallax + Live Effects + Subtle Digital Glitch Engine
========================================================================================
v2 Upgrades (v1 archived to ./versions/depth_parallax_v1.py):
  - Added grounded cyber-noir '--fx glitch' (depth-aware micro-tear bands, faint
    drifting display scanlines, subtle 2px chromatic whisper, and tiny telemetry motes).
  - Added '--fx dust_glitch' (warm floating dust motes + occasional quiet glitch pulse).
Turns any crisp FLUX.2 painting or comic cover into a buttery 30fps HD cinematic
3D-camera video using Depth-Anything-V2-Small ONNX (~1s depth map on CPU):

  - True 2.5D depth parallax: foreground characters separate cleanly from midground
    and background as the virtual 3D camera dollies, arcs, or floats.
  - Depth-occluded 3D atmospheric particles (dust, rain, snow, embers): particles
    pass BEHIND foreground characters and IN FRONT of the background!
  - Soft pulsing volumetric glow on bright light sources (headlamps, lanterns, magic).
  - Optional --save-depth to inspect the grayscale X-ray depth map.

Usage:
  ./depth_parallax_v1.py input.png -o output.mp4
  ./depth_parallax_v1.py raw_cover.png -o parallax_cover.mp4 --motion arc --fx dust --duration 6
  ./depth_parallax_v1.py noir_panel.png -o noir_rain.mp4 --motion dolly --fx rain --duration 5
"""

import argparse
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_LOCAL_DEPTH = os.path.join(BASE_DIR, "models", "onnx_depth", "depth_anything_v2_small.onnx")
DEFAULT_MODEL = os.environ.get(
    "DEPTH_MODEL",
    _LOCAL_DEPTH if os.path.isfile(_LOCAL_DEPTH) else "/media/jack/9930-14E1/huggingface_cache/onnx_depth/depth_anything_v2_small.onnx",
)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def compute_depth_map(bgr, model_path):
    """Run Depth-Anything-V2-Small ONNX on CPU -> normalized float32 depth map [0=far, 1=near]."""
    t0 = time.time()
    H, W = bgr.shape[:2]
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    inp_name = inp.name

    # Depth-Anything-V2 ViT-S expects 518x518 RGB ImageNet-normalized NCHW
    size = 518
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    norm = (resized - MEAN) / STD
    tensor = norm.transpose(2, 0, 1)[None, ...].astype(np.float32)

    out = sess.run(None, {inp_name: tensor})[0]
    depth = np.squeeze(out).astype(np.float32)

    # Robust 2nd-98th percentile normalization so outliers don't flatten depth contrast
    d_lo, d_hi = np.percentile(depth, [2, 98])
    depth = np.clip((depth - d_lo) / max(1e-5, d_hi - d_lo), 0.0, 1.0)
    depth_full = cv2.resize(depth, (W, H), interpolation=cv2.INTER_CUBIC)

    # Edge-preserving bilateral smooth + gentle Gaussian feather so foreground edges don't tear
    depth_u8 = np.round(depth_full * 255.0).astype(np.uint8)
    depth_bi = cv2.bilateralFilter(depth_u8, d=13, sigmaColor=30, sigmaSpace=20).astype(np.float32) / 255.0
    depth_smooth = cv2.GaussianBlur(depth_bi, (0, 0), sigmaX=4.5)
    # Enhance mid-to-foreground depth contrast so 3D separation pops cleanly
    depth_smooth = np.clip((depth_smooth - 0.05) / 0.90, 0.0, 1.0) ** 1.12
    print(f"[+] Depth map computed in {time.time() - t0:.2f}s (range {depth_smooth.min():.2f}..{depth_smooth.max():.2f})")
    return depth_smooth, depth_full


def init_particles(fx_mode, W, H, seed=42):
    rng = np.random.default_rng(seed)
    if fx_mode == "dust":
        n = 110
        return {
            "x": rng.uniform(0, W, n),
            "y": rng.uniform(0, H, n),
            "z": rng.uniform(0.15, 1.0, n),  # 0=far, 1=near
            "vx": rng.uniform(-10.0, 14.0, n),
            "vy": rng.uniform(-16.0, -4.0, n),  # gentle upward float
            "r": rng.uniform(1.2, 3.6, n),
            "alpha": rng.uniform(0.28, 0.85, n),
            "phase": rng.uniform(0, 2 * math.pi, n),
        }
    elif fx_mode == "embers":
        n = 85
        return {
            "x": rng.uniform(0, W, n),
            "y": rng.uniform(0, H, n),
            "z": rng.uniform(0.2, 1.0, n),
            "vx": rng.uniform(-18.0, 22.0, n),
            "vy": rng.uniform(-55.0, -22.0, n),
            "r": rng.uniform(1.5, 4.0, n),
            "alpha": rng.uniform(0.45, 0.95, n),
            "phase": rng.uniform(0, 2 * math.pi, n),
        }
    elif fx_mode == "snow":
        n = 140
        return {
            "x": rng.uniform(0, W, n),
            "y": rng.uniform(0, H, n),
            "z": rng.uniform(0.15, 1.0, n),
            "vx": rng.uniform(-18.0, 18.0, n),
            "vy": rng.uniform(32.0, 78.0, n),
            "r": rng.uniform(1.5, 4.2, n),
            "alpha": rng.uniform(0.35, 0.88, n),
            "phase": rng.uniform(0, 2 * math.pi, n),
        }
    elif fx_mode == "rain":
        n = 180
        return {
            "x": rng.uniform(0, W, n),
            "y": rng.uniform(0, H, n),
            "z": rng.uniform(0.2, 1.0, n),
            "vx": rng.uniform(-45.0, -25.0, n),
            "vy": rng.uniform(420.0, 680.0, n),
            "r": rng.uniform(1.0, 2.0, n),
            "alpha": rng.uniform(0.22, 0.58, n),
            "phase": rng.uniform(0, 2 * math.pi, n),
        }
    elif fx_mode == "dust_glitch":
        n = 95
        return {
            "x": rng.uniform(0, W, n),
            "y": rng.uniform(0, H, n),
            "z": rng.uniform(0.15, 1.0, n),
            "vx": rng.uniform(-10.0, 14.0, n),
            "vy": rng.uniform(-15.0, -3.0, n),
            "r": rng.uniform(1.2, 3.2, n),
            "alpha": rng.uniform(0.26, 0.78, n),
            "phase": rng.uniform(0, 2 * math.pi, n),
        }
    elif fx_mode == "glitch":
        n = 55
        return {
            "x": rng.uniform(0, W, n),
            "y": rng.uniform(0, H, n),
            "z": rng.uniform(0.10, 0.85, n),
            "vx": rng.uniform(-6.0, 6.0, n),
            "vy": rng.uniform(-18.0, -4.0, n),
            "r": rng.uniform(1.0, 2.2, n),
            "alpha": rng.uniform(0.20, 0.60, n),
            "phase": rng.uniform(0, 2 * math.pi, n),
        }
    return None


def apply_subtle_glitch(frame_bgr, depth_warped, t_sec, seed=42, intensity=1.0):
    """
    Grounded modern-noir digital glitch FX (no neon rainbow vomit):
      - Faint drifting monitor scanlines across dark background areas.
      - Periodic crisp 0.18s micro-tear bursts shifting narrow horizontal strips
        behind foreground characters (depth < 0.76) + brief 2px chromatic edge whisper.
    """
    H, W = frame_bgr.shape[:2]
    out = frame_bgr.astype(np.float32)

    # 1. Very faint drifting scanlines (stronger in background than foreground faces)
    bg_mask = np.clip((0.82 - depth_warped) / 0.45, 0.15, 1.0)[..., None]
    scan_y = (np.arange(H, dtype=np.float32) + t_sec * 18.0) % 4.0
    scan_dim = np.where(scan_y < 1.0, 0.945, 1.0).astype(np.float32).reshape(H, 1, 1)
    out = out * (1.0 - (1.0 - scan_dim) * bg_mask * min(1.2, intensity))

    # 2. Periodic quiet glitch bursts (~every 1.65s lasting ~0.18s)
    cycle = t_sec % 1.65
    in_burst = (0.40 <= cycle <= 0.58) or (1.28 <= cycle <= 1.37)
    if in_burst:
        tick = int(round(t_sec * 15.0)) + int(seed) * 31
        rng = np.random.default_rng(tick)
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        glitched = out_u8.copy()

        # 3-6 narrow horizontal tear bands shifted 5..15px
        num_strips = int(rng.integers(3, 7))
        for _ in range(num_strips):
            y0 = int(rng.integers(0, max(1, H - 18)))
            sh = int(rng.integers(3, max(5, int(H * 0.025))))
            y1 = min(H, y0 + sh)
            dx = int(rng.integers(-14, 15))
            if dx == 0:
                dx = 7
            strip = np.roll(out_u8[y0:y1], dx, axis=1)
            # Subtle brightness jitter on the torn strip
            strip = np.clip(strip.astype(np.float32) * float(rng.uniform(0.92, 1.12)), 0, 255).astype(np.uint8)
            glitched[y0:y1] = strip

        # Subtle 2px chromatic split on the glitch pulse
        shift_c = 2 if intensity >= 0.7 else 1
        glitched[:, :, 2] = np.roll(glitched[:, :, 2], shift_c, axis=1)
        glitched[:, :, 0] = np.roll(glitched[:, :, 0], -shift_c, axis=1)

        # Blend mainly into midground/background so foreground character faces stay crisp!
        blend = np.clip((0.78 - depth_warped) / 0.32, 0.08, 0.85)[..., None] * min(1.0, intensity)
        out = out * (1.0 - blend) + glitched.astype(np.float32) * blend

    return np.clip(out, 0, 255).astype(np.uint8)


def apply_highlight_bloom(frame_bgr, t_sec, strength=0.35):
    """Add a gentle breathing golden glow to bright light sources (headlamps, lanterns, magic)."""
    if strength <= 0.0:
        return frame_bgr
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = np.clip((gray - 212.0) / 43.0, 0.0, 1.0) ** 1.8
    if float(mask.max()) < 0.05:
        return frame_bgr
    bright = frame_bgr.astype(np.float32) * mask[..., None]
    glow_tight = cv2.GaussianBlur(bright, (0, 0), sigmaX=14)
    glow_wide = cv2.GaussianBlur(bright, (0, 0), sigmaX=38)
    # Warm gentle flicker/pulse
    pulse = 1.0 + 0.16 * math.sin(t_sec * 3.1) + 0.08 * math.sin(t_sec * 7.3)
    glow = (glow_tight * 0.65 + glow_wide * 0.85) * (strength * pulse)
    # Subtle warm amber tint on bloom
    glow[:, :, 0] *= 0.82
    glow[:, :, 1] *= 0.96
    glow[:, :, 2] *= 1.08
    return np.clip(frame_bgr.astype(np.float32) + glow, 0, 255).astype(np.uint8)


def render_particles(frame_bgr, depth_warped, particles, fx_mode, t_sec, cam_x, cam_y):
    """Draw depth-occluded 3D particles that parallax with the virtual camera."""
    if particles is None:
        return frame_bgr
    H, W = frame_bgr.shape[:2]
    layer = np.zeros((H, W, 3), dtype=np.float32)

    n = len(particles["x"])
    for k in range(n):
        z = float(particles["z"][k])  # 0=far, 1=near
        speed_scale = 0.45 + 0.85 * z
        px = (particles["x"][k] + particles["vx"][k] * t_sec * speed_scale - cam_x * (z - 0.42) * 1.1) % W
        py = (particles["y"][k] + particles["vy"][k] * t_sec * speed_scale - cam_y * (z - 0.42) * 1.1) % H
        if fx_mode in ("dust", "dust_glitch", "snow", "embers"):
            px = (px + math.sin(t_sec * 1.7 + particles["phase"][k]) * (8.0 * z)) % W

        ix, iy = int(px), int(py)
        if not (0 <= ix < W and 0 <= iy < H):
            continue

        # Depth occlusion: only draw particle if it is IN FRONT of (or near) the scene surface at (ix, iy)
        scene_d = float(depth_warped[iy, ix])
        if z + 0.04 < scene_d:
            continue

        twinkle = 0.65 + 0.35 * math.sin(t_sec * 2.8 + particles["phase"][k])
        a = float(particles["alpha"][k]) * twinkle * (0.45 + 0.55 * z)
        rad = max(1, int(round(particles["r"][k] * (0.55 + 0.65 * z))))

        if fx_mode in ("dust", "dust_glitch"):
            # Warm sunlit / headlamp golden dust mote (BGR)
            col = (155 * a, 225 * a, 255 * a)
            cv2.circle(layer, (ix, iy), rad, col, -1, lineType=cv2.LINE_AA)
            if rad >= 2:
                cv2.circle(layer, (ix, iy), rad + 2, (col[0] * 0.3, col[1] * 0.3, col[2] * 0.3), -1, lineType=cv2.LINE_AA)
        elif fx_mode == "glitch":
            # Tiny subtle amber/ice-white telemetry pixel ticks
            col = (210 * a, 200 * a, 165 * a) if (k % 2 == 0) else (130 * a, 195 * a, 235 * a)
            w_tick = max(2, rad * 3)
            cv2.line(layer, (ix, iy), (min(W - 1, ix + w_tick), iy), col, 1, lineType=cv2.LINE_AA)
        elif fx_mode == "embers":
            col = (55 * a, 145 * a, 255 * a)
            cv2.circle(layer, (ix, iy), rad, col, -1, lineType=cv2.LINE_AA)
            cv2.circle(layer, (ix, iy), rad + 2, (20 * a, 65 * a, 130 * a), -1, lineType=cv2.LINE_AA)
        elif fx_mode == "snow":
            col = (245 * a, 240 * a, 235 * a)
            cv2.circle(layer, (ix, iy), rad, col, -1, lineType=cv2.LINE_AA)
        elif fx_mode == "rain":
            col = (225 * a, 210 * a, 195 * a)
            dx = int(round(particles["vx"][k] * 0.025 * speed_scale))
            dy = int(round(particles["vy"][k] * 0.025 * speed_scale))
            cv2.line(layer, (ix, iy), (ix + dx, iy + dy), col, 1, lineType=cv2.LINE_AA)

    return np.clip(frame_bgr.astype(np.float32) + layer, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="2.5D Depth Parallax + Live Atmospheric Effects Video Maker.")
    ap.add_argument("image", help="Input painting / comic cover PNG or JPG")
    ap.add_argument("-o", "--out", default=None, help="Output MP4 path")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Depth-Anything-V2-Small ONNX")
    ap.add_argument("--motion", choices=["arc", "dolly", "breathe"], default="arc", help="3D camera trajectory")
    ap.add_argument("--fx", choices=["dust", "embers", "rain", "snow", "glitch", "dust_glitch", "none"], default="dust", help="Depth-occluded 3D particles / live FX")
    ap.add_argument("--glow", type=float, default=0.38, help="Volumetric highlight glow strength (0 to disable)")
    ap.add_argument("--strength", type=float, default=1.0, help="Parallax depth amplitude multiplier (default: 1.0)")
    ap.add_argument("--duration", type=float, default=6.0, help="Video duration in seconds (default: 6.0)")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    ap.add_argument("--width", type=int, default=720, help="Output width (default: 720, height auto-preserves aspect)")
    ap.add_argument("--audio", default=None, help="Optional MP3/WAV audio track to mux")
    ap.add_argument("--save-depth", default=None, help="Optional path to save visual depth map PNG")
    args = ap.parse_args()

    if not os.path.isfile(args.image):
        print(f"[!] Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.model):
        print(f"[!] Depth ONNX model not found: {args.model}", file=sys.stderr)
        sys.exit(1)

    t0 = time.time()
    src = cv2.imread(args.image)
    sh, sw = src.shape[:2]
    W = args.width - (args.width % 2)
    H = int(round(W * (sh / float(sw))))
    H = H - (H % 2)

    img = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4)
    depth_smooth, depth_raw = compute_depth_map(img, args.model)

    if args.save_depth:
        d_vis = cv2.applyColorMap(np.round(depth_raw * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(args.save_depth, d_vis)
        print(f"[+] Saved visual depth map -> {args.save_depth}")

    out_path = args.out or (os.path.splitext(args.image)[0] + "_parallax.mp4")
    total_frames = int(round(args.duration * args.fps))
    print(f"[+] Rendering {W}x{H} @ {args.fps}fps ({total_frames} frames) | motion={args.motion} | fx={args.fx}...")

    # Base coordinate grids
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    nx = (xx - cx) / float(W)
    ny = (yy - cy) / float(H)

    # Bold unmistakable 3D parallax shift (scaled cleanly with generous overscan to keep edges spotless)
    max_shift_x = W * 0.068 * args.strength
    max_shift_y = H * 0.036 * args.strength
    base_overscan = 1.13  # hides borders cleanly during bold 3D parallax sway

    particles = init_particles(args.fx, W, H, seed=42)

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(args.fps), "-i", "-",
    ]
    if args.audio and os.path.isfile(args.audio):
        ffmpeg_cmd += ["-i", args.audio, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    ffmpeg_cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    for i in range(total_frames):
        u = i / float(max(1, total_frames - 1))  # 0.0 -> 1.0
        t_sec = i / float(args.fps)
        # Smooth S-curve ease
        ease = 0.5 - 0.5 * math.cos(math.pi * u)

        if args.motion == "arc":
            # Bold cinematic left-to-right 3D arc + clear foreground push-in
            cam_x = math.sin((u - 0.5) * math.pi) * max_shift_x
            cam_y = -math.sin(u * math.pi) * (max_shift_y * 0.72)
            dolly = 0.105 * ease
        elif args.motion == "dolly":
            # Dramatic 3D push-in (foreground expands noticeably faster than background)
            cam_x = math.sin(u * math.pi) * (max_shift_x * 0.45)
            cam_y = -0.45 * max_shift_y * ease
            dolly = 0.155 * ease
        else:  # breathe
            # Deep unmistakable 3D figure-8 float
            ph = 2.0 * math.pi * u
            cam_x = math.sin(ph) * (max_shift_x * 0.95)
            cam_y = math.sin(2.0 * ph) * (max_shift_y * 0.75)
            dolly = 0.065 * (0.5 - 0.5 * math.cos(ph))

        # 3D perspective zoom: foreground scales much faster than distant background
        zoom_map = base_overscan + dolly * (0.30 + 1.25 * depth_smooth)
        map_x = cx + (nx * W) / zoom_map - cam_x * (depth_smooth - 0.42)
        map_y = cy + (ny * H) / zoom_map - cam_y * (depth_smooth - 0.42)

        warped = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
        depth_w = cv2.remap(depth_smooth, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        if args.glow > 0.0:
            warped = apply_highlight_bloom(warped, t_sec, strength=args.glow)
        if particles is not None:
            warped = render_particles(warped, depth_w, particles, args.fx, t_sec, cam_x, cam_y)
        if args.fx in ("glitch", "dust_glitch"):
            warped = apply_subtle_glitch(warped, depth_w, t_sec, seed=42, intensity=1.0 if args.fx == "glitch" else 0.55)

        pipe.stdin.write(warped.tobytes())

    pipe.stdin.close()
    pipe.wait()
    print(f"[✅] Done in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
