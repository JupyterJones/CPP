#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
make_jack_circle_video.py - Create a 250x250 lightly feathered circular talking-head video
of Jack directly from any text string or text file.

Usage:
    ./make_jack_circle_video.py "Today we are making a comic book video!"
    ./make_jack_circle_video.py "Hello everyone!" -o intro.mp4
    ./make_jack_circle_video.py --file script.txt -o episode1_intro.mp4
    ./make_jack_circle_video.py "Sharp HD lips!" --gfpgan
"""

import os
import sys
import glob
import argparse
import subprocess
from datetime import datetime
import soundfile as sf

BASE_DIR = "/home/jack/Desktop/CPP"
F5_CLI = "/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/f5-tts_infer-cli"
PYTHON_BIN = "/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python"
REF_AUDIO = os.path.join(BASE_DIR, "jack_ref_short.wav")
REF_TEXT = "Hello, this is my voice reference recording."
RENDER_SCRIPT = os.path.join(BASE_DIR, "render_circle_preview.py")
HF_EXT_CACHE = "/media/jack/9930-14E1/huggingface_cache"

JACK_AF = (
    "highpass=f=80,"
    "equalizer=f=2600:t=q:w=1.2:g=6.5,"
    "highshelf=f=5500:t=q:w=1.0:g=4.5,"
    "acompressor=threshold=-20dB:ratio=3:attack=15:release=120:makeup=2dB,"
    "volume=4.5dB"
)

def find_model(filename):
    hits = glob.glob(os.path.join(HF_EXT_CACHE, "hub", "**", filename), recursive=True)
    for h in hits:
        if os.path.isfile(h) and os.path.getsize(h) > 50_000_000:
            return h
    return None

def safe_output_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    ver = 2
    while os.path.exists(f"{base}_v{ver}{ext}"):
        ver += 1
    return f"{base}_v{ver}{ext}"

def main():
    ap = argparse.ArgumentParser(description="Generate a 250x250 feathered circle talking-head video from text.")
    ap.add_argument("text", nargs="?", help="Text for Jack to speak")
    ap.add_argument("-f", "--file", help="Path to a .txt file to speak")
    ap.add_argument("-o", "--output", default=None, help="Output MP4 filename (default: jack_circle_YYYYMMDD_HHMMSS.mp4)")
    ap.add_argument("--size", type=int, default=250, help="Output video size in pixels (default: 250)")
    ap.add_argument("--feather", type=float, default=4.0, help="Circle edge feather in pixels (default: 4.0)")
    ap.add_argument("--speed", type=float, default=1.08, help="Speech speed (default: 1.08)")
    ap.add_argument("--transparent", action="store_true", help="Output transparent background (.webm VP9 or .mov ProRes 4444)")
    ap.add_argument("--greenscreen", action="store_true", help="Output crisp circle (no feather) on pure #00FF00 chroma green .mp4")
    ap.add_argument("--gfpgan", action="store_true", help="Optional: enable GFPGAN HD sharpening (slow on CPU)")
    args = ap.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = " ".join(line.strip() for line in f if line.strip())
    elif args.text:
        text = args.text.strip()
    else:
        ap.print_help()
        sys.exit(1)

    default_ext = ".webm" if args.transparent else ".mp4"
    if not args.output:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_mp4 = os.path.join(BASE_DIR, f"jack_circle_{stamp}{default_ext}")
    else:
        out_mp4 = args.output if os.path.isabs(args.output) else os.path.join(BASE_DIR, args.output)
        if args.transparent and os.path.splitext(out_mp4)[1].lower() not in (".webm", ".mov"):
            out_mp4 = os.path.splitext(out_mp4)[0] + ".webm"
    out_mp4 = safe_output_path(out_mp4)
    out_mp3 = os.path.splitext(out_mp4)[0] + ".mp3"

    # Prefer wav2lip_gan.onnx automatically once downloaded
    gan_model = find_model("wav2lip_gan.onnx")
    base_model = find_model("wav2lip.onnx")
    wav2lip_model = gan_model or base_model
    if not wav2lip_model:
        print("[!] No Wav2Lip ONNX model found on external cache.")
        sys.exit(1)

    gfp_model = find_model("gfpgan_1.4.onnx") if args.gfpgan else None
    if args.gfpgan and not gfp_model:
        print("[!] gfpgan_1.4.onnx not found; continuing without GFPGAN.")

    print(f"[*] Text: \"{text}\"")
    print(f"[*] Lip-Sync Model: {os.path.basename(wav2lip_model)}" + (f" + {os.path.basename(gfp_model)}" if gfp_model else ""))
    print(f"[*] Output Video: {out_mp4}")

    # 1. Synthesize Jack's cloned voice via F5-TTS
    raw_wav = f"/tmp/jack_tts_{os.getpid()}.wav"
    env = os.environ.copy()
    env["HF_HOME"] = HF_EXT_CACHE
    print("\n[1/3] Synthesizing Jack's cloned voice (F5-TTS)...")
    subprocess.run([
        F5_CLI,
        "-r", REF_AUDIO,
        "-s", REF_TEXT,
        "-t", text,
        "-w", os.path.basename(raw_wav),
        "-o", os.path.dirname(raw_wav),
        "--nfe_step", "10",
        "--speed", str(args.speed),
        "--remove_silence"
    ], check=True, env=env)

    # 2. Apply vocal presence mastering EQ
    print("[2/3] Mastering voice audio...")
    subprocess.run(
        ["ffmpeg", "-y", "-i", raw_wav, "-af", JACK_AF, "-b:a", "192k", out_mp3],
        check=True, stderr=subprocess.DEVNULL
    )
    if os.path.exists(raw_wav):
        os.remove(raw_wav)
    wav_data, sr = sf.read(out_mp3)
    dur = len(wav_data) / sr
    print(f"      Saved {dur:.2f}s audio -> {out_mp3}")

    # 3. Render 250x250 lightly feathered circular lip-sync video
    print("[3/3] Rendering circular lip-sync video...")
    render_cmd = [
        PYTHON_BIN, RENDER_SCRIPT,
        "--audio", out_mp3,
        "--duration", f"{dur:.2f}",
        "--model", wav2lip_model,
        "--circle_size", str(args.size - 4),
        "--canvas_size", str(args.size),
        "--feather", str(args.feather),
        "--out", out_mp4
    ]
    if args.transparent:
        render_cmd += ["--transparent"]
    elif args.greenscreen:
        render_cmd += ["--greenscreen"]
    if gfp_model:
        render_cmd += ["--gfpgan", gfp_model]
    subprocess.run(render_cmd, check=True)

    print(f"\n[✅] Done! Watch it with:\n    mpv {out_mp4}")

if __name__ == "__main__":
    main()
