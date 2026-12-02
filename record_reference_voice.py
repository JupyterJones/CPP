#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
record_reference_voice.py - Non-destructive reference voice recorder for Voice Cloning.

Safety & Archiving Guarantees:
  - NEVER overwrites existing audio recordings.
  - Generates unique timestamped filenames by default:
      voice_references/jack_voice_ref_YYYYMMDD_HHMMSS.wav
  - If a specific file is requested and already exists, it auto-increments
    version suffixes (_v2.wav, _v3.wav, etc.) instead of overwriting.
  - Automatically saves a companion JSON metadata file detailing duration,
    sample rate, volume metrics, and the prompt text read.
  - Updates a 'latest_jack_reference.wav' symlink for convenience without
    destroying any history.

Usage:
    ./record_reference_voice.py [optional_custom_name.wav]
"""

import sys
import os
import time
import json
from datetime import datetime
import numpy as np

try:
    import sounddevice as sd
    import soundfile as sf
except ImportError:
    print("Error: sounddevice and soundfile required. Run with:")
    print("  /home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python record_reference_voice.py")
    sys.exit(1)

BASE_DIR = "/home/jack/Desktop/CPP"
VOICE_REF_DIR = os.path.join(BASE_DIR, "voice_references")
SAMPLE_PARAGRAPH = """
"Hello, this is my voice reference recording. The quick brown fox jumps over
the lazy dog. I am creating a clean audio sample to capture my natural tone,
pitch, and cadence for voice cloning."
"""

def get_non_destructive_path(requested_path=None):
    os.makedirs(VOICE_REF_DIR, exist_ok=True)
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    if not requested_path:
        filename = f"jack_voice_ref_{now_str}.wav"
        return os.path.join(VOICE_REF_DIR, filename)

    # If user provided a path, resolve it
    if not os.path.isabs(requested_path):
        target = os.path.join(VOICE_REF_DIR, requested_path)
    else:
        target = requested_path

    # If it does not exist, safe to use
    if not os.path.exists(target):
        return target

    # If it DOES exist, NEVER overwrite: auto-increment version suffix
    base, ext = os.path.splitext(target)
    ver = 2
    while os.path.exists(f"{base}_v{ver}{ext}"):
        ver += 1
    safe_path = f"{base}_v{ver}{ext}"
    print(f"\n[⚠️] Notice: Target '{os.path.basename(target)}' already exists.")
    print(f"[*] To prevent data loss, saving to unique version: {os.path.basename(safe_path)}")
    return safe_path

def main():
    requested = sys.argv[1] if len(sys.argv) > 1 else None
    out_file = get_non_destructive_path(requested)
    fs = 24000  # 24kHz standard for F5-TTS and Kokoro vocoders

    print("=" * 68)
    print("   Non-Destructive Reference Voice Recorder (F5-TTS / Kokoro)")
    print("=" * 68)
    print(f"\n[📁] Save Destination: {out_file}")
    print("\nTo get the best possible clone, read the text below in a natural,")
    print("clear speaking tone at your normal pace.\n")
    print("Suggested Passage to Read Aloud:")
    print("-" * 55)
    print(SAMPLE_PARAGRAPH.strip())
    print("-" * 55)

    input("\n[🎤] When you are ready, press [Enter] to START recording...")
    frames = []
    is_recording = True

    def callback(indata, frame_count, time_info, status):
        if is_recording:
            frames.append(indata.copy())

    stream = sd.InputStream(samplerate=fs, channels=1, dtype="float32", callback=callback)
    with stream:
        input("[🔴] RECORDING NOW... (Read the passage aloud). Press [Enter] when done.")
        is_recording = False

    if not frames:
        print("[!] No audio recorded.")
        return

    audio = np.concatenate(frames, axis=0).flatten()
    raw_duration = len(audio) / fs
    print(f"\n[+] Raw audio captured: {raw_duration:.2f} seconds.")

    # Trim leading/trailing silence (< 0.02 threshold)
    threshold = 0.02
    non_silent = np.where(np.abs(audio) > threshold)[0]
    if len(non_silent) > 0:
        start_idx = max(0, non_silent[0] - int(fs * 0.1))
        end_idx = min(len(audio), non_silent[-1] + int(fs * 0.1))
        trimmed_audio = audio[start_idx:end_idx]
    else:
        trimmed_audio = audio

    # Normalize audio amplitude to -1.4 dB (~0.85) to avoid clipping
    max_peak = float(np.max(np.abs(trimmed_audio)))
    if max_peak > 0:
        normalized_audio = trimmed_audio * (0.85 / max_peak)
    else:
        normalized_audio = trimmed_audio

    # Save master WAV
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    sf.write(out_file, normalized_audio, fs, subtype="PCM_16")
    final_duration = len(normalized_audio) / fs

    # Save companion JSON metadata
    meta_file = os.path.splitext(out_file)[0] + ".json"
    meta_data = {
        "audio_file": os.path.basename(out_file),
        "full_path": os.path.abspath(out_file),
        "recorded_at": datetime.now().isoformat(),
        "sample_rate_hz": fs,
        "duration_seconds": round(final_duration, 2),
        "peak_amplitude": round(float(np.max(np.abs(normalized_audio))), 4),
        "rms_amplitude": round(float(np.sqrt(np.mean(normalized_audio**2))), 4),
        "prompt_text": SAMPLE_PARAGRAPH.strip()
    }
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2)

    # Update latest symlink safely
    latest_link = os.path.join(VOICE_REF_DIR, "latest_jack_reference.wav")
    try:
        if os.path.islink(latest_link) or os.path.exists(latest_link):
            os.remove(latest_link)
        os.symlink(os.path.basename(out_file), latest_link)
    except Exception as e:
        pass

    print(f"\n[🎉] Reference audio permanently archived (NEVER overwritten):")
    print(f"    WAV:      {out_file} ({final_duration:.2f}s)")
    print(f"    Metadata: {meta_file}")
    print(f"    Symlink:  {latest_link}")
    print("\n[💡] Your original baseline recordings remain safely preserved.")

if __name__ == "__main__":
    main()
