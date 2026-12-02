#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
generate_scifi_story.py - Synthesize a short sci-fi story in Jack's cloned voice.
"""

import os
import sys
import subprocess
from pydub import AudioSegment
import sounddevice as sd
import soundfile as sf

BASE_DIR = "/home/jack/Desktop/CPP"
REF_AUDIO = os.path.join(BASE_DIR, "jack_ref_short.wav")
REF_TEXT = "Hello, this is my voice reference recording."
OUT_WAV = os.path.join(BASE_DIR, "jack_scifi_story.wav")
OUT_MP3 = os.path.join(BASE_DIR, "jack_scifi_story.mp3")

STORY_TEXT = (
    "The signal was coming from the dark side of Ganymede, pulsing in a steady, deliberate rhythm. "
    "When our survey drone broke through the ice shelf, it revealed not a natural cave, but an ancient beacon glowing in the subterranean ocean. "
    "It had been waiting for us for ten thousand years."
)

os.environ["HF_HOME"] = "/home/jack/.cache/huggingface"

F5_CLI = "/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/f5-tts_infer-cli"

def main():
    print("=" * 60)
    print("   Generating Sci-Fi Story in Jack's Cloned Voice")
    print("=" * 60)
    print(f"\nStory:\n\"{STORY_TEXT}\"\n")
    print("[*] Using optimized 4.4s reference clip + fast 10-step ODE...")
    print("[*] Synthesizing speech...")

    cmd = [
        F5_CLI,
        "-r", REF_AUDIO,
        "-s", REF_TEXT,
        "-t", STORY_TEXT,
        "-w", os.path.basename(OUT_WAV),
        "-o", BASE_DIR,
        "--nfe_step", "10",
        "--remove_silence"
    ]

    subprocess.run(cmd, check=True)

    if not os.path.exists(OUT_WAV):
        print("[!] Error: Generated WAV not found.")
        sys.exit(1)

    print("[*] Converting to high-quality MP3...")
    seg = AudioSegment.from_wav(OUT_WAV)
    seg.export(OUT_MP3, format="mp3", bitrate="192k")
    if os.path.exists(OUT_WAV):
        os.remove(OUT_WAV)

    duration = len(seg) / 1000.0
    print(f"\n[✅] Story audio generated successfully ({duration:.1f}s)!")
    print(f"[🎧] Saved to: {OUT_MP3}")

    print("\n[🔊] Playing story through your speakers now...")
    data, fs = sf.read(OUT_MP3)
    sd.play(data, fs)
    sd.wait()
    print("[+] Playback finished!")

if __name__ == "__main__":
    main()
