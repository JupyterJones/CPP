#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
clone_jack_speak.py - Synthesize any text using Jack's cloned voice via F5-TTS.

Usage:
    ./clone_jack_speak.py "Hello, this is my cloned voice speaking!"
    ./clone_jack_speak.py --text-file script.txt --output my_cloned_speech.mp3

Features:
    - Uses your recorded jack_voice_reference.wav as the voice blueprint.
    - Zero-shot flow matching TTS (F5-TTS).
    - Plays audio directly through speakers and saves MP3.
"""

import sys
import os
import argparse
import subprocess
import soundfile as sf

# Ensure HF_HOME points to external drive huggingface cache
os.environ["HF_HOME"] = "/media/jack/9930-14E1/huggingface_cache"

try:
    import sounddevice as sd
    from pydub import AudioSegment
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REF_AUDIO = os.path.join(BASE_DIR, "jack_voice_reference.wav")
DEFAULT_REF_TEXT = (
    "Hello, this is my voice reference recording. The quick brown fox jumps over "
    "the lazy dog. I am creating a clean audio sample to capture my natural tone, "
    "pitch and cadence of voice"
)
F5_CLI = "/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/f5-tts_infer-cli"

def clone_speak(text, ref_audio=DEFAULT_REF_AUDIO, ref_text=DEFAULT_REF_TEXT, output_file=None, play=True):
    if not os.path.exists(ref_audio):
        print(f"[!] Error: Reference audio not found at {ref_audio}")
        print("    Please run ./record_reference_voice.py first!")
        return None

    out_wav = os.path.join(BASE_DIR, "temp_clone_gen.wav")
    final_output = output_file or os.path.join(BASE_DIR, "jack_cloned_voice.mp3")

    print("\n" + "="*58)
    print("        Synthesizing Speech with Jack's Cloned Voice")
    print("="*58)
    print(f"[*] Reference audio: {ref_audio}")
    print(f"[*] Target text: \"{text}\"")
    print("[*] Generating speech with F5-TTS (this takes ~10-20s on CPU)...")

    cmd = [
        F5_CLI,
        "-r", ref_audio,
        "-s", ref_text,
        "-t", text,
        "-w", os.path.basename(out_wav),
        "-o", os.path.dirname(out_wav),
        "--remove_silence"
    ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[!] F5-TTS generation failed: {e}")
        return None

    if not os.path.exists(out_wav):
        print("[!] Error: Generated WAV not found.")
        return None

    # Convert to MP3
    try:
        seg = AudioSegment.from_wav(out_wav)
        seg.export(final_output, format="mp3", bitrate="192k")
        if os.path.exists(out_wav):
            os.remove(out_wav)
        print(f"[✅] Cloned voice MP3 saved to: {final_output}")
    except Exception as e:
        print(f"[!] MP3 conversion notice: {e}. Keeping WAV.")
        final_output = out_wav

    # Playback through speakers
    if play:
        try:
            print("[🔊] Playing your cloned voice through speakers...")
            data, fs = sf.read(final_output)
            sd.play(data, fs)
            sd.wait()
        except Exception as e:
            print(f"[!] Playback notice: {e}")

    return final_output

def main():
    parser = argparse.ArgumentParser(description="Speak using Jack's Cloned Voice")
    parser.add_argument("text", nargs="?", default="Hello! This is my cloned AI voice speaking. Everything is set up and working perfectly.", help="Text to speak in cloned voice")
    parser.add_argument("--ref-audio", default=DEFAULT_REF_AUDIO, help="Reference audio file")
    parser.add_argument("--ref-text", default=DEFAULT_REF_TEXT, help="Reference text spoken in reference audio")
    parser.add_argument("-o", "--output", default=None, help="Output MP3 filename")
    parser.add_argument("--no-play", action="store_true", help="Don't play audio after generation")

    args = parser.parse_args()

    clone_speak(
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        output_file=args.output,
        play=not args.no_play
    )

if __name__ == "__main__":
    main()
