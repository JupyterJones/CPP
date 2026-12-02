#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
generate_how_it_works_audio.py - Generate authentic multi-speaker dialogue for how_it_works.mp3.
Speakers:
  - Jack: Synthesized with Jack's true F5-TTS cloned voice model (jack_ref_short.wav).
  - Esperanza: Synthesized with Kokoro ONNX (af_heart).
"""

import os
import sys
import re
import time
import subprocess
import soundfile as sf
from pydub import AudioSegment

# Force HF cache to main drive
os.environ["HF_HOME"] = "/home/jack/.cache/huggingface"

BASE_DIR = "/home/jack/Desktop/CPP"
TXT_FILE = os.path.join(BASE_DIR, "how_it_works.txt")
MP3_OUT = os.path.join(BASE_DIR, "how_it_works.mp3")

# Jack Voice Clone Config (F5-TTS)
REF_AUDIO = os.path.join(BASE_DIR, "jack_ref_short.wav")
REF_TEXT = "Hello, this is my voice reference recording."
F5_CLI = "/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/f5-tts_infer-cli"

# Esperanza Voice Config (Kokoro ONNX)
KOKORO_MODEL = "/home/jack/Desktop/Kokoro-TTS-Pause/kokoro-v1.0.onnx"
KOKORO_VOICES = "/home/jack/Desktop/Kokoro-TTS-Pause/voices-v1.0.bin"

def split_into_sentences(text):
    clean = text.replace("*", "").replace("#", "").replace("`", "").strip()
    sentences = re.split(r'(?<=[.!?])\s+', clean)
    return [s.strip() for s in sentences if s.strip()]

def render_jack_turn(idx, total_turns, speech_text):
    wav_out = os.path.join(BASE_DIR, f"temp_dialogue_turn_{idx}.wav")
    mp3_out = os.path.join(BASE_DIR, f"temp_dialogue_turn_{idx}_jack.mp3")

    if os.path.exists(mp3_out) and os.path.getsize(mp3_out) > 5000:
        print(f"[+] [{idx}/{total_turns}] Jack's turn already rendered. Using cached audio...")
        return mp3_out

    print(f"\n" + "-" * 55)
    print(f"[*] [{idx}/{total_turns}] Rendering Jack's Turn using True Neural Voice Clone (F5-TTS)...")
    print(f"\"{speech_text[:70]}...\"")
    print(f"[*] ODE steps: 10 | Speed: 1.08x | Processing on CPU...")
    start_t = time.time()

    cmd = [
        F5_CLI,
        "-r", REF_AUDIO,
        "-s", REF_TEXT,
        "-t", speech_text,
        "-w", os.path.basename(wav_out),
        "-o", BASE_DIR,
        "--nfe_step", "10",
        "--speed", "1.08",
        "--remove_silence"
    ]

    subprocess.run(cmd, check=True)

    if not os.path.exists(wav_out):
        raise RuntimeError(f"F5-TTS failed to produce {wav_out}")

    # Convert to MP3
    seg = AudioSegment.from_wav(wav_out)
    seg.export(mp3_out, format="mp3", bitrate="192k")
    if os.path.exists(wav_out):
        os.remove(wav_out)

    elapsed = time.time() - start_t
    print(f"[✅] [{idx}/{total_turns}] Jack's cloned voice complete! Took {elapsed:.1f}s ({elapsed/60:.1f}m)")
    return mp3_out

def render_esperanza_turn(idx, total_turns, speech_text, tts):
    mp3_out = os.path.join(BASE_DIR, f"temp_dialogue_turn_{idx}_esperanza.mp3")

    if os.path.exists(mp3_out) and os.path.getsize(mp3_out) > 5000:
        print(f"[+] [{idx}/{total_turns}] Esperanza's turn already rendered. Using cached audio...")
        return mp3_out

    sentences = split_into_sentences(speech_text)
    print(f"\n" + "-" * 55)
    print(f"[*] [{idx}/{total_turns}] Rendering Esperanza's Turn (Kokoro af_heart, {len(sentences)} sentences)...")
    start_t = time.time()

    turn_segment = AudioSegment.empty()
    sentence_pause = AudioSegment.silent(duration=150)

    for s_idx, sentence in enumerate(sentences):
        if not sentence:
            continue
        try:
            samples, sr = tts.create(sentence, voice="af_heart", speed=1.00)
            temp_wav = f"/tmp/esp_{idx}_{s_idx}.wav"
            sf.write(temp_wav, samples, sr)
            turn_segment += AudioSegment.from_wav(temp_wav) + sentence_pause
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
        except Exception as e:
            print(f"[!] Warning on sentence '{sentence[:30]}...': {e}")

    turn_segment.export(mp3_out, format="mp3", bitrate="192k")
    elapsed = time.time() - start_t
    print(f"[✅] [{idx}/{total_turns}] Esperanza's turn complete! Took {elapsed:.1f}s")
    return mp3_out

def main():
    print("=" * 65)
    print("   Authentic Voice Dialogue Generator: how_it_works.mp3")
    print("   Speakers:")
    print("     - Jack: F5-TTS Neural Voice Clone (jack_ref_short.wav)")
    print("     - Esperanza: Kokoro ONNX (af_heart)")
    print("=" * 65)

    if not os.path.exists(TXT_FILE):
        print(f"[!] Error: {TXT_FILE} not found.")
        sys.exit(1)

    if not os.path.exists(REF_AUDIO):
        print(f"[!] Error: Reference audio not found at {REF_AUDIO}")
        sys.exit(1)

    with open(TXT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    lines = text.split("\n")
    turns = []
    current_speaker = None
    current_text = []

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("="):
            continue
        if line.startswith("Jack:"):
            if current_speaker and current_text:
                turns.append((current_speaker, " ".join(current_text)))
            current_speaker = "Jack"
            current_text = [line[5:].strip()]
        elif line.startswith("Esperanza:"):
            if current_speaker and current_text:
                turns.append((current_speaker, " ".join(current_text)))
            current_speaker = "Esperanza"
            current_text = [line[10:].strip()]
        else:
            if current_speaker:
                current_text.append(line)

    if current_speaker and current_text:
        turns.append((current_speaker, " ".join(current_text)))

    print(f"[+] Loaded {len(turns)} dialogue turns.")

    # Lazy-load Kokoro for Esperanza
    from kokoro_onnx import Kokoro
    tts_kokoro = Kokoro(KOKORO_MODEL, KOKORO_VOICES)

    turn_files = []
    total_start = time.time()

    for idx, (speaker, speech_text) in enumerate(turns, start=1):
        if speaker == "Jack":
            track = render_jack_turn(idx, len(turns), speech_text)
        else:
            track = render_esperanza_turn(idx, len(turns), speech_text, tts_kokoro)
        turn_files.append(track)

    print("\n" + "=" * 65)
    print("[🎛️] Assembling dialogue master track into how_it_works.mp3...")
    master = AudioSegment.empty()
    dialogue_pause = AudioSegment.silent(duration=550)  # 550ms natural transition between speakers

    target_dBFS = -18.0
    for t_file in turn_files:
        if os.path.exists(t_file):
            seg = AudioSegment.from_mp3(t_file)
            # Level-match each speaker turn to uniform broadcast loudness
            if seg.dBFS != float("-inf"):
                gain_needed = target_dBFS - seg.dBFS
                seg = seg.apply_gain(gain_needed)
            master += seg + dialogue_pause

    # Overwrite the existing how_it_works.mp3 directly
    master.export(MP3_OUT, format="mp3", bitrate="192k")
    total_elapsed = time.time() - total_start
    total_duration = len(master) / 1000.0

    print(f"[🎉] Master dialogue updated successfully!")
    print(f"[📁] Output File: {MP3_OUT}")
    print(f"[⏱️] Total Render Time: {total_elapsed/60:.1f} minutes")
    print(f"[🎧] Audio Duration: {total_duration:.1f} seconds ({total_duration/60:.1f} minutes)")

    # Clean up temporary turn files
    for t_file in turn_files:
        try:
            if os.path.exists(t_file):
                os.remove(t_file)
        except Exception:
            pass

    print("[✅] All temporary turn files cleaned up.")

if __name__ == "__main__":
    main()
