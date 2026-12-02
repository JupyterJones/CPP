#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
render_jack_story.py - Batch render a full 5-paragraph sci-fi story using Jack's true F5-TTS cloned voice.

Features:
    - Renders paragraph-by-paragraph to preserve progress.
    - Uses Jack's voice reference (jack_ref_short.wav).
    - Uses optimized 10-step ODE for maximum CPU speed without loss of quality.
    - Stitches all paragraphs into a master MP3 track with natural pauses.
    - Plays the finished story automatically through speakers.
"""

import os
import sys
import time
import subprocess
import soundfile as sf

# Set cache path to main drive with free space
os.environ["HF_HOME"] = "/home/jack/.cache/huggingface"

try:
    import sounddevice as sd
    from pydub import AudioSegment
except ImportError:
    print("[!] Missing pydub or sounddevice.")

BASE_DIR = "/home/jack/Desktop/CPP"
REF_AUDIO = os.path.join(BASE_DIR, "jack_ref_short.wav")
REF_TEXT = "Hello, this is my voice reference recording."
FINAL_MP3 = os.path.join(BASE_DIR, "jack_real_voice_story.mp3")
F5_CLI = "/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/f5-tts_infer-cli"

PARAGRAPHS = [
    # Paragraph 1
    "The signal was first detected along the fractured ridges of Ganymede’s shadow zone, whispering in low, resonant pulses that defied every known astronomical model. For three months, the listening posts along the Jovian perimeter dismissed it as deep-crust seismic groaning. But tectonic tremors do not modulate in prime numbers, nor do they synchronize with the orbit of Europa.",
    
    # Paragraph 2
    "When our deep-bore survey drone finally pierced through twenty kilometers of black subterranean ice, the optical telemetry went blindingly white. It wasn’t hydrothermal vents or geothermal fissures down there. Resting in the abyssal silence of that pitch-black ocean was a monolithic lattice of crystalline spires, ancient and immaculately preserved.",
    
    # Paragraph 3
    "As the drone drifted closer, the surrounding waters ignited with a faint bioluminescent sapphire glow. The structure wasn’t dormant; it was awake, drawing power from the tidal fury of Jupiter itself, humming with a frequency that rattled the hull of our survey vessel millions of kilometers away.",
    
    # Paragraph 4
    "Then came the transmission. It didn’t broadcast across radio frequencies or laser relays; it etched itself directly into our ship’s quantum memory banks, bypassing every security firewall we had. It wasn’t a threat, and it wasn’t a distress call. It was a single, repeating message: We have been waiting for you to look down.",
    
    # Paragraph 5
    "I stood alone on the observation deck, watching Jupiter’s great red eye turn slowly beneath the ice. In that moment, I realized humanity had never truly been alone in the dark. We had simply been too loud to hear the silence waiting beneath our feet."
]

def render_paragraph(idx, text):
    wav_out = os.path.join(BASE_DIR, f"temp_jack_p{idx}.wav")
    mp3_out = os.path.join(BASE_DIR, f"temp_jack_p{idx}.mp3")

    if os.path.exists(mp3_out) and os.path.getsize(mp3_out) > 5000:
        print(f"[+] Paragraph {idx}/5 already rendered. Skipping...")
        return mp3_out

    print(f"\n" + "-"*50)
    print(f"[*] Rendering Paragraph {idx}/5 in Jack's Voice...")
    print(f"\"{text[:60]}...\"")
    print(f"[*] ODE steps: 10 | CPU flow matching in progress...")
    start_t = time.time()

    cmd = [
        F5_CLI,
        "-r", REF_AUDIO,
        "-s", REF_TEXT,
        "-t", text,
        "-w", os.path.basename(wav_out),
        "-o", BASE_DIR,
        "--nfe_step", "10",
        "--remove_silence"
    ]

    subprocess.run(cmd, check=True)

    if not os.path.exists(wav_out):
        print(f"[!] Error: Failed to render paragraph {idx}")
        return None

    # Convert to MP3
    seg = AudioSegment.from_wav(wav_out)
    seg.export(mp3_out, format="mp3", bitrate="192k")
    if os.path.exists(wav_out):
        os.remove(wav_out)

    elapsed = time.time() - start_t
    print(f"[✅] Paragraph {idx}/5 complete! Took {elapsed:.1f}s (~{elapsed/60:.1f} min)")
    return mp3_out

def main():
    print("=" * 65)
    print("   Master Voice Clone Renderer: The Echo on Ganymede")
    print("   Speaker: Jack (Neural F5-TTS Clone)")
    print("=" * 65)

    if not os.path.exists(REF_AUDIO):
        print(f"[!] Reference audio missing: {REF_AUDIO}")
        sys.exit(1)

    rendered_tracks = []
    total_start = time.time()

    for idx, text in enumerate(PARAGRAPHS, start=1):
        track_path = render_paragraph(idx, text)
        if track_path:
            rendered_tracks.append(track_path)
        else:
            print(f"[!] Warning: Paragraph {idx} failed. Continuing...")

    if not rendered_tracks:
        print("[!] No tracks were rendered.")
        sys.exit(1)

    print("\n" + "="*50)
    print("[🎛️] Assembling full 5-paragraph master MP3...")
    master = AudioSegment.empty()
    pause = AudioSegment.silent(duration=750)  # 750ms natural pause between paragraphs

    for p_file in rendered_tracks:
        if os.path.exists(p_file):
            seg = AudioSegment.from_mp3(p_file)
            master += seg + pause

    master.export(FINAL_MP3, format="mp3", bitrate="192k")
    total_elapsed = time.time() - total_start
    total_duration = len(master) / 1000.0

    print(f"[🎉] Full story in Jack's voice completed!")
    print(f"[⏱️] Total render time: {total_elapsed/60:.1f} minutes")
    print(f"[🎧] Audio duration: {total_duration:.1f} seconds")
    print(f"[📁] Saved to: {FINAL_MP3}")

    # Clean up temp paragraph files
    for p_file in rendered_tracks:
        try:
            if os.path.exists(p_file):
                os.remove(p_file)
        except Exception:
            pass

    # Play through speakers
    print("\n[🔊] Playing full story through your speakers now...")
    try:
        data, fs = sf.read(FINAL_MP3)
        sd.play(data, fs)
        sd.wait()
        print("[+] Playback complete!")
    except Exception as e:
        print(f"[!] Playback notice: {e}")
        subprocess.run(["mpv", "--no-video", FINAL_MP3])

if __name__ == "__main__":
    main()
