#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
master_voice_balance.py - Precision multi-band voice equalization and presence leveling.
Balances Jack's cloned neural voice with Esperanza's Kokoro voice across all 10 turns.
"""

import os
import sys
import subprocess
from pydub import AudioSegment

BASE_DIR = "/home/jack/Desktop/CPP"
SRC_MP3 = os.path.join(BASE_DIR, "how_it_works.mp3")
OUT_MP3 = os.path.join(BASE_DIR, "how_it_works.mp3")

# Exact turn boundaries derived from Whisper acoustic alignment
TURNS = [
    (1, "Jack", 0.00, 24.48),
    (2, "Esperanza", 24.48, 134.52),
    (3, "Jack", 134.52, 150.64),
    (4, "Esperanza", 150.64, 341.32),
    (5, "Jack", 341.32, 362.40),
    (6, "Esperanza", 362.40, 467.88),
    (7, "Jack", 467.88, 478.20),
    (8, "Esperanza", 478.20, 522.36),
    (9, "Jack", 522.36, 534.40),
    (10, "Esperanza", 534.40, 540.80),
]

# Audio engineering filters:
# Jack: Remove sub-rumble, boost 2.6kHz speech presence (+6.5dB), boost 5.5kHz clarity (+4.5dB), compress & boost +4.5dB
JACK_AF = "highpass=f=80,equalizer=f=2600:t=q:w=1.2:g=6.5,highshelf=f=5500:t=q:w=1.0:g=4.5,acompressor=threshold=-20dB:ratio=3:attack=15:release=120:makeup=2dB,volume=4.5dB"

# Esperanza: Tame 4.5kHz+ harshness (-2dB), drop volume -1.5dB so Jack cuts through evenly
ESP_AF = "highshelf=f=4500:t=q:w=1.0:g=-2.0,volume=-1.5dB"

def main():
    print("=" * 65)
    print("   Precision Voice Balancer: how_it_works.mp3")
    print("   Mastering Chain: Parametric Presence Boost + Vocal Compression")
    print("=" * 65)

    if not os.path.exists(SRC_MP3):
        print(f"[!] Error: {SRC_MP3} not found.")
        sys.exit(1)

    temp_parts = []
    
    for idx, speaker, t_start, t_end in TURNS:
        duration = t_end - t_start
        out_part = f"/tmp/balanced_turn_{idx}.wav"
        af = JACK_AF if speaker == "Jack" else ESP_AF
        
        print(f"[*] Processing Turn {idx:2d} ({speaker:9s}) [{t_start:6.2f}s -> {t_end:6.2f}s, len {duration:5.2f}s]...")
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(t_start),
            "-to", str(t_end),
            "-i", SRC_MP3,
            "-af", af,
            out_part
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        temp_parts.append(out_part)

    print("\n[🎛️] Stitching equalized master track...")
    master = AudioSegment.empty()
    for p in temp_parts:
        seg = AudioSegment.from_wav(p)
        master += seg

    temp_master = "/tmp/how_it_works_final_balanced.mp3"
    master.export(temp_master, format="mp3", bitrate="192k")
    
    # Overwrite target directly
    os.replace(temp_master, OUT_MP3)

    # Clean up temp parts
    for p in temp_parts:
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass

    print(f"[🎉] Equalization complete! Master updated: {OUT_MP3}")
    print(f"[🎧] Final Duration: {len(master)/1000.0:.1f} seconds")

if __name__ == "__main__":
    main()
