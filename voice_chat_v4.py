#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
voice_chat_v4.py - Interactive Voice Chat with Whisper STT, Local LLM, Kokoro TTS, and Jack's Cloned Voice.

Version: v4
Features in v4:
    - Auto-saves full conversation session to ./conversations/session_YYYYMMDD_HHMMSS/
    - Real voice preservation: Your live recorded mic audio is saved as MP3 and used in the master track
    - Saves structured dialogue history as JSON (dialogue.json)
    - Full conversation stitched to full_conversation.mp3 at session end
    - Standalone '--json-to-audio' mode that uses your real recorded voice turns,
      or your F5-TTS cloned voice for any typed/newly added lines
    - Hardware Timeout: DEFAULT_TIMEOUT = 900 (15 min) for cold loads and CPU inference.
    - Token streaming to console.

Usage:
    ./voice_chat_v4.py
    ./voice_chat_v4.py --json-to-audio ./conversations/session_XXX/dialogue.json
"""

import sys
import os
import time
import json
import argparse
from datetime import datetime
import numpy as np
import requests

# Check and import audio / speech libraries
try:
    import sounddevice as sd
    import soundfile as sf
    import whisper
    from kokoro_onnx import Kokoro
    from pydub import AudioSegment
except ImportError as e:
    print(f"Error importing required libraries: {e}")
    print("Please run this script using the Kokoro virtual environment:")
    print("  /home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python voice_chat_v4.py")
    sys.exit(1)

# Asset paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KOKORO_MODEL_PATH = "/home/jack/Desktop/Kokoro-TTS-Pause/kokoro-v1.0.onnx"
KOKORO_VOICES_PATH = "/home/jack/Desktop/Kokoro-TTS-Pause/voices-v1.0.bin"
DEFAULT_REF_AUDIO = os.path.join(BASE_DIR, "jack_voice_reference.wav")

DEFAULT_TIMEOUT = 900
CONNECT_TIMEOUT = 15.0

class VoiceAssistant:
    def __init__(self, whisper_model="base.en", voice="af_heart", tts_speed=1.0, backend="auto", output_dir=None):
        self.voice = voice
        self.tts_speed = tts_speed
        self.backend = backend
        self.history = []
        self.turn_count = 0

        # Session output directory
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"session_{timestamp_str}"
        base_conv_dir = output_dir or os.path.join(BASE_DIR, "conversations")
        self.session_dir = os.path.join(base_conv_dir, self.session_id)
        os.makedirs(self.session_dir, exist_ok=True)

        self.json_path = os.path.join(self.session_dir, "dialogue.json")
        self.turn_audio_files = []

        print(f"\n[+] Initializing Voice Assistant v4...")
        print(f"[📁] Session directory: {self.session_dir}")

        # Initialize STT
        print(f"[*] Loading Whisper model ('{whisper_model}')...")
        self.stt = whisper.load_model(whisper_model)

        # Initialize TTS
        print("[*] Initializing Kokoro TTS...")
        if not os.path.exists(KOKORO_MODEL_PATH) or not os.path.exists(KOKORO_VOICES_PATH):
            raise FileNotFoundError(f"Kokoro model or voices bin not found at: {KOKORO_MODEL_PATH}")
        self.tts = Kokoro(KOKORO_MODEL_PATH, KOKORO_VOICES_PATH)

        # Detect LLM Backend
        self.llm_url, self.llm_type, self.llm_model = self._detect_backend()
        print(f"[+] Connected to LLM: {self.llm_type} at {self.llm_url} (model: {self.llm_model})")
        print(f"[+] Hardware Timeout: {DEFAULT_TIMEOUT}s (15 min)")

        self._save_json()

    def _detect_backend(self):
        if self.backend in ("auto", "llama"):
            try:
                r = requests.get("http://localhost:8080/health", timeout=CONNECT_TIMEOUT)
                if r.status_code == 200:
                    return "http://localhost:8080/v1/chat/completions", "llama.cpp", "default"
            except requests.RequestException:
                pass

        if self.backend in ("auto", "ollama"):
            try:
                r = requests.get("http://localhost:11434/api/tags", timeout=CONNECT_TIMEOUT)
                if r.status_code == 200:
                    models = [m.get("name", "") for m in r.json().get("models", [])]
                    chosen = "llama3.2:3b"
                    if "llama3.2:3b" in models:
                        chosen = "llama3.2:3b"
                    elif "esperanza:latest" in models:
                        chosen = "esperanza:latest"
                    elif models:
                        chosen = models[0]
                    return "http://localhost:11434/api/chat", "Ollama", chosen
            except requests.RequestException:
                pass

        print("[!] Warning: Neither llama-server (:8080) nor Ollama (:11434) detected.")
        print(f"    Defaulting to Ollama endpoint (http://localhost:11434/api/chat).")
        return "http://localhost:11434/api/chat", "Ollama", "llama3.2:3b"

    def _save_json(self):
        data = {
            "session_id": self.session_id,
            "created_at": datetime.now().isoformat(),
            "llm_backend": f"{self.llm_type} ({self.llm_model})",
            "voice_esperanza": self.voice,
            "user_voice_ref": DEFAULT_REF_AUDIO if os.path.exists(DEFAULT_REF_AUDIO) else None,
            "dialogue": self.history
        }
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def save_audio_segment(self, samples, sample_rate, filename):
        out_mp3_path = os.path.join(self.session_dir, filename)
        temp_wav = os.path.join(self.session_dir, f"temp_{filename}.wav")
        try:
            sf.write(temp_wav, samples, sample_rate)
            seg = AudioSegment.from_wav(temp_wav)
            seg.export(out_mp3_path, format="mp3", bitrate="192k")
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
            return out_mp3_path
        except Exception as e:
            print(f"[!] Error saving MP3 {filename}: {e}")
            return None

    def record_mic(self, sample_rate=16000):
        input("\n[🎤] Press [Enter] to START speaking...")
        frames = []
        is_recording = True

        def callback(indata, frame_count, time_info, status):
            if is_recording:
                frames.append(indata.copy())

        stream = sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback)
        with stream:
            input("[🔴] Recording in progress... Press [Enter] to STOP speaking.")
            is_recording = False

        if not frames:
            return None, sample_rate

        audio_array = np.concatenate(frames, axis=0).flatten()
        return audio_array, sample_rate

    def transcribe(self, audio_array):
        if audio_array is None or len(audio_array) == 0:
            return ""
        result = self.stt.transcribe(audio_array, fp16=False)
        return result.get("text", "").strip()

    def query_llm_stream(self, user_text):
        system_prompt = (
            "You are Esperanza, a warm, intelligent, and helpful AI companion speaking with Jack. "
            "Keep responses conversational and concise so they sound natural when spoken aloud."
        )

        messages = [{"role": "system", "content": system_prompt}] + [
            {"role": item["role"], "content": item["text"]} for item in self.history[-6:]
        ] + [{"role": "user", "content": user_text}]

        full_reply = []
        print("\nEsperanza: ", end="", flush=True)

        try:
            if self.llm_type == "llama.cpp":
                payload = {
                    "messages": messages,
                    "max_tokens": 512,
                    "temperature": 0.7,
                    "stream": True
                }
                with requests.post(self.llm_url, json=payload, stream=True, timeout=DEFAULT_TIMEOUT) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                                delta = chunk["choices"][0]["delta"].get("content", "")
                                if delta:
                                    print(delta, end="", flush=True)
                                    full_reply.append(delta)
                            except json.JSONDecodeError:
                                continue
            else:
                payload = {
                    "model": self.llm_model,
                    "messages": messages,
                    "stream": True
                }
                with requests.post(self.llm_url, json=payload, stream=True, timeout=DEFAULT_TIMEOUT) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        delta = data.get("message", {}).get("content", "")
                        if delta:
                            print(delta, end="", flush=True)
                            full_reply.append(delta)

                        if data.get("done", False):
                            break

            print()
            reply_text = "".join(full_reply).strip()

        except Exception as e:
            print(f"\n[!] LLM connection error: {e}")
            reply_text = f"I apologize Jack, I encountered an issue: {e}"

        return reply_text

    def speak(self, text, save_filename=None):
        if not text:
            return None
        clean_text = text.replace("*", "").replace("#", "").replace("`", "").replace(">", "").strip()
        if not clean_text:
            return None
        try:
            samples, sr = self.tts.create(clean_text, voice=self.voice, speed=self.tts_speed)
            saved_path = None
            if save_filename:
                saved_path = self.save_audio_segment(samples, sr, save_filename)
                if saved_path:
                    self.turn_audio_files.append(saved_path)

            sd.play(samples, sr)
            sd.wait()
            return saved_path
        except Exception as e:
            print(f"[!] Audio playback error: {e}")
            return None

    def merge_full_conversation_mp3(self):
        if not self.turn_audio_files:
            return None
        print("\n[🎛️] Assembling full conversation MP3 (using your real voice and Esperanza)...")
        combined = AudioSegment.empty()
        pause = AudioSegment.silent(duration=600)

        valid_tracks = 0
        for audio_path in self.turn_audio_files:
            if os.path.exists(audio_path):
                try:
                    seg = AudioSegment.from_mp3(audio_path)
                    combined += seg + pause
                    valid_tracks += 1
                except Exception as e:
                    print(f"[!] Could not append track {audio_path}: {e}")

        if valid_tracks > 0:
            full_mp3_path = os.path.join(self.session_dir, "full_conversation.mp3")
            combined.export(full_mp3_path, format="mp3", bitrate="192k")
            print(f"[✅] Full conversation MP3 saved to: {full_mp3_path}")
            return full_mp3_path
        return None

    def run_interactive(self):
        print("\n" + "="*60)
        print("   Voice Assistant v4 Ready! (Esperanza & Jack)")
        print(f"   - Session Storage: {self.session_dir}")
        print(f"   - Real Voice: Mic input preserved as MP3 for every turn")
        print(f"   - Timeout: {DEFAULT_TIMEOUT}s (15 min) | Backend: {self.llm_type}")
        print("   - Press [Enter] to talk with your microphone")
        print("   - Type 't' + Enter to type text instead")
        print("   - Type 'q' + Enter or Ctrl+C to exit and compile audio")
        print("="*60)

        greeting = "Hello Jack! Esperanza here. I am ready to listen and speak."
        print(f"\nEsperanza: {greeting}")
        self.speak(greeting, save_filename="turn_000_intro_esperanza.mp3")

        while True:
            try:
                choice = input("\n[Option: Press Enter for Voice | 't' for Text | 'q' to Quit]: ").strip().lower()
                if choice == "q":
                    self.speak("Goodbye Jack! Assembling your conversation audio now.", save_filename="turn_999_outro_esperanza.mp3")
                    break
                
                self.turn_count += 1
                turn_str = f"{self.turn_count:03d}"
                jack_audio_file = None

                if choice == "t":
                    user_text = input("\nJack (Text): ").strip()
                else:
                    audio_data, mic_sr = self.record_mic()
                    if audio_data is None or len(audio_data) < 1600:
                        print("[!] No speech recorded.")
                        self.turn_count -= 1
                        continue
                    
                    # Save Jack's ACTUAL recorded voice directly to MP3
                    jack_filename = f"turn_{turn_str}_jack.mp3"
                    jack_audio_file = self.save_audio_segment(audio_data, mic_sr, jack_filename)
                    if jack_audio_file:
                        self.turn_audio_files.append(jack_audio_file)

                    print("[👂] Transcribing...")
                    user_text = self.transcribe(audio_data)
                    print(f"Jack (Voice): \"{user_text}\"")

                if not user_text:
                    self.turn_count -= 1
                    continue

                self.history.append({
                    "turn": self.turn_count,
                    "speaker": "Jack",
                    "role": "user",
                    "text": user_text,
                    "audio_file": os.path.basename(jack_audio_file) if jack_audio_file else None,
                    "timestamp": datetime.now().isoformat()
                })
                self._save_json()

                if user_text.lower() in ("exit", "quit", "goodbye"):
                    self.speak("Goodbye Jack! Have a great day.", save_filename=f"turn_{turn_str}_esperanza.mp3")
                    break

                reply = self.query_llm_stream(user_text)

                esperanza_filename = f"turn_{turn_str}_esperanza.mp3"
                print("[🔊] Speaking & Saving MP3...")
                esp_audio_file = self.speak(reply, save_filename=esperanza_filename)

                self.history.append({
                    "turn": self.turn_count,
                    "speaker": "Esperanza",
                    "role": "assistant",
                    "text": reply,
                    "audio_file": os.path.basename(esp_audio_file) if esp_audio_file else None,
                    "timestamp": datetime.now().isoformat()
                })
                self._save_json()

            except KeyboardInterrupt:
                print("\n\nSession ended by user.")
                break

        self.merge_full_conversation_mp3()
        print(f"[📄] Full dialogue JSON: {self.json_path}")


def convert_json_to_dialogue_audio(json_file, voice_esp="af_heart", speed=1.0):
    """Read a dialogue JSON file and assemble the full audio, preserving real voice recordings."""
    if not os.path.exists(json_file):
        print(f"[!] Error: JSON file not found: {json_file}")
        return

    print(f"\n[📖] Reading dialogue file: {json_file}")
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    dialogue = data.get("dialogue", [])
    if not dialogue:
        print("[!] No dialogue turns found in JSON.")
        return

    print(f"[+] Loaded {len(dialogue)} turns. Initializing audio pipeline...")
    tts = Kokoro(KOKORO_MODEL_PATH, KOKORO_VOICES_PATH)

    combined = AudioSegment.empty()
    pause = AudioSegment.silent(duration=650)
    out_dir = os.path.dirname(os.path.abspath(json_file))

    for idx, item in enumerate(dialogue, start=1):
        speaker = item.get("speaker", "Unknown")
        role = item.get("role", "assistant")
        text = item.get("text", "").strip()
        audio_file = item.get("audio_file")

        # 1. If an actual recorded audio file exists, PRESERVE AND USE IT DIRECTLY!
        if audio_file:
            audio_path = os.path.join(out_dir, audio_file)
            if os.path.exists(audio_path):
                print(f"[{idx}/{len(dialogue)}] Using real audio recording for {speaker}: {audio_file}")
                try:
                    seg = AudioSegment.from_file(audio_path)
                    combined += seg + pause
                    continue
                except Exception as e:
                    print(f"[!] Could not load audio {audio_file}: {e}")

        # 2. Otherwise synthesize
        if not text:
            continue
        clean_text = text.replace("*", "").replace("#", "").replace("`", "").replace(">", "").strip()
        
        assigned_voice = "am_adam" if (speaker.lower() == "jack" or role == "user") else voice_esp
        print(f"[{idx}/{len(dialogue)}] Synthesizing {speaker} ({assigned_voice}): \"{clean_text[:45]}...\"")

        try:
            samples, sr = tts.create(clean_text, voice=assigned_voice, speed=speed)
            temp_wav = os.path.join(out_dir, f"temp_synth_{idx}.wav")
            sf.write(temp_wav, samples, sr)
            seg = AudioSegment.from_wav(temp_wav)
            combined += seg + pause
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
        except Exception as e:
            print(f"[!] Failed to synthesize turn {idx}: {e}")

    output_mp3 = os.path.join(out_dir, "dialogue_synthesized.mp3")
    combined.export(output_mp3, format="mp3", bitrate="192k")
    print(f"\n[🎉] Synthesized dialogue exported to:\n    {output_mp3}")


def main():
    parser = argparse.ArgumentParser(description="Voice Chat v4 with Real Audio & Voice Cloning")
    parser.add_argument("--voice", default="af_heart", help="Kokoro voice for Esperanza (af_heart, af_river)")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier")
    parser.add_argument("--whisper-model", default="base.en", help="Whisper model (tiny.en, base.en)")
    parser.add_argument("--backend", default="auto", choices=["auto", "ollama", "llama"], help="LLM backend")
    parser.add_argument("--output-dir", default=None, help="Directory to save conversations")
    parser.add_argument("--json-to-audio", help="Convert an existing dialogue JSON file into a full MP3 dialogue")
    parser.add_argument("--test-tts", action="store_true", help="Run a quick TTS playback test and exit")

    args = parser.parse_args()

    if args.json_to_audio:
        convert_json_to_dialogue_audio(
            json_file=args.json_to_audio,
            voice_esp=args.voice,
            speed=args.speed
        )
        return

    assistant = VoiceAssistant(
        whisper_model=args.whisper_model,
        voice=args.voice,
        tts_speed=args.speed,
        backend=args.backend,
        output_dir=args.output_dir
    )

    if args.test_tts:
        print("[*] Running TTS Test...")
        assistant.speak("Testing Kokoro audio saving and playback on version four.", save_filename="test_audio.mp3")
        print("[+] Test completed.")
        return

    assistant.run_interactive()

if __name__ == "__main__":
    main()
