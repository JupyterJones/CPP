#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
init_searchable_db.py - Build and populate the SQLite FTS5 database for the speech environment.
"""

import os
import sys
import sqlite3
import json
from datetime import datetime

BASE_DIR = "/home/jack/Desktop/CPP"
DB_PATH = os.path.join(BASE_DIR, "speech_environment.db")

def init_db():
    print(f"[+] Initializing database at: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # 1. Documents Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        filename TEXT NOT NULL,
        file_path TEXT NOT NULL,
        category TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 2. Dialogue Turns Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS dialogue_turns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        turn_number INTEGER NOT NULL,
        speaker TEXT NOT NULL,
        text TEXT NOT NULL,
        audio_file TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 3. System Configs Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS system_configs (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        description TEXT
    );
    """)

    # 4. FTS5 Virtual Tables for instant search
    cur.execute("DROP TABLE IF EXISTS documents_fts;")
    cur.execute("""
    CREATE VIRTUAL TABLE documents_fts USING fts5(
        title,
        category,
        content,
        content='documents',
        content_rowid='id',
        tokenize='porter unicode61'
    );
    """)

    cur.execute("DROP TABLE IF EXISTS dialogue_fts;")
    cur.execute("""
    CREATE VIRTUAL TABLE dialogue_fts USING fts5(
        session_id,
        speaker,
        text,
        content='dialogue_turns',
        content_rowid='id',
        tokenize='porter unicode61'
    );
    """)

    # Triggers to keep FTS in sync with main tables
    cur.execute("""
    CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
        INSERT INTO documents_fts(rowid, title, category, content) 
        VALUES (new.id, new.title, new.category, new.content);
    END;
    """)

    cur.execute("""
    CREATE TRIGGER IF NOT EXISTS dialogue_ai AFTER INSERT ON dialogue_turns BEGIN
        INSERT INTO dialogue_fts(rowid, session_id, speaker, text) 
        VALUES (new.id, new.session_id, new.speaker, new.text);
    END;
    """)

    conn.commit()
    return conn

def populate_data(conn):
    cur = conn.cursor()

    # Clear existing to prevent duplicate seeding
    cur.execute("DELETE FROM documents;")
    cur.execute("DELETE FROM dialogue_turns;")
    cur.execute("DELETE FROM system_configs;")

    # 1. Insert how_it_works.txt
    how_it_works_path = os.path.join(BASE_DIR, "how_it_works.txt")
    if os.path.exists(how_it_works_path):
        with open(how_it_works_path, "r", encoding="utf-8") as f:
            content = f.read()
        cur.execute("""
        INSERT INTO documents (title, filename, file_path, category, content)
        VALUES (?, ?, ?, ?, ?)
        """, (
            "How It Works: Local Speech & AI Environment",
            "how_it_works.txt",
            how_it_works_path,
            "Architecture & Technical Overview",
            content
        ))

    # 2. Insert Future_plans.txt
    future_plans_path = os.path.join(BASE_DIR, "Future_plans.txt")
    if os.path.exists(future_plans_path):
        with open(future_plans_path, "r", encoding="utf-8") as f:
            content = f.read()
        cur.execute("""
        INSERT INTO documents (title, filename, file_path, category, content)
        VALUES (?, ?, ?, ?, ?)
        """, (
            "Future Plans: Enhancing the Speech Environment",
            "Future_plans.txt",
            future_plans_path,
            "Roadmap & Enhancements",
            content
        ))

    # 3. Insert The Echo on Ganymede (Sci-Fi Story)
    story_text = (
        "The signal was first detected along the fractured ridges of Ganymede’s shadow zone, "
        "whispering in low, resonant pulses that defied every known astronomical model. "
        "For three months, the listening posts along the Jovian perimeter dismissed it as deep-crust seismic groaning. "
        "But tectonic tremors do not modulate in prime numbers, nor do they synchronize with the orbit of Europa.\n\n"
        "When our deep-bore survey drone finally pierced through twenty kilometers of black subterranean ice, "
        "the optical telemetry went blindingly white. It wasn’t hydrothermal vents or geothermal fissures down there. "
        "Resting in the abyssal silence of that pitch-black ocean was a monolithic lattice of crystalline spires, ancient and immaculately preserved.\n\n"
        "As the drone drifted closer, the surrounding waters ignited with a faint bioluminescent sapphire glow. "
        "The structure wasn’t dormant; it was awake, drawing power from the tidal fury of Jupiter itself, humming with a frequency that rattled the hull of our survey vessel millions of kilometers away.\n\n"
        "Then came the transmission. It didn’t broadcast across radio frequencies or laser relays; it etched itself directly into our ship’s quantum memory banks, bypassing every security firewall we had. It wasn’t a threat, and it wasn’t a distress call. It was a single, repeating message: We have been waiting for you to look down.\n\n"
        "I stood alone on the observation deck, watching Jupiter’s great red eye turn slowly beneath the ice. In that moment, I realized humanity had never truly been alone in the dark. We had simply been too loud to hear the silence waiting beneath our feet."
    )
    cur.execute("""
    INSERT INTO documents (title, filename, file_path, category, content)
    VALUES (?, ?, ?, ?, ?)
    """, (
        "The Echo on Ganymede (Sci-Fi Story in Jack's Voice)",
        "jack_real_voice_story.mp3",
        os.path.join(BASE_DIR, "jack_real_voice_story.mp3"),
        "Creative Fiction & Cloned Voice Showcase",
        story_text
    ))

    # 4. Parse and Insert Individual Dialogue Turns from how_it_works.txt
    if os.path.exists(how_it_works_path):
        with open(how_it_works_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        current_spk = None
        current_lines = []
        turn_num = 0

        for line in lines:
            line_str = line.strip()
            if not line_str or line_str.startswith("#") or line_str.startswith("="):
                continue
            if line_str.startswith("Jack:"):
                if current_spk and current_lines:
                    turn_num += 1
                    cur.execute("""
                    INSERT INTO dialogue_turns (session_id, turn_number, speaker, text, audio_file)
                    VALUES (?, ?, ?, ?, ?)
                    """, ("how_it_works_session", turn_num, current_spk, " ".join(current_lines), "how_it_works.mp3"))
                current_spk = "Jack"
                current_lines = [line_str[5:].strip()]
            elif line_str.startswith("Esperanza:"):
                if current_spk and current_lines:
                    turn_num += 1
                    cur.execute("""
                    INSERT INTO dialogue_turns (session_id, turn_number, speaker, text, audio_file)
                    VALUES (?, ?, ?, ?, ?)
                    """, ("how_it_works_session", turn_num, current_spk, " ".join(current_lines), "how_it_works.mp3"))
                current_spk = "Esperanza"
                current_lines = [line_str[10:].strip()]
            else:
                if current_spk:
                    current_lines.append(line_str)

        if current_spk and current_lines:
            turn_num += 1
            cur.execute("""
            INSERT INTO dialogue_turns (session_id, turn_number, speaker, text, audio_file)
            VALUES (?, ?, ?, ?, ?)
            """, ("how_it_works_session", turn_num, current_spk, " ".join(current_lines), "how_it_works.mp3"))

    # 5. Insert System Configurations & Specs
    configs = [
        ("HARDWARE_CPU", "AMD Ryzen 5 3400G with Radeon Vega Graphics (4 cores, 8 threads)", "Host processor specs"),
        ("HARDWARE_GPU", "AMD Picasso/Raven 2 [Radeon Vega Series] with RADV / Vulkan support", "Integrated graphics processor"),
        ("HARDWARE_RAM", "13-16 GB Total System Memory", "RAM capacity with ~5.3GB available"),
        ("INFERENCE_TIMEOUT", "900 seconds (15 minutes)", "Accommodates cold loads, external drive access, and CPU generation"),
        ("MODEL_WHISPER", "base.en (cached at ~/.cache/whisper/base.en.pt)", "Speech-to-Text model"),
        ("MODEL_KOKORO", "/home/jack/Desktop/Kokoro-TTS-Pause/kokoro-v1.0.onnx", "Single-pass feedforward TTS (~0.2s latency)"),
        ("MODEL_F5_TTS", "F5TTS_v1_Base (cached at /home/jack/.cache/huggingface)", "Diffusion flow-matching zero-shot voice cloner"),
        ("JACK_VOICE_REF", "/home/jack/Desktop/CPP/jack_voice_reference.wav (17.48s)", "Master vocal reference recording"),
        ("LLM_OLLAMA_PORT", "http://localhost:11434 (default model: llama3.2:3b / esperanza:latest)", "Ollama daemon API endpoint"),
        ("LLM_LLAMA_PORT", "http://localhost:8080 (llama serve)", "Native llama.cpp HTTP server endpoint")
    ]

    for key, val, desc in configs:
        cur.execute("INSERT OR REPLACE INTO system_configs (key, value, description) VALUES (?, ?, ?)", (key, val, desc))

    conn.commit()
    print("[+] Seeding complete! Populated documents, dialogue turns, and system configs.")

def main():
    conn = init_db()
    populate_data(conn)
    conn.close()
    print(f"[✅] Database successfully created and indexed: {DB_PATH}")

if __name__ == "__main__":
    main()
