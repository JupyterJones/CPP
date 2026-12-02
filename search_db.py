#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
search_db.py - Instant full-text search across all speech environment notes, dialogues, and plans.

Usage:
    ./search_db.py <query_keywords>
    ./search_db.py "Ollama vs llama"
    ./search_db.py "Ganymede"
    ./search_db.py "timeout"
"""

import os
import sys
import re
import sqlite3
import argparse

DB_PATH = "/home/jack/Desktop/CPP/speech_environment.db"

def search_database(query):
    if not os.path.exists(DB_PATH):
        print(f"[!] Error: Database not found at {DB_PATH}")
        print("    Please run ./init_searchable_db.py first!")
        sys.exit(1)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    print("\n" + "=" * 65)
    print(f"   Search Results for: \"{query}\"")
    print("=" * 65)

    # 1. Search Documents
    doc_sql = """
    SELECT d.id, d.title, d.category, d.filename,
           snippet(documents_fts, 2, '>>> ', ' <<<', '...', 15) as matched_snippet,
           bm25(documents_fts) as rank
    FROM documents_fts f
    JOIN documents d ON f.rowid = d.id
    WHERE documents_fts MATCH ?
    ORDER BY rank
    LIMIT 5;
    """
    
    # Format FTS query: support multi-word search with OR fallback
    clean_words = [re.sub(r'[^a-zA-Z0-9_]', '', w) for w in query.split()]
    clean_words = [w for w in clean_words if w]
    
    if clean_words:
        fts_query = " OR ".join(clean_words)
    else:
        fts_query = query

    try:
        cur.execute(doc_sql, (fts_query,))
        doc_results = cur.fetchall()
    except sqlite3.OperationalError:
        cur.execute(doc_sql, (query,))
        doc_results = cur.fetchall()

    if doc_results:
        print(f"\n[📄] Matching Documents ({len(doc_results)} found):")
        for r in doc_results:
            doc_id, title, cat, fname, snippet, rank = r
            print(f"  • Title: {title} [{cat}]")
            print(f"    File: {fname}")
            print(f"    Snippet: \"{snippet.strip()}\"\n")
    else:
        print("\n[📄] No matching documents.")

    # 2. Search Dialogue Turns
    dialogue_sql = """
    SELECT d.id, d.session_id, d.turn_number, d.speaker, d.audio_file,
           snippet(dialogue_fts, 2, '>>> ', ' <<<', '...', 20) as matched_snippet,
           bm25(dialogue_fts) as rank
    FROM dialogue_fts f
    JOIN dialogue_turns d ON f.rowid = d.id
    WHERE dialogue_fts MATCH ?
    ORDER BY rank
    LIMIT 6;
    """

    try:
        cur.execute(dialogue_sql, (fts_query,))
        dialogue_results = cur.fetchall()
    except sqlite3.OperationalError:
        cur.execute(dialogue_sql, (query,))
        dialogue_results = cur.fetchall()

    if dialogue_results:
        print(f"[💬] Matching Dialogue Turns ({len(dialogue_results)} found):")
        for r in dialogue_results:
            d_id, session_id, turn, speaker, audio_file, snippet, rank = r
            print(f"  • Turn {turn} ({speaker}) in {session_id} [Audio: {audio_file}]:")
            print(f"    \"{snippet.strip()}\"\n")
    else:
        print("[💬] No matching dialogue turns.")

    # 3. Search System Configs
    config_sql = """
    SELECT key, value, description
    FROM system_configs
    WHERE key LIKE ? OR value LIKE ? OR description LIKE ?
    LIMIT 5;
    """
    like_q = f"%{query}%"
    cur.execute(config_sql, (like_q, like_q, like_q))
    config_results = cur.fetchall()

    if config_results:
        print(f"[⚙️] Matching System Configurations ({len(config_results)} found):")
        for k, v, d in config_results:
            print(f"  • {k}: {v}")
            if d:
                print(f"    ({d})")
        print()

    conn.close()

def main():
    parser = argparse.ArgumentParser(description="Full-Text Search for Speech & AI Environment")
    parser.add_argument("query", nargs="+", help="Keywords or search phrase")
    args = parser.parse_args()

    query_str = " ".join(args.query)
    search_database(query_str)

if __name__ == "__main__":
    main()
