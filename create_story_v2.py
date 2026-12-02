#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
create_story_v2.py - Interactive story.json creator for orchestrator_v5.py using standalone llama.cpp.

Asks a few quick questions, uses standalone bin/llama-cli + your local .gguf (--json-schema)
to expand your idea into a full bubble-free character/setting/page_beats blueprint matching
/home/jack/Desktop/CPP/orchestrator_v5.py's exact story.json schema.

Usage:
    ./create_story_v2.py
    ./create_story_v2.py --idea "A retired astronaut opens a coffee shop on Mars" --pages 1 -o story_test.json
    python3 /home/jack/Desktop/CPP/orchestrator_v5.py story_test.json
"""

import os
import re
import sys
import json
import glob
import argparse
import subprocess
from datetime import datetime

BASE_DIR = "/home/jack/Desktop/CPP"
LLAMA_CLI = os.path.join(BASE_DIR, "bin", "llama-cli")

KNOWN_MODELS = [
    ("llama3.2-3b (Ollama GGUF)", "/home/jack/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff"),
    ("Llama-3.2-1B-Instruct", "/home/jack/Desktop/Media_Studio/KOLBOLB/Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
    ("Qwen3-4B (OLD_HDD)", "/media/jack/OLD_HDD/home/jack/models/flux2-klein/Qwen3-4B-Q4_K_M.gguf"),
    ("qwen2.5-coder-7b (Ollama GGUF)", "/home/jack/.ollama/models/blobs/sha256-60e05f2100071479f596b964f89f510f057ce397ea22f2833a0cfe029bfc2463"),
]

VALID_STYLES = ("vintage60s", "cartoon", "noir", "cinematic")

# JSON schema enforced natively by llama-cli --json-schema
def build_schema(num_pages: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "prompt": {"type": "string"},
            "characters": {"type": "string"},
            "setting": {"type": "string"},
            "page_beats": {
                "type": "array",
                "minItems": num_pages,
                "maxItems": num_pages,
                "items": {"type": "string"}
            }
        },
        "required": ["title", "prompt", "characters", "setting", "page_beats"]
    }


def discover_models():
    found = [(label, path) for label, path in KNOWN_MODELS if os.path.isfile(path)]
    for p in sorted(glob.glob(os.path.join(BASE_DIR, "*.gguf"))):
        if all(p != x[1] for x in found):
            found.append((os.path.basename(p), p))
    return found


def safe_output_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    ver = 2
    while os.path.exists(f"{base}_v{ver}{ext}"):
        ver += 1
    return f"{base}_v{ver}{ext}"


def extract_json_object(raw_text):
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not locate JSON object in llama-cli output:\n{cleaned[:500]}")
    return json.loads(cleaned[start : end + 1])


def ask_input(prompt_text, default=""):
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt_text}{suffix}: ").strip()
    return val if val else default


def main():
    ap = argparse.ArgumentParser(description="Create an orchestrator_v5.py-compatible story.json via standalone llama.cpp")
    ap.add_argument("--idea", help="Short story idea / premise")
    ap.add_argument("--pages", type=int, help="Number of 4-panel interior pages (1-4, default 1)")
    ap.add_argument("--style", help=f"Art style preset {VALID_STYLES} (default: vintage60s)")
    ap.add_argument("--characters", help="Optional character hint (blank = AI invents)")
    ap.add_argument("--tone", help="Tone (default: warm and adventurous)")
    ap.add_argument("--no-cover", action="store_true", help="Skip comic cover page")
    ap.add_argument("--model", help="Path to a local .gguf model for standalone llama-cli")
    ap.add_argument("--orch-model", default="llama3.2:3b", help="Ollama model name written into story.json for orchestrator_v5 (default: llama3.2:3b)")
    ap.add_argument("-o", "--output", help="Output JSON filename")
    args = ap.parse_args()

    if not os.path.isfile(LLAMA_CLI):
        print(f"[!] Standalone llama-cli not found at: {LLAMA_CLI}")
        sys.exit(1)

    models = discover_models()
    if args.model:
        model_path = args.model
        model_label = os.path.basename(model_path)
    else:
        if not models:
            print("[!] No local .gguf models found. Pass --model /path/to/model.gguf")
            sys.exit(1)
        model_label, model_path = models[0]

    print("=" * 66)
    print("   Comic story.json Creator v2 (Standalone llama.cpp -> orchestrator_v5)")
    print("=" * 66)

    idea = args.idea or ask_input("1) Story idea", "An old bearded astronaut opens a tiny coffee shop on Mars and gets his first friendly alien customer")
    if args.pages:
        pages = max(1, min(4, args.pages))
    else:
        p_str = ask_input("2) Interior pages (1-4, each page = 4 panels)", "1")
        pages = max(1, min(4, int(p_str) if p_str.isdigit() else 1))
    style = args.style or ask_input(f"3) Art style ({'/'.join(VALID_STYLES)})", "vintage60s")
    if style not in VALID_STYLES:
        style = "vintage60s"
    char_hint = args.characters if args.characters is not None else ask_input("4) Character hint (blank = let AI design)", "")
    tone = args.tone or ask_input("5) Tone", "warm, funny, and adventurous")

    if not args.output:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(BASE_DIR, f"story_{stamp}.json")
    else:
        out_path = args.output if os.path.isabs(args.output) else os.path.join(BASE_DIR, args.output)
    out_path = safe_output_path(out_path)

    system_prompt = (
        "You are a comic book story planner writing a structured blueprint for an automated illustrator. "
        "Output ONLY a valid JSON object matching the schema. Rules:\n"
        "- title: punchy 2-5 word comic book title.\n"
        "- prompt: clear 1-2 sentence summary of the full story arc from beginning to satisfying ending.\n"
        "- characters: detailed visual description (age, hair/beard, clothing colors, props) for each character so art stays consistent.\n"
        "- setting: vivid visual description of the environment, props, and lighting.\n"
        f"- page_beats: EXACTLY {pages} item(s), labeled 'Page 1: ...'" + (f", 'Page 2: ...'" if pages > 1 else "") + ". "
        "Each page beat describes 4 clear visual moments with room for snappy spoken dialogue and optional short narration.\n"
        "- IMPORTANT: Never mention words like 'comic book', 'speech bubble', 'text', 'caption', or 'borders' inside characters, setting, or page_beats."
    )

    char_line = f"Character hint: {char_hint}\n" if char_hint else ""
    user_prompt = (
        f"Story idea: {idea}\n"
        f"Pages: {pages}\n"
        f"{char_line}"
        f"Tone: {tone}\n"
        "Return only valid JSON."
    )

    schema_str = json.dumps(build_schema(pages))
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.join(BASE_DIR, "bin") + ":" + env.get("LD_LIBRARY_PATH", "")

    print(f"\n[*] Model: {model_label}")
    print(f"[*] Generating {pages}-page orchestrator_v5 story.json via standalone llama-cli...")

    cmd = [
        LLAMA_CLI,
        "-m", model_path,
        "-t", "6",
        "-c", "4096",
        "-n", "900",
        "--temp", "0.7",
        "--top-p", "0.9",
        "--simple-io",
        "--no-display-prompt",
        "--single-turn",
        "-sys", system_prompt,
        "-p", user_prompt,
        "--json-schema", schema_str,
    ]

    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        print(f"[!] llama-cli failed (code {proc.returncode}):\n{proc.stderr[-800:]}")
        sys.exit(1)

    gen = extract_json_object(proc.stdout if "{" in proc.stdout else proc.stderr)

    # Ensure each page beat starts cleanly with "Page N: "
    clean_beats = []
    for i, beat in enumerate(gen.get("page_beats", [])[:pages], start=1):
        b = beat.strip()
        if not re.match(rf"^Page\s+{i}\s*:", b, re.IGNORECASE):
            b = f"Page {i}: {b}"
        clean_beats.append(b)

    # Assemble exact orchestrator_v5.py story.json format
    story_json = {
        "_template_notes": (
            f"Generated by create_story_v2.py via standalone llama.cpp ({model_label}). "
            f"Run: python3 /home/jack/Desktop/CPP/orchestrator_v5.py {out_path}"
        ),
        "prompt": gen["prompt"].strip(),
        "title": gen["title"].strip(),
        "pages": pages,
        "cover": not args.no_cover,
        "issue": None,
        "style": style,
        "characters": gen["characters"].strip(),
        "setting": gen["setting"].strip(),
        "page_beats": clean_beats,
        "model": args.orch_model,
        "steps": 4,
        "seed": -1,
        "voices": {
            "narrator": "bm_george",
            "female": "af_bella",
            "male": "am_michael",
            "elder": "am_adam",
            "alien": "am_fenrir",
            "alien_fx": True,
        },
        "video": {
            "turn_sec": 1.0,
            "create_facebook_copy": True,
            "publish_to_phone": True,
            "publish_mode": "both",
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(story_json, f, indent=2, ensure_ascii=False)

    print(f"\n[✅] Saved orchestrator_v5 story.json -> {out_path}")
    print(f"    Title: {story_json['title']} ({pages} page(s) + {'cover' if story_json['cover'] else 'no cover'})")
    print(f"    Run pipeline: python3 /home/jack/Desktop/CPP/orchestrator_v5.py {out_path}")


if __name__ == "__main__":
    main()
