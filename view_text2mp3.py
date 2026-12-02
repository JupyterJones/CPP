#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python
"""
view_text2mp3.py - Esperanza's Local Prompt Enhancer, Text Viewer & Kokoro ONNX Text->MP3 Studio
===================================================================================================
Upgrades over original view_text2mp3.py:
  - Runs Kokoro ONNX directly in-process (NO dead localhost:8880 server needed!)
  - Auto-chunks long multi-paragraph text so Kokoro never hits phoneme length limits
  - All paths unified to /home/jack/Desktop/CPP/static/projects/ (non-destructive filenames)
  - Built-in <audio controls> player, speed selector, recent MP3 library, and one-click
    "Send to Create MP3" buttons from both Prompt Enhancer and View Text pages
  - Fixed Ollama /api/generate options payload & removed unneeded icecream dependency

Usage:
  ./view_text2mp3.py
  PORT=5004 ./view_text2mp3.py
  Open: http://127.0.0.1:5004/
"""

import os
import re
import subprocess
import tempfile
import threading
import time
from datetime import datetime

import numpy as np
import requests
import soundfile as sf
from flask import Flask, redirect, render_template_string, request, send_from_directory, url_for
from kokoro_onnx import Kokoro

app = Flask(__name__)

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "static", "projects")
os.makedirs(PROJECT_DIR, exist_ok=True)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
GENERATE_API = f"{OLLAMA_URL}/api/generate"
DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:3b")

_LOCAL_KOKORO = os.path.join(BASE_DIR, "models", "kokoro")
KOKORO_DIR = os.environ.get(
    "KOKORO_DIR",
    _LOCAL_KOKORO if os.path.isfile(os.path.join(_LOCAL_KOKORO, "kokoro-v1.0.onnx")) else "/home/jack/Desktop/Kokoro-TTS-Pause",
)
KOKORO_MODEL = os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx")
KOKORO_VOICES = os.path.join(KOKORO_DIR, "voices-v1.0.bin")

DEFAULT_VOICE = "am_michael"
STYLE_OPTIONS = ["romantic", "sci-fi Arcanian", "cinematic", "humorous", "poetic", "adventure", "noir", "spicy"]
PORT = int(os.environ.get("PORT", "5004"))

_kokoro_lock = threading.Lock()
_kokoro_instance = None
_cached_voices = None


# -------------------------------------------------------------------
# Kokoro ONNX Engine (In-Process, Thread-Safe, Long-Text Chunking)
# -------------------------------------------------------------------
def get_kokoro():
    global _kokoro_instance, _cached_voices
    with _kokoro_lock:
        if _kokoro_instance is None:
            if not os.path.isfile(KOKORO_MODEL) or not os.path.isfile(KOKORO_VOICES):
                raise FileNotFoundError(
                    f"Missing Kokoro model/voices at {KOKORO_MODEL} / {KOKORO_VOICES}"
                )
            print(f"[+] Loading Kokoro ONNX ({KOKORO_MODEL})...", flush=True)
            _kokoro_instance = Kokoro(KOKORO_MODEL, KOKORO_VOICES)
            all_v = sorted(_kokoro_instance.get_voices())
            # Put English voices (am_, af_, bm_, bf_) first for convenience
            en_v = [v for v in all_v if v.startswith(("am_", "af_", "bm_", "bf_"))]
            other_v = [v for v in all_v if v not in en_v]
            _cached_voices = en_v + other_v
        return _kokoro_instance, _cached_voices


def voice_lang(voice_name: str) -> str:
    if voice_name.startswith(("bf_", "bm_")):
        return "en-gb"
    if voice_name.startswith(("ef_", "em_")):
        return "es"
    if voice_name.startswith(("ff_", "fm_")):
        return "fr-fr"
    if voice_name.startswith(("if_", "im_")):
        return "it"
    if voice_name.startswith(("pf_", "pm_")):
        return "pt-br"
    return "en-us"


def chunk_text(text: str, max_chars: int = 340) -> list[str]:
    """Split long text cleanly along paragraphs & sentences so Kokoro never truncates."""
    chunks = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for para in paragraphs:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para.replace("\n", " ")) if s.strip()]
        buf = ""
        for sent in sentences:
            if len(buf) + len(sent) + 1 <= max_chars:
                buf = f"{buf} {sent}".strip()
            else:
                if buf:
                    chunks.append(buf)
                if len(sent) <= max_chars:
                    buf = sent
                else:
                    # Hard-wrap extra-long sentence on spaces
                    words = sent.split()
                    sub = ""
                    for w in words:
                        if len(sub) + len(w) + 1 <= max_chars:
                            sub = f"{sub} {w}".strip()
                        else:
                            if sub:
                                chunks.append(sub)
                            sub = w
                    buf = sub
        if buf:
            chunks.append(buf)
    return chunks or [text.strip()]


def sanitize_filename(text: str, max_length: int = 28) -> str:
    base = text.strip()[:max_length]
    base = re.sub(r"\W+", "_", base).strip("_")
    return base or "speech"


def generate_tts_mp3(text: str, voice: str, speed: float = 1.0) -> tuple[str | None, str | None]:
    """Synthesize speech with Kokoro ONNX and encode to MP3 in PROJECT_DIR."""
    try:
        kokoro, voices = get_kokoro()
        if voice not in voices:
            voice = DEFAULT_VOICE if DEFAULT_VOICE in voices else voices[0]
        speed = float(np.clip(speed, 0.6, 1.6))
        lang = voice_lang(voice)

        chunks = chunk_text(text)
        audio_parts = []
        sr = 24000
        pause_samples = np.zeros(int(sr * 0.22), dtype=np.float32)

        with _kokoro_lock:
            for idx, chunk in enumerate(chunks):
                samples, sample_rate = kokoro.create(chunk, voice=voice, speed=speed, lang=lang)
                sr = sample_rate
                audio_parts.append(np.asarray(samples, dtype=np.float32))
                if idx < len(chunks) - 1:
                    audio_parts.append(pause_samples)

        full_audio = np.concatenate(audio_parts)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{sanitize_filename(text)}_{voice}_{stamp}.mp3"
        out_mp3 = os.path.join(PROJECT_DIR, filename)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            sf.write(tmp_wav, full_audio, sr)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", tmp_wav,
                    "-codec:a", "libmp3lame", "-b:a", "192k",
                    out_mp3,
                ],
                check=True,
            )
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

        print(f"[+] Saved Kokoro MP3 ({len(chunks)} chunk(s), {len(full_audio)/sr:.1f}s) -> {out_mp3}", flush=True)
        return filename, None
    except Exception as e:
        print(f"[!] Kokoro TTS error: {e}", flush=True)
        return None, str(e)


# -------------------------------------------------------------------
# Ollama Helpers
# -------------------------------------------------------------------
def call_ollama(model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 2048,
            "temperature": 0.9,
            "top_p": 0.95,
        },
    }
    try:
        r = requests.post(GENERATE_API, json=payload, timeout=600)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"ERROR communicating with Ollama ({OLLAMA_URL}): {e}"


def save_text_to_file(text: str, filename: str | None = None) -> str:
    if not filename:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"text_{sanitize_filename(text, 20)}_{stamp}.txt"
    path = os.path.join(PROJECT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[+] Saved text -> {path}", flush=True)
    return filename


def list_project_files(ext: str) -> list[str]:
    files = [
        f for f in os.listdir(PROJECT_DIR)
        if f.lower().endswith(ext) and os.path.isfile(os.path.join(PROJECT_DIR, f))
    ]
    files.sort(key=lambda f: os.path.getmtime(os.path.join(PROJECT_DIR, f)), reverse=True)
    return files


# -------------------------------------------------------------------
# Shared Dark Theme Style
# -------------------------------------------------------------------
BASE_STYLE = """
<style>
  body { background:#111318; color:#eee; font-family:Arial, sans-serif; padding:28px; max-width:980px; margin:0 auto; }
  h1 { color:#fff; margin-bottom:10px; }
  h2, h3 { color:#ff66aa; }
  .nav { margin:12px 0 24px; display:flex; flex-wrap:wrap; gap:14px; align-items:center; }
  .nav a { color:#ffe066; text-decoration:none; font-size:18px; font-weight:bold; padding:6px 12px; background:#1c2029; border-radius:8px; }
  .nav a:hover { background:#2a3040; color:#fff; }
  textarea { width:100%; box-sizing:border-box; height:210px; padding:15px; border-radius:10px; border:1px solid #333; background:#1b1f27; color:#eee; font-size:16px; line-height:1.45; }
  button { padding:11px 22px; margin-top:14px; margin-right:10px; border:none; background:#ff66aa; color:#fff; border-radius:8px; cursor:pointer; font-size:15px; font-weight:bold; }
  button:hover { background:#ff3388; }
  button.sec { background:#334155; }
  button.sec:hover { background:#475569; }
  select, input[type=number] { padding:10px 14px; font-size:15px; border-radius:8px; border:1px solid #333; background:#1b1f27; color:#fff; margin-right:12px; }
  .box { background:#1b1f27; padding:20px; border-radius:12px; margin-top:22px; border:1px solid #2b3140; }
  pre { white-space:pre-wrap; word-break:break-word; background:#14171f; padding:15px; border-radius:10px; font-size:15px; line-height:1.5; }
  .msg { color:#66ff99; margin-top:12px; font-weight:bold; }
  .err { color:#ff7777; margin-top:12px; font-weight:bold; }
  audio { width:100%; margin-top:10px; }
  ul.filelist { list-style:none; padding:0; }
  ul.filelist li { padding:8px 0; border-bottom:1px solid #262b38; display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; }
  ul.filelist a { color:#66ccff; text-decoration:none; }
  ul.filelist a:hover { text-decoration:underline; }
  .small { color:#94a3b8; font-size:13px; }
</style>
"""


# -------------------------------------------------------------------
# ROUTE 1: Prompt Enhancer & Generator
# -------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    original_text = ""
    enhanced_text = ""
    final_output = ""
    selected_style = "romantic"
    selected_model = DEFAULT_LLM_MODEL
    save_msg = ""

    if request.method == "POST":
        action = request.form.get("action")
        selected_style = request.form.get("style", "romantic")
        selected_model = request.form.get("model", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
        text_input = request.form.get("text_input", "").strip()

        if action == "enhance" and text_input:
            original_text = text_input
            enhance_prompt = (
                f"Enhance the following text into a vivid, clear, polished description "
                f"in the style: {selected_style}. Do not change the meaning.\n\n{text_input}"
            )
            enhanced_text = call_ollama(selected_model, enhance_prompt)

        elif action == "generate" and text_input:
            enhanced_text = text_input
            generation_prompt = (
                f"Write a refined, coherent piece of text based on the following enhanced prompt "
                f"in the style: {selected_style}:\n\n{text_input}"
            )
            final_output = call_ollama(selected_model, generation_prompt)

        elif action == "save" and text_input:
            enhanced_text = text_input
            saved_name = save_text_to_file(text_input)
            save_msg = f"Saved to static/projects/{saved_name}"

    html = f"""<!DOCTYPE html>
<html>
<head><title>Esperanza's Prompt Enhancer &amp; MP3 Studio</title>{BASE_STYLE}</head>
<body>
  <h1>Esperanza's Prompt Enhancer &amp; MP3 Studio</h1>
  <div class="nav">
    <a href="/">Enhance Prompt</a>
    <a href="/create_text">Create MP3 (Kokoro ONNX)</a>
    <a href="/view_text">View Saved Text &amp; MP3s</a>
  </div>

  <form method="POST">
    <h2>Your Prompt</h2>
    <textarea name="text_input" placeholder="Write an idea or paste text to enhance...">{{{{ enhanced_text or original_text }}}}</textarea>
    <div style="margin-top:12px;">
      <label for="style">Style:</label>
      <select name="style" id="style">
        {{% for option in style_options %}}
          <option value="{{{{ option }}}}" {{% if option == selected_style %}}selected{{% endif %}}>{{{{ option }}}}</option>
        {{% endfor %}}
      </select>
      <label for="model">Ollama Model:</label>
      <input type="text" name="model" id="model" value="{{{{ selected_model }}}}" style="padding:10px;border-radius:8px;border:1px solid #333;background:#1b1f27;color:#fff;width:160px;">
    </div>
    <div>
      <button type="submit" name="action" value="enhance">Enhance</button>
      <button type="submit" name="action" value="generate">Generate</button>
      <button type="submit" name="action" value="save" class="sec">Save Text</button>
    </div>
  </form>

  {{% if save_msg %}}<div class="msg">{{{{ save_msg }}}}</div>{{% endif %}}

  {{% if final_output %}}
  <div class="box">
    <h2>Generated Text</h2>
    <pre>{{{{ final_output }}}}</pre>
    <form method="POST" action="/create_text">
      <input type="hidden" name="text_input" value="{{{{ final_output }}}}">
      <button type="submit" name="prefill" value="1">Send to Create MP3</button>
    </form>
  </div>
  {{% endif %}}
</body>
</html>"""

    return render_template_string(
        html,
        original_text=original_text,
        enhanced_text=enhanced_text,
        final_output=final_output,
        style_options=STYLE_OPTIONS,
        selected_style=selected_style,
        selected_model=selected_model,
        save_msg=save_msg,
    )


# -------------------------------------------------------------------
# ROUTE 2: Text -> MP3 (Native Kokoro ONNX, No Port 8880 Needed!)
# -------------------------------------------------------------------
@app.route("/create_text", methods=["GET", "POST"])
def create_text():
    _, voices = get_kokoro()
    generated_file = None
    error_msg = None
    selected_voice = DEFAULT_VOICE if DEFAULT_VOICE in voices else voices[0]
    selected_speed = 1.0
    text_input = ""

    if request.method == "POST":
        text_input = request.form.get("text_input", "").strip()
        selected_voice = request.form.get("voice", selected_voice)
        try:
            selected_speed = float(request.form.get("speed", "1.0"))
        except ValueError:
            selected_speed = 1.0

        # If just pre-filling from another page, don't synthesize yet
        if text_input and not request.form.get("prefill"):
            generated_file, error_msg = generate_tts_mp3(text_input, selected_voice, selected_speed)

    recent_mp3s = list_project_files(".mp3")[:12]

    html = f"""<!DOCTYPE html>
<html>
<head><title>Text -&gt; MP3 Generator (Kokoro ONNX)</title>{BASE_STYLE}</head>
<body>
  <h1>Esperanza's Text &rarr; MP3 Generator (Local Kokoro ONNX)</h1>
  <div class="nav">
    <a href="/">Enhance Prompt</a>
    <a href="/create_text">Create MP3</a>
    <a href="/view_text">View Saved Text &amp; MP3s</a>
  </div>

  <form method="POST">
    <textarea name="text_input" placeholder="Paste or type anything you want spoken into an MP3...">{{{{ text_input }}}}</textarea>
    <div style="margin-top:14px;">
      <label for="voice">Voice:</label>
      <select name="voice" id="voice">
        {{% for v in voices %}}
          <option value="{{{{ v }}}}" {{% if v == selected_voice %}}selected{{% endif %}}>{{{{ v }}}}</option>
        {{% endfor %}}
      </select>
      <label for="speed">Speed:</label>
      <input type="number" name="speed" id="speed" step="0.05" min="0.6" max="1.6" value="{{{{ '%.2f'|format(selected_speed) }}}}" style="width:80px;">
    </div>
    <button type="submit">Generate MP3</button>
  </form>

  {{% if error_msg %}}
    <div class="err">TTS Error: {{{{ error_msg }}}}</div>
  {{% endif %}}

  {{% if generated_file %}}
  <div class="box">
    <h2>Your MP3 is Ready!</h2>
    <p><strong>{{{{ generated_file }}}}</strong></p>
    <audio controls autoplay src="/play/{{{{ generated_file }}}}"></audio>
    <p style="margin-top:12px;">
      <a href="/download/{{{{ generated_file }}}}" style="color:#66ff99;font-weight:bold;">Download MP3</a>
    </p>
  </div>
  {{% endif %}}

  {{% if recent_mp3s %}}
  <div class="box">
    <h3>Recent MP3s (static/projects/)</h3>
    <ul class="filelist">
      {{% for f in recent_mp3s %}}
      <li>
        <span>{{{{ f }}}}</span>
        <span style="display:flex;gap:12px;align-items:center;">
          <audio controls preload="none" src="/play/{{{{ f }}}}" style="width:260px;height:32px;margin:0;"></audio>
          <a href="/download/{{{{ f }}}}">Download</a>
        </span>
      </li>
      {{% endfor %}}
    </ul>
  </div>
  {{% endif %}}
</body>
</html>"""

    return render_template_string(
        html,
        voices=voices,
        selected_voice=selected_voice,
        selected_speed=selected_speed,
        text_input=text_input,
        generated_file=generated_file,
        error_msg=error_msg,
        recent_mp3s=recent_mp3s,
    )


# -------------------------------------------------------------------
# ROUTE 3: Play & Download MP3s safely
# -------------------------------------------------------------------
@app.route("/play/<path:filename>")
def play_file(filename):
    safe_name = os.path.basename(filename)
    return send_from_directory(PROJECT_DIR, safe_name, as_attachment=False)


@app.route("/download/<path:filename>")
def download(filename):
    safe_name = os.path.basename(filename)
    return send_from_directory(PROJECT_DIR, safe_name, as_attachment=True)


# -------------------------------------------------------------------
# ROUTE 4: View Saved Text & MP3 Library
# -------------------------------------------------------------------
@app.route("/view_text")
def view_text():
    txt_files = list_project_files(".txt")
    mp3_files = list_project_files(".mp3")

    html = f"""<!DOCTYPE html>
<html>
<head><title>Saved Text &amp; MP3 Library</title>{BASE_STYLE}</head>
<body>
  <h1>Saved Files in static/projects/</h1>
  <div class="nav">
    <a href="/">Enhance Prompt</a>
    <a href="/create_text">Create MP3</a>
    <a href="/view_text">View Saved Text &amp; MP3s</a>
  </div>

  <div class="box">
    <h3>Text Files ({{{{ txt_files|length }}}})</h3>
    {{% if txt_files %}}
    <ul class="filelist">
      {{% for f in txt_files %}}
        <li><a href="/view/{{{{ f }}}}">{{{{ f }}}}</a></li>
      {{% endfor %}}
    </ul>
    {{% else %}}
      <p class="small">No saved .txt files yet. Save one from the Enhance Prompt tab!</p>
    {{% endif %}}
  </div>

  <div class="box">
    <h3>MP3 Audio Files ({{{{ mp3_files|length }}}})</h3>
    {{% if mp3_files %}}
    <ul class="filelist">
      {{% for f in mp3_files %}}
      <li>
        <span>{{{{ f }}}}</span>
        <span style="display:flex;gap:12px;align-items:center;">
          <audio controls preload="none" src="/play/{{{{ f }}}}" style="width:260px;height:32px;margin:0;"></audio>
          <a href="/download/{{{{ f }}}}">Download</a>
        </span>
      </li>
      {{% endfor %}}
    </ul>
    {{% else %}}
      <p class="small">No .mp3 files yet. Generate one from Create MP3!</p>
    {{% endif %}}
  </div>
</body>
</html>"""

    return render_template_string(html, txt_files=txt_files, mp3_files=mp3_files)


@app.route("/view/<path:filename>")
def view_file(filename):
    safe_name = os.path.basename(filename)
    safe_path = os.path.join(PROJECT_DIR, safe_name)
    if not os.path.isfile(safe_path):
        return "File not found", 404

    with open(safe_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    html_view = f"""<!DOCTYPE html>
<html>
<head><title>{{{{ filename }}}}</title>{BASE_STYLE}</head>
<body>
  <h1>Viewing: {{{{ filename }}}}</h1>
  <div class="nav">
    <a href="/view_text">&larr; Back to File List</a>
    <a href="/create_text">Create MP3</a>
    <a href="/">Enhance Prompt</a>
  </div>
  <div class="box">
    <pre>{{{{ content }}}}</pre>
    <form method="POST" action="/create_text">
      <input type="hidden" name="text_input" value="{{{{ content }}}}">
      <button type="submit" name="prefill" value="1">Send to Create MP3</button>
    </form>
  </div>
</body>
</html>"""

    return render_template_string(html_view, filename=safe_name, content=content)


if __name__ == "__main__":
    # Preload Kokoro ONNX at startup so first click is instant
    get_kokoro()
    print(f"[+] Serving Esperanza's Text -> MP3 Studio on http://127.0.0.1:{PORT}/", flush=True)
    print(f"[+] Project directory: {PROJECT_DIR}", flush=True)
    app.run(host="0.0.0.0", port=PORT, debug=False)
