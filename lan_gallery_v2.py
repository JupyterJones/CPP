#!/usr/bin/env python3
"""
lan_gallery_v2.py — Mobile-Friendly LAN Image & Video Server for novel_images/
==============================================================================
Serves images (.png, .jpg, .webp) AND videos (.mp4, .webm, .mov) from
/home/jack/Desktop/CPP/novel_images/ over LAN on port 5000, with full
HTTP Range streaming so phones (Android & iOS) play/scrub MP4s smoothly
and save them with one tap.

Usage:
  ./lan_gallery_v2.py
  PORT=5000 ./lan_gallery_v2.py
"""

import html
import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "5000"))
BASE_DIR = Path(__file__).resolve().parent
MEDIA_DIR = Path(os.environ.get("IMAGE_DIR", str(BASE_DIR / "novel_images")))
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".webm", ".mov"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS

MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
}


def fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / 1024:.0f} KB"


def list_media():
    if not MEDIA_DIR.exists():
        return []
    files = [
        p for p in MEDIA_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in MEDIA_EXTS
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for p in files:
        ext = p.suffix.lower()
        kind = "video" if ext in VIDEO_EXTS else "image"
        prompt = ""
        seed = ""
        size_str = fmt_size(p.stat().st_size)
        stem = p.stem
        for meta_name in (
            (stem.replace("image-", "metadata-", 1) + ".json") if stem.startswith("image-") else "",
            f"metadata-{stem}.json",
            f"{stem}.json",
        ):
            if not meta_name:
                continue
            meta_path = MEDIA_DIR / meta_name
            if meta_path.is_file():
                try:
                    m = json.loads(meta_path.read_text(encoding="utf-8"))
                    prompt = str(m.get("prompt", ""))
                    seed = str(m.get("seed", ""))
                except Exception:
                    pass
                break
        items.append({
            "name": p.name,
            "kind": kind,
            "prompt": prompt,
            "seed": seed,
            "size": size_str,
        })
    return items


def render_page(items) -> bytes:
    n_vid = sum(1 for x in items if x["kind"] == "video")
    n_img = len(items) - n_vid

    cards = []
    for it in items:
        name = it["name"]
        kind = it["kind"]
        qname = quote(name)
        ename = html.escape(name)
        eprompt = html.escape(it["prompt"])
        eseed = html.escape(it["seed"])
        esize = html.escape(it["size"])

        if kind == "video":
            media_html = f"""
          <div class="media-wrap">
            <span class="badge vid">🎬 MP4 VIDEO</span>
            <video controls playsinline preload="metadata" src="/media/{qname}"></video>
          </div>"""
            view_btn = f'<a class="btn view" href="/media/{qname}" target="_blank">▶ Open Video</a>'
        else:
            media_html = f"""
          <a href="/media/{qname}" target="_blank" class="img-link">
            <img loading="lazy" src="/media/{qname}" alt="{ename}" />
          </a>"""
            view_btn = f'<a class="btn view" href="/media/{qname}" target="_blank">🔍 Full Size</a>'

        cards.append(f"""
        <div class="card" data-kind="{kind}">
          {media_html}
          <div class="info">
            <div class="name">{ename} <span class="meta">({esize}{(' · Seed ' + eseed) if eseed else ''})</span></div>
            {f'<div class="prompt">{eprompt}</div>' if eprompt else ''}
            <div class="btns">
              <a class="btn save" href="/download/{qname}" download="{ename}">⬇ Save to Phone</a>
              {view_btn}
            </div>
          </div>
        </div>""")

    body_html = "\n".join(cards) if cards else '<p class="empty">No images or videos in novel_images/ yet.</p>'

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Novel Media — Phone Gallery</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: #0f1117;
    color: #e6ebf5;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 10;
    background: #171b24;
    border-bottom: 1px solid #2a3142;
    padding: 12px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }}
  header h1 {{ margin: 0; font-size: 16px; }}
  .count {{ font-size: 12px; color: #93a0b8; }}
  .controls {{
    display: flex;
    gap: 6px;
    align-items: center;
  }}
  .tab {{
    background: #232a3a;
    color: #cbd5e1;
    border: 1px solid #323c52;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
  }}
  .tab.active {{
    background: #6c8cff;
    color: #0b0e14;
    border-color: #6c8cff;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(270px, 1fr));
    gap: 14px;
    padding: 14px;
    max-width: 1400px;
    margin: 0 auto;
  }}
  .card {{
    background: #171b24;
    border: 1px solid #2a3142;
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .card.hidden {{ display: none; }}
  .img-link, .media-wrap {{
    display: block;
    background: #0b0d12;
    position: relative;
  }}
  .badge.vid {{
    position: absolute;
    top: 8px;
    left: 8px;
    z-index: 2;
    background: rgba(15, 17, 23, 0.85);
    color: #fbbf24;
    border: 1px solid #fbbf24;
    border-radius: 6px;
    padding: 3px 7px;
    font-size: 11px;
    font-weight: 700;
    pointer-events: none;
  }}
  .card img, .card video {{
    width: 100%;
    height: auto;
    max-height: 460px;
    display: block;
    background: #000;
  }}
  .info {{
    padding: 10px 12px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .name {{ font-size: 12px; font-weight: 600; word-break: break-all; }}
  .meta {{ color: #93a0b8; font-weight: 400; }}
  .prompt {{
    font-size: 12px;
    color: #b7c2d6;
    line-height: 1.35;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }}
  .btns {{ display: flex; gap: 8px; margin-top: 2px; }}
  .btn {{
    flex: 1;
    text-align: center;
    text-decoration: none;
    padding: 9px 10px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 700;
  }}
  .btn.save {{ background: #4ade80; color: #0b1410; }}
  .btn.view {{ background: #232a3a; color: #e6ebf5; border: 1px solid #323c52; }}
  .empty {{ text-align: center; color: #93a0b8; padding: 40px 20px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Novel Images & Videos</h1>
    <div class="count">{n_vid} video{"s" if n_vid != 1 else ""} · {n_img} image{"s" if n_img != 1 else ""} · newest first</div>
  </div>
  <div class="controls">
    <button class="tab active" onclick="filterKind('all', this)">All</button>
    <button class="tab" onclick="filterKind('video', this)">🎬 Videos ({n_vid})</button>
    <button class="tab" onclick="filterKind('image', this)">🖼 Images ({n_img})</button>
    <button class="tab" onclick="location.reload()">↻</button>
  </div>
</header>
<div class="grid">
{body_html}
</div>
<script>
function filterKind(kind, btn) {{
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    c.classList.toggle('hidden', kind !== 'all' && c.dataset.kind !== kind);
  }});
}}
</script>
</body>
</html>"""
    return page.encode("utf-8")


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


class GalleryHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[lan-gallery] {self.address_string()} - {fmt % args}\n")

    def _serve_file(self, rel_name: str, as_attachment: bool):
        name = unquote(rel_name)
        if "/" in name or "\\" in name or ".." in name:
            self.send_error(400, "Invalid filename")
            return
        target = MEDIA_DIR / name
        if not target.is_file():
            self.send_error(404, "Not found")
            return

        file_size = target.stat().st_size
        ct = MIME_MAP.get(target.suffix.lower(), "application/octet-stream")
        range_hdr = self.headers.get("Range")

        start, end = 0, file_size - 1
        partial = False
        if range_hdr and not as_attachment:
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
            if m:
                s_str, e_str = m.group(1), m.group(2)
                if s_str:
                    start = int(s_str)
                    end = int(e_str) if e_str else file_size - 1
                elif e_str:
                    length = int(e_str)
                    start = max(0, file_size - length)
                    end = file_size - 1
                if start >= file_size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                partial = True

        chunk_len = (end - start) + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", ct)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(chunk_len))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        if as_attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()

        try:
            with target.open("rb") as f:
                f.seek(start)
                remaining = chunk_len
                while remaining > 0:
                    buf = f.read(min(256 * 1024, remaining))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    remaining -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path_only = self.path.split("?", 1)[0]
        if path_only in ("/", "/index.html"):
            body = render_page(list_media())
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path_only.startswith("/media/"):
            self._serve_file(path_only[len("/media/"):], as_attachment=False)
            return
        if path_only.startswith("/img/"):
            self._serve_file(path_only[len("/img/"):], as_attachment=False)
            return
        if path_only.startswith("/download/"):
            self._serve_file(path_only[len("/download/"):], as_attachment=True)
            return
        self.send_error(404, "Not found")


def main():
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    server = ReusableHTTPServer((HOST, PORT), GalleryHandler)
    print("================================================================", flush=True)
    print("  Novel Images & Videos LAN Gallery (v2)", flush=True)
    print(f"  Listening on: http://{HOST}:{PORT}/", flush=True)
    print(f"  Directory:    {MEDIA_DIR}", flush=True)
    print(f"  Open http://<THIS_PC_LAN_IP>:{PORT}/ on your phone!", flush=True)
    print("  Press Ctrl+C to stop.", flush=True)
    print("================================================================", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
