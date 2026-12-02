#!/usr/bin/env python3
"""
FLUX.2-klein Studio Proxy & Auto-Save Server (v1)
- Serves flux2_ui_v4.html at http://127.0.0.1:1234/
- Proxies /sdcpp/*, /v1/*, /sdapi/* to sd-server (default http://127.0.0.1:1235)
- Auto-saves generated images + metadata-*.json into novel_images/
- Serves saved gallery & image files under /api/gallery and /novel_images/
"""

import base64
import datetime
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HOST = os.environ.get("STUDIO_HOST", "127.0.0.1")
PORT = int(os.environ.get("STUDIO_PORT", "1234"))
SD_UPSTREAM = os.environ.get("SD_UPSTREAM", "http://127.0.0.1:1235").rstrip("/")
BASE_DIR = Path(__file__).resolve().parent
UI_HTML = Path(os.environ.get("UI_HTML", str(BASE_DIR / "flux2_ui_v4.html")))
SAVE_DIR = Path(os.environ.get("NOVEL_IMAGES_DIR", str(BASE_DIR / "novel_images")))
SAVE_DIR.mkdir(parents=True, exist_ok=True)

_save_lock = threading.Lock()
_seq_counter = 0


def next_stem() -> str:
    global _seq_counter
    with _save_lock:
        _seq_counter += 1
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{ts}_{_seq_counter:03d}"


def load_gallery(limit: int = 60):
    items = []
    if not SAVE_DIR.exists():
        return items
    meta_files = sorted(
        SAVE_DIR.glob("metadata-*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for mf in meta_files[:limit]:
        try:
            with mf.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            img_name = meta.get("image_file")
            if not img_name:
                continue
            img_path = SAVE_DIR / img_name
            if not img_path.is_file():
                continue
            meta["image_url"] = f"/novel_images/{img_name}"
            meta["metadata_url"] = f"/novel_images/{mf.name}"
            items.append(meta)
        except Exception:
            continue
    return items


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[studio] {self.address_string()} - {fmt % args}\n")

    def _send_bytes(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj):
        self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_OPTIONS(self):
        self._send_bytes(204, b"", "text/plain")

    def _proxy(self, method: str):
        url = f"{SD_UPSTREAM}{self.path}"
        body = None
        headers = {}
        cl = self.headers.get("Content-Length")
        if cl:
            body = self.rfile.read(int(cl))
        ct = self.headers.get("Content-Type")
        if ct:
            headers["Content-Type"] = ct
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = resp.read()
                resp_ct = resp.headers.get("Content-Type", "application/json")
                self._send_bytes(resp.status, data, resp_ct)
        except urllib.error.HTTPError as e:
            data = e.read()
            resp_ct = e.headers.get("Content-Type", "application/json")
            self._send_bytes(e.code, data, resp_ct)
        except Exception as e:
            self._send_json(502, {"error": f"Upstream sd-server error: {e}"})

    def do_GET(self):
        path_only = self.path.split("?", 1)[0]

        if path_only in ("/", "/index.html"):
            if not UI_HTML.is_file():
                self._send_bytes(500, b"Missing UI HTML file", "text/plain")
                return
            self._send_bytes(200, UI_HTML.read_bytes(), "text/html; charset=utf-8")
            return

        if path_only == "/api/gallery":
            self._send_json(200, {"save_dir": str(SAVE_DIR), "items": load_gallery()})
            return

        if path_only.startswith("/novel_images/"):
            rel = unquote(path_only[len("/novel_images/"):])
            if "/" in rel or "\\" in rel or ".." in rel:
                self._send_bytes(400, b"Invalid filename", "text/plain")
                return
            target = SAVE_DIR / rel
            if not target.is_file():
                self._send_bytes(404, b"Not found", "text/plain")
                return
            ext = target.suffix.lower()
            ct = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
                ".json": "application/json; charset=utf-8",
            }.get(ext, "application/octet-stream")
            self._send_bytes(200, target.read_bytes(), ct)
            return

        if path_only.startswith(("/sdcpp/", "/v1/", "/sdapi/")):
            self._proxy("GET")
            return

        self._send_bytes(404, b"Not found", "text/plain")

    def do_POST(self):
        path_only = self.path.split("?", 1)[0]

        if path_only == "/api/save":
            try:
                cl = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(cl)
                payload = json.loads(raw.decode("utf-8"))

                b64 = payload.get("b64_json", "")
                if "," in b64 and b64.startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                img_bytes = base64.b64decode(b64)

                fmt = (payload.get("output_format") or "png").lower()
                if fmt not in ("png", "jpg", "jpeg", "webp"):
                    fmt = "png"

                SAVE_DIR.mkdir(parents=True, exist_ok=True)
                stem = next_stem()
                img_name = f"image-{stem}.{fmt}"
                meta_name = f"metadata-{stem}.json"

                img_path = SAVE_DIR / img_name
                meta_path = SAVE_DIR / meta_name

                img_path.write_bytes(img_bytes)

                metadata = {
                    "image_file": img_name,
                    "metadata_file": meta_name,
                    "image_path": str(img_path),
                    "metadata_path": str(meta_path),
                    "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                    "model": "FLUX.2-klein-4B (Q4_0) + Qwen3-4B (Q4_K_M) + FLUX.2-small-decoder",
                    "backend": "Vulkan0 (AMD Radeon Vega 11)",
                    "prompt": payload.get("prompt", ""),
                    "width": payload.get("width"),
                    "height": payload.get("height"),
                    "steps": payload.get("steps"),
                    "cfg_scale": payload.get("cfg_scale"),
                    "seed": payload.get("seed"),
                    "batch_count": payload.get("batch_count", 1),
                    "batch_index": payload.get("batch_index", 0),
                    "has_reference_image": bool(payload.get("has_reference_image", False)),
                    "elapsed_seconds": payload.get("elapsed_seconds"),
                    "job_id": payload.get("job_id"),
                    "output_format": fmt,
                    "file_size_bytes": len(img_bytes),
                }
                meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

                metadata["image_url"] = f"/novel_images/{img_name}"
                metadata["metadata_url"] = f"/novel_images/{meta_name}"
                self._send_json(200, {"ok": True, "saved": metadata})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path_only.startswith(("/sdcpp/", "/v1/", "/sdapi/")):
            self._proxy("POST")
            return

        self._send_bytes(404, b"Not found", "text/plain")


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main():
    server = ReusableThreadingHTTPServer((HOST, PORT), StudioHandler)
    print(f"[studio] FLUX.2-klein Studio listening on http://{HOST}:{PORT}/", flush=True)
    print(f"[studio] Upstream sd-server: {SD_UPSTREAM}", flush=True)
    print(f"[studio] Auto-save directory: {SAVE_DIR}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
