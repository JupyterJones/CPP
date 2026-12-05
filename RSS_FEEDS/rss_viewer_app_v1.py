#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python3
"""
rss_viewer_app_v1.py — Dark-Noir Live RSS Intelligence & Comic-Seed Viewer (Flask)
===================================================================================
Serves on 0.0.0.0:5002 (PC + Phone LAN) with:
  - Live SQLite FTS5 full-text search across all stored RSS/Atom headlines
  - Category, Source, and '★ Saved for Comic' filters
  - One-click '↻ Refresh Feeds Now' + automatic background refresh every 30 minutes
  - Manage Feeds drawer (Add any RSS/Atom URL, enable/disable feeds)
  - One-click '⚡ Send to Comic DB' pushing real-world incidents straight into
    /home/jack/Desktop/CPP/AI_series.db as FRANKENSTEIN STACK story seeds!
  - Clean JSON feed endpoint (/api/latest.json) ready for staacornews.com & Discord!
"""

from __future__ import annotations

import argparse
import datetime
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request

RSS_DIR = Path(__file__).resolve().parent
CPP_DIR = RSS_DIR.parent
for p in (str(RSS_DIR), str(CPP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rss_fetcher_v1 import DEFAULT_DB, RSSArchiveDB  # noqa: E402

app = Flask(__name__)

_FETCH_LOCK = threading.Lock()
_LAST_AUTO_REFRESH: dict[str, Any] = {"at": "", "added": 0, "running": False, "results": []}
AUTO_REFRESH_MINUTES = 30


def detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def run_fetch_locked(force: bool = False) -> dict[str, Any]:
    if not _FETCH_LOCK.acquire(blocking=False):
        return {"ok": False, "busy": True, "message": "Refresh already in progress..."}
    _LAST_AUTO_REFRESH["running"] = True
    try:
        db = RSSArchiveDB(DEFAULT_DB)
        try:
            results = db.fetch_all(timeout=18, force=force)
        finally:
            db.close()
        added = sum(r["added"] for r in results)
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _LAST_AUTO_REFRESH.update({"at": now_str, "added": added, "results": results})
        return {"ok": True, "at": now_str, "added": added, "results": results}
    finally:
        _LAST_AUTO_REFRESH["running"] = False
        _FETCH_LOCK.release()


def _bg_auto_refresh_loop(interval_sec: int) -> None:
    while True:
        time.sleep(interval_sec)
        try:
            run_fetch_locked(force=False)
        except Exception:
            pass


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FRANKENSTEIN STACK — Live RSS Intel &amp; Comic Seeds</title>
  <style>
    :root {
      --bg: #05070b;
      --card: #0e1420;
      --card2: #121a2a;
      --border: rgba(148,163,184,0.16);
      --text: #eef3f9;
      --soft: #b2c0d4;
      --muted: #7888a0;
      --amber: #f59e0b;
      --amber-b: #fbbf24;
      --cyan: #38bdf8;
      --emerald: #34d399;
      --rose: #f43f5e;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background:
        radial-gradient(ellipse 65% 40% at 15% 0%, rgba(245,158,11,0.09), transparent 60%),
        radial-gradient(ellipse 60% 40% at 88% 10%, rgba(56,189,248,0.08), transparent 58%),
        var(--bg);
      color: var(--text);
      font-family: var(--sans);
      min-height: 100vh;
      line-height: 1.5;
    }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 1.25rem 1rem 3rem; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 0.9rem; padding-bottom: 1rem; border-bottom: 1px solid var(--border); margin-bottom: 1.2rem;
    }
    .brand { display: flex; align-items: center; gap: 0.7rem; }
    .badge {
      background: linear-gradient(135deg, var(--amber-b), var(--amber));
      color: #05070b; font-weight: 900; font-family: var(--mono); font-size: 0.85rem;
      padding: 0.32rem 0.55rem; border-radius: 8px;
    }
    h1 { font-size: 1.25rem; letter-spacing: 0.03em; }
    h1 span { color: var(--amber-b); }
    .sub { font-size: 0.8rem; color: var(--muted); font-family: var(--mono); }
    .head-actions { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
    .btn {
      display: inline-flex; align-items: center; gap: 0.4rem;
      padding: 0.52rem 0.9rem; border-radius: 9px; font-size: 0.82rem; font-weight: 700;
      cursor: pointer; border: 1px solid var(--border); background: var(--card); color: var(--text);
      text-decoration: none; transition: all 0.15s ease;
    }
    .btn:hover { border-color: var(--cyan); color: #fff; }
    .btn-amber {
      background: linear-gradient(135deg, var(--amber-b), var(--amber));
      color: #05070b; border-color: transparent;
    }
    .btn-amber:hover { filter: brightness(1.08); color: #05070b; }
    .btn-emerald {
      background: rgba(52,211,153,0.14); border-color: rgba(52,211,153,0.45); color: var(--emerald);
    }
    .btn-emerald:hover { background: var(--emerald); color: #05070b; }
    .btn-sm { padding: 0.36rem 0.68rem; font-size: 0.76rem; border-radius: 7px; }
    .btn.starred {
      background: rgba(245,158,11,0.18); border-color: var(--amber); color: var(--amber-b);
    }
    .btn.sent {
      background: rgba(52,211,153,0.2); border-color: var(--emerald); color: var(--emerald);
    }
    .controls {
      display: grid; grid-template-columns: 1fr auto auto; gap: 0.65rem;
      margin-bottom: 0.85rem;
    }
    @media (max-width: 760px) { .controls { grid-template-columns: 1fr; } }
    input[type="text"], input[type="url"], select {
      background: var(--card); border: 1px solid var(--border); color: var(--text);
      border-radius: 9px; padding: 0.58rem 0.85rem; font-size: 0.9rem; outline: none;
    }
    input:focus, select:focus { border-color: var(--amber); }
    .chips { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 1rem; }
    .chip {
      padding: 0.35rem 0.78rem; border-radius: 999px; font-family: var(--mono); font-size: 0.75rem;
      border: 1px solid var(--border); background: var(--card); color: var(--soft); cursor: pointer;
    }
    .chip.active { background: var(--amber); border-color: var(--amber); color: #05070b; font-weight: 800; }
    .status-bar {
      font-family: var(--mono); font-size: 0.76rem; color: var(--cyan);
      background: rgba(14,20,32,0.85); border: 1px solid var(--border);
      padding: 0.55rem 0.85rem; border-radius: 9px; margin-bottom: 1rem;
      display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.5rem;
    }
    .drawer {
      background: var(--card); border: 1px solid rgba(56,189,248,0.28); border-radius: 12px;
      padding: 1rem; margin-bottom: 1.2rem; display: none;
    }
    .drawer.open { display: block; }
    .feed-row {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 0.6rem; padding: 0.5rem 0; border-bottom: 1px solid var(--border); font-size: 0.84rem;
    }
    .feed-row:last-child { border-bottom: none; }
    .add-feed-form {
      display: grid; grid-template-columns: 1fr 1.6fr 160px auto; gap: 0.55rem; margin-top: 0.9rem;
    }
    @media (max-width: 820px) { .add-feed-form { grid-template-columns: 1fr; } }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 0.95rem; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 13px;
      padding: 1rem 1.1rem; display: flex; flex-direction: column; gap: 0.55rem;
      transition: border-color 0.16s ease, transform 0.16s ease;
    }
    .card:hover { border-color: rgba(245,158,11,0.45); transform: translateY(-1px); }
    .card-top {
      display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;
      font-family: var(--mono); font-size: 0.72rem;
    }
    .src-tag { color: var(--amber-b); font-weight: 700; text-transform: uppercase; }
    .cat-tag {
      color: var(--cyan); background: rgba(56,189,248,0.1); border: 1px solid rgba(56,189,248,0.25);
      padding: 0.14rem 0.45rem; border-radius: 6px; text-transform: uppercase;
    }
    .pub-date { color: var(--muted); font-family: var(--mono); font-size: 0.72rem; }
    .card h2 { font-size: 1.02rem; line-height: 1.32; }
    .card h2 a { color: #f8fafc; text-decoration: none; }
    .card h2 a:hover { color: var(--amber-b); text-decoration: underline; }
    .summary { font-size: 0.87rem; color: var(--soft); flex: 1; }
    .card-actions { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.35rem; }
    .empty { text-align: center; padding: 3rem 1rem; color: var(--muted); font-family: var(--mono); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <span class="badge">RSS</span>
        <div>
          <h1>FRANKENSTEIN <span>INTEL FEED</span></h1>
          <div class="sub">Live Cyber, Outage &amp; AI Problems &bull; Auto-refresh every {{ auto_min }}m</div>
        </div>
      </div>
      <div class="head-actions">
        <button class="btn btn-amber" id="btnRefresh" onclick="refreshFeeds(false)">&#8635; Refresh Feeds Now</button>
        <button class="btn" onclick="toggleDrawer()">&#9881; Manage Feeds</button>
        <a class="btn" href="/api/latest.json" target="_blank">JSON Feed</a>
      </div>
    </header>

    <div class="drawer" id="feedDrawer">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.6rem;">
        <strong style="color:var(--cyan);font-family:var(--mono);font-size:0.85rem;">SUBSCRIBED FEEDS (./RSS_FEEDS/feeds.json)</strong>
        <button class="btn btn-sm" onclick="refreshFeeds(true)">Force Full Re-Fetch</button>
      </div>
      <div id="feedList">Loading feeds...</div>
      <form class="add-feed-form" onsubmit="addFeed(event)">
        <input type="text" id="newName" placeholder="Feed Name (e.g. CISA Alerts)" required />
        <input type="url" id="newUrl" placeholder="https://example.com/rss.xml" required />
        <select id="newCat">
          <option value="cybersecurity">cybersecurity</option>
          <option value="outages">outages</option>
          <option value="ai-security">ai-security</option>
          <option value="ai-tech">ai-tech</option>
          <option value="world">world</option>
        </select>
        <button class="btn btn-amber" type="submit">+ Add Feed</button>
      </form>
    </div>

    <div class="controls">
      <input type="text" id="searchBox" placeholder="Search live problems (e.g. outage, quantum, zero-day, patch, AI, payroll)..." oninput="debouncedLoad()" />
      <select id="feedSelect" onchange="loadItems()">
        <option value="all">All Sources</option>
      </select>
      <select id="limitSelect" onchange="loadItems()">
        <option value="60">Show 60</option>
        <option value="120">Show 120</option>
        <option value="250">Show 250</option>
      </select>
    </div>

    <div class="chips" id="catChips">
      <button class="chip active" data-cat="all" onclick="pickCat(this)">All</button>
      <button class="chip" data-cat="cybersecurity" onclick="pickCat(this)">Cybersecurity</button>
      <button class="chip" data-cat="outages" onclick="pickCat(this)">Outages</button>
      <button class="chip" data-cat="ai-security" onclick="pickCat(this)">AI Security</button>
      <button class="chip" data-cat="ai-tech" onclick="pickCat(this)">AI &amp; Tech</button>
      <button class="chip" data-cat="starred" onclick="pickCat(this)">&#9733; Saved for Comic</button>
    </div>

    <div class="status-bar">
      <span id="statusLeft">Loading live headlines...</span>
      <span id="statusRight"></span>
    </div>

    <div class="grid" id="itemsGrid"></div>
  </div>

<script>
let activeCat = "all";
let timer = null;

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function fmtDate(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  } catch (_) { return iso.slice(0, 16); }
}

function toggleDrawer() {
  document.getElementById("feedDrawer").classList.toggle("open");
}

function pickCat(el) {
  document.querySelectorAll("#catChips .chip").forEach(c => c.classList.remove("active"));
  el.classList.add("active");
  activeCat = el.getAttribute("data-cat");
  loadItems();
}

function debouncedLoad() {
  clearTimeout(timer);
  timer = setTimeout(loadItems, 220);
}

async function loadFeeds() {
  const res = await fetch("/api/feeds");
  const data = await res.json();
  const sel = document.getElementById("feedSelect");
  const cur = sel.value;
  sel.innerHTML = '<option value="all">All Sources (' + data.feeds.length + ')</option>' +
    data.feeds.map(f => `<option value="${esc(f.id)}">${esc(f.name)} (${f.item_count})</option>`).join("");
  if (cur) sel.value = cur;

  document.getElementById("feedList").innerHTML = data.feeds.map(f => `
    <div class="feed-row">
      <div>
        <strong>${esc(f.name)}</strong>
        <span style="color:var(--cyan);font-family:var(--mono);font-size:0.74rem;margin-left:0.4rem;">[${esc(f.category)}]</span>
        <div style="color:var(--muted);font-family:var(--mono);font-size:0.72rem;">${esc(f.url)}</div>
        <div style="color:var(--emerald);font-family:var(--mono);font-size:0.72rem;">${esc(f.last_status || "Not fetched yet")} &bull; ${f.item_count} stored</div>
      </div>
      <button class="btn btn-sm" onclick="toggleFeed('${esc(f.id)}', ${f.enabled ? 'false' : 'true'})">
        ${f.enabled ? 'Disable' : 'Enable'}
      </button>
    </div>
  `).join("");

  if (data.last_refresh && data.last_refresh.at) {
    document.getElementById("statusRight").textContent = "Last refresh: " + data.last_refresh.at + " (+" + data.last_refresh.added + " new)";
  }
}

async function loadItems() {
  const q = document.getElementById("searchBox").value.trim();
  const feed = document.getElementById("feedSelect").value;
  const limit = document.getElementById("limitSelect").value;
  const starred = activeCat === "starred" ? "1" : "0";
  const cat = activeCat === "starred" ? "all" : activeCat;

  const url = `/api/items?q=${encodeURIComponent(q)}&category=${encodeURIComponent(cat)}&feed_id=${encodeURIComponent(feed)}&starred=${starred}&limit=${limit}`;
  const res = await fetch(url);
  const data = await res.json();
  document.getElementById("statusLeft").textContent = `Showing ${data.items.length} headlines` + (q ? ` matching "${q}"` : "");

  const grid = document.getElementById("itemsGrid");
  if (!data.items.length) {
    grid.innerHTML = '<div class="empty">No matching headlines yet. Click "Refresh Feeds Now" above!</div>';
    return;
  }

  grid.innerHTML = data.items.map(it => `
    <article class="card">
      <div class="card-top">
        <span class="src-tag">${esc(it.feed_name)}</span>
        <span class="cat-tag">${esc(it.feed_category)}</span>
      </div>
      <div class="pub-date">${esc(fmtDate(it.published_at))}</div>
      <h2><a href="${esc(it.link)}" target="_blank" rel="noopener">${esc(it.title)}</a></h2>
      <p class="summary">${esc(it.summary)}</p>
      <div class="card-actions">
        <a class="btn btn-sm" href="${esc(it.link)}" target="_blank" rel="noopener">Read Article &#8599;</a>
        <button class="btn btn-sm ${it.starred ? 'starred' : ''}" onclick="toggleStar(${it.id}, ${it.starred ? 'false' : 'true'})">
          ${it.starred ? '&#9733; Saved' : '&#9734; Save for Comic'}
        </button>
        <button class="btn btn-sm ${it.sent_to_comic ? 'sent' : 'btn-emerald'}" onclick="sendToComic(${it.id}, this)">
          ${it.sent_to_comic ? '&#10003; In Comic DB' : '&#9889; Send to Comic DB'}
        </button>
      </div>
    </article>
  `).join("");
}

async function refreshFeeds(force) {
  const btn = document.getElementById("btnRefresh");
  btn.disabled = true;
  btn.textContent = "Fetching live feeds...";
  try {
    const res = await fetch("/api/refresh", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ force })
    });
    const data = await res.json();
    if (data.ok) {
      document.getElementById("statusRight").textContent = `Refreshed ${data.at} (+${data.added} new)`;
    } else {
      document.getElementById("statusRight").textContent = data.message || "Refresh busy";
    }
    await loadFeeds();
    await loadItems();
  } finally {
    btn.disabled = false;
    btn.textContent = "↻ Refresh Feeds Now";
  }
}

async function toggleStar(id, starred) {
  await fetch("/api/star", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ id, starred })
  });
  await loadItems();
}

async function sendToComic(id, btn) {
  btn.disabled = true;
  btn.textContent = "Saving...";
  const res = await fetch("/api/send-to-comic", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ id })
  });
  const data = await res.json();
  if (data.ok) {
    btn.classList.add("sent");
    btn.textContent = "✓ In Comic DB";
    await loadItems();
  } else {
    alert(data.error || "Could not send to AI_series.db");
    btn.disabled = false;
  }
}

async function addFeed(e) {
  e.preventDefault();
  const name = document.getElementById("newName").value.trim();
  const url = document.getElementById("newUrl").value.trim();
  const category = document.getElementById("newCat").value;
  const res = await fetch("/api/feeds", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ name, url, category })
  });
  const data = await res.json();
  if (!data.ok) {
    alert(data.error || "Could not add feed");
    return;
  }
  document.getElementById("newName").value = "";
  document.getElementById("newUrl").value = "";
  await loadFeeds();
  await loadItems();
}

async function toggleFeed(id, enabled) {
  await fetch("/api/feeds/toggle", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ id, enabled })
  });
  await loadFeeds();
}

loadFeeds().then(loadItems);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, auto_min=AUTO_REFRESH_MINUTES)


@app.route("/api/feeds", methods=["GET"])
def api_get_feeds():
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        db.sync_feeds_from_json()
        return jsonify({"ok": True, "feeds": db.get_feeds(), "last_refresh": _LAST_AUTO_REFRESH})
    finally:
        db.close()


@app.route("/api/feeds", methods=["POST"])
def api_add_feed():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name") or "").strip()
    url = str(data.get("url") or "").strip()
    cat = str(data.get("category") or "cybersecurity").strip()
    if not name or not url.startswith(("http://", "https://")):
        return jsonify({"ok": False, "error": "Provide a valid feed name and http(s) URL."}), 400
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        feed = db.add_feed(name, url, cat)
        fetch_res = db.fetch_single_feed(feed, timeout=18, force=True)
        db.rebuild_fts()
        db.export_latest_json()
        return jsonify({"ok": True, "feed": feed, "fetch": fetch_res})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    finally:
        db.close()


@app.route("/api/feeds/toggle", methods=["POST"])
def api_toggle_feed():
    data = request.get_json(silent=True) or {}
    fid = str(data.get("id") or "").strip()
    enabled = bool(data.get("enabled", True))
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        db.toggle_feed(fid, enabled)
        return jsonify({"ok": True})
    finally:
        db.close()


@app.route("/api/items", methods=["GET"])
def api_items():
    q = request.args.get("q", "")
    category = request.args.get("category", "all")
    feed_id = request.args.get("feed_id", "all")
    starred = request.args.get("starred", "0") == "1"
    limit = min(300, max(1, int(request.args.get("limit", "60"))))
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        items = db.query_items(q=q, category=category, feed_id=feed_id, starred_only=starred, limit=limit)
        return jsonify({"ok": True, "items": items})
    finally:
        db.close()


@app.route("/api/latest.json", methods=["GET"])
def api_latest_json():
    limit = min(200, max(1, int(request.args.get("limit", "80"))))
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        return jsonify(
            {
                "updated_at": _LAST_AUTO_REFRESH.get("at") or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "feeds": db.get_feeds(),
                "items": db.query_items(limit=limit),
            }
        )
    finally:
        db.close()


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", False))
    return jsonify(run_fetch_locked(force=force))


@app.route("/api/star", methods=["POST"])
def api_star():
    data = request.get_json(silent=True) or {}
    item_id = int(data.get("id", 0))
    starred = bool(data.get("starred", True))
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        item = db.set_starred(item_id, starred)
        return jsonify({"ok": item is not None, "item": item})
    finally:
        db.close()


@app.route("/api/send-to-comic", methods=["POST"])
def api_send_to_comic():
    data = request.get_json(silent=True) or {}
    item_id = int(data.get("id", 0))
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        item = db.mark_sent_to_comic(item_id)
        if not item:
            return jsonify({"ok": False, "error": "Item not found"}), 404
    finally:
        db.close()

    try:
        from AI_series_db import DEFAULT_JSON, SeriesDB
        sdb = SeriesDB()
        try:
            note = (
                f"[LIVE RSS SEED | {item['feed_name']} | {item['published_at'][:10]}] "
                f"{item['title']} — {item['summary']} ({item['link']})"
            )
            sdb.add_continuity_event("director_note", note, issue_number=0)
            sdb.export_to_json(DEFAULT_JSON, backup=True)
        finally:
            sdb.close()
        return jsonify({"ok": True, "item": item})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def main() -> int:
    global AUTO_REFRESH_MINUTES
    p = argparse.ArgumentParser(description="FRANKENSTEIN STACK Live RSS Intel Flask Viewer")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5002)
    p.add_argument("--interval-min", type=int, default=AUTO_REFRESH_MINUTES)
    p.add_argument("--no-startup-fetch", action="store_true")
    args = p.parse_args()

    AUTO_REFRESH_MINUTES = max(5, args.interval_min)

    if not args.no_startup_fetch:
        threading.Thread(target=run_fetch_locked, kwargs={"force": False}, daemon=True).start()

    threading.Thread(
        target=_bg_auto_refresh_loop,
        args=(AUTO_REFRESH_MINUTES * 60,),
        daemon=True,
    ).start()

    lan_ip = detect_lan_ip()
    print("=" * 68, flush=True)
    print(f"  FRANKENSTEIN RSS INTEL VIEWER v1 LIVE", flush=True)
    print(f"  Local PC : http://127.0.0.1:{args.port}/", flush=True)
    print(f"  Phone LAN: http://{lan_ip}:{args.port}/", flush=True)
    print(f"  JSON API : http://{lan_ip}:{args.port}/api/latest.json", flush=True)
    print(f"  Auto-Sync: every {AUTO_REFRESH_MINUTES} minutes -> {DEFAULT_DB}", flush=True)
    print("=" * 68, flush=True)

    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
