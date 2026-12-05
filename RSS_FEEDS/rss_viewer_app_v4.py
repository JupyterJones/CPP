#!/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python3
"""
rss_viewer_app_v4.py — Human-Edited RSS Intel & Brief Studio (Red-Glow Used Tracking)
======================================================================================
v4 upgrade (v3 archived to ./versions/rss_viewer_app_v3.py):
  - Pulsing crimson-red glow indicator button ('● USED IN ISSUE #08') on every article
    and Human Brief that has already been used in a comic/post.
  - Automatic exclusion of used items from future issue queues (/api/briefs?unused=1)
    plus a one-click 'Hide Used' toggle chip while browsing headlines.
  - Manual Mark Used / Undo button (/api/mark-used) right on each card.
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

from rss_fetcher_v3 import DEFAULT_DB, RSSArchiveDB  # noqa: E402

app = Flask(__name__)

_FETCH_LOCK = threading.Lock()
_LAST_AUTO_REFRESH: dict[str, Any] = {"at": "", "added": 0, "running": False, "results": []}
AUTO_REFRESH_HOURS = 12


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
        return {"ok": False, "busy": True, "message": "Check already in progress..."}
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
  <title>FRANKENSTEIN STACK — Live RSS Intel &amp; Human Brief Editor</title>
  <style>
    :root {
      --bg: #05070b;
      --card: #0e1420;
      --card2: #121a2a;
      --border: rgba(148,163,184,0.18);
      --text: #eef3f9;
      --soft: #c4d0e0;
      --muted: #7e8ea6;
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
      line-height: 1.55;
    }
    .wrap { max-width: 1200px; margin: 0 auto; padding: 1.25rem 1rem 3rem; }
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
      background: rgba(52,211,153,0.14); border-color: rgba(52,211,153,0.48); color: var(--emerald);
    }
    .btn-emerald:hover { background: var(--emerald); color: #05070b; }
    .btn-cyan {
      background: rgba(56,189,248,0.14); border-color: rgba(56,189,248,0.45); color: var(--cyan);
    }
    .btn-cyan:hover { background: var(--cyan); color: #05070b; }
    .btn-danger {
      background: rgba(244,63,94,0.12); border-color: rgba(244,63,94,0.45); color: #fda4af;
    }
    .btn-danger:hover { background: var(--rose); color: #fff; }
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
    input[type="text"], input[type="url"], select, textarea {
      background: var(--card); border: 1px solid var(--border); color: var(--text);
      border-radius: 9px; padding: 0.58rem 0.85rem; font-size: 0.9rem; outline: none;
      font-family: var(--sans);
    }
    textarea { width: 100%; resize: vertical; line-height: 1.55; }
    input:focus, select:focus, textarea:focus { border-color: var(--amber); }
    .chips { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 1rem; }
    .chip {
      padding: 0.35rem 0.78rem; border-radius: 999px; font-family: var(--mono); font-size: 0.75rem;
      border: 1px solid var(--border); background: var(--card); color: var(--soft); cursor: pointer;
    }
    .chip.active { background: var(--amber); border-color: var(--amber); color: #05070b; font-weight: 800; }
    .chip.briefs-chip { border-color: rgba(52,211,153,0.42); color: var(--emerald); }
    .chip.briefs-chip.active { background: var(--emerald); border-color: var(--emerald); color: #05070b; }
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
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(350px, 1fr)); gap: 0.95rem; }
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
    .summary {
      font-size: 0.87rem; color: var(--soft); flex: 1;
      max-height: 11.5em; overflow-y: auto; padding-right: 0.2rem;
    }
    .jack-note-box {
      background: rgba(245,158,11,0.08); border-left: 3px solid var(--amber);
      padding: 0.5rem 0.7rem; border-radius: 6px; font-size: 0.84rem; color: #fef3c7;
    }
    .card-actions { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.35rem; }
    .card.used-card {
      border-color: rgba(244,63,94,0.55);
      background: linear-gradient(180deg, rgba(45,12,20,0.55), var(--card));
    }
    .used-glow-btn {
      display: inline-flex; align-items: center; gap: 0.42rem;
      padding: 0.34rem 0.72rem; border-radius: 999px;
      font-family: var(--mono); font-size: 0.72rem; font-weight: 800; letter-spacing: 0.04em;
      color: #ffe4e6; background: rgba(225,29,72,0.28);
      border: 1px solid #f43f5e; cursor: pointer;
      box-shadow: 0 0 12px rgba(244,63,94,0.55), inset 0 0 8px rgba(244,63,94,0.25);
      animation: redGlowPulse 2.1s ease-in-out infinite;
    }
    .used-glow-btn:hover { background: #e11d48; color: #fff; }
    .used-dot {
      width: 8px; height: 8px; border-radius: 50%; background: #fb7185;
      box-shadow: 0 0 8px #f43f5e, 0 0 14px #f43f5e;
    }
    @keyframes redGlowPulse {
      0%, 100% { box-shadow: 0 0 8px rgba(244,63,94,0.45), inset 0 0 6px rgba(244,63,94,0.2); }
      50% { box-shadow: 0 0 18px rgba(244,63,94,0.85), inset 0 0 10px rgba(244,63,94,0.38); }
    }
    .chip.hide-used-chip { border-color: rgba(244,63,94,0.42); color: #fda4af; margin-left: auto; }
    .chip.hide-used-chip.active { background: #e11d48; border-color: #f43f5e; color: #fff; }

    .empty { text-align: center; padding: 3rem 1rem; color: var(--muted); font-family: var(--mono); grid-column: 1 / -1; }

    /* Pagination */
    .pager {
      display: flex; flex-wrap: wrap; justify-content: center; align-items: center;
      gap: 0.4rem; margin: 1.1rem 0;
    }
    .pager-btn {
      min-width: 36px; padding: 0.42rem 0.72rem; border-radius: 8px;
      font-family: var(--mono); font-size: 0.78rem; font-weight: 700;
      border: 1px solid var(--border); background: var(--card); color: var(--soft);
      cursor: pointer; transition: all 0.14s ease;
    }
    .pager-btn:hover:not(:disabled) { border-color: var(--cyan); color: #fff; }
    .pager-btn.active { background: var(--amber); border-color: var(--amber); color: #05070b; }
    .pager-btn:disabled { opacity: 0.35; cursor: not-allowed; }
    .pager-info { font-family: var(--mono); font-size: 0.76rem; color: var(--muted); margin: 0 0.45rem; }

    /* View & Edit Modal */
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(3, 5, 10, 0.82); backdrop-filter: blur(4px);
      display: none; align-items: center; justify-content: center; padding: 1rem; z-index: 999;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      width: 100%; max-width: 780px; max-height: 92vh; overflow-y: auto;
      background: #0b111c; border: 1px solid rgba(245,158,11,0.45); border-radius: 16px;
      padding: 1.3rem 1.4rem; box-shadow: 0 28px 80px rgba(0,0,0,0.8);
      display: flex; flex-direction: column; gap: 0.9rem;
    }
    .modal-head {
      display: flex; justify-content: space-between; align-items: flex-start; gap: 0.8rem;
      border-bottom: 1px solid var(--border); padding-bottom: 0.7rem;
    }
    .modal-head h3 { font-size: 1.1rem; color: var(--amber-b); }
    .modal-meta { font-family: var(--mono); font-size: 0.76rem; color: var(--cyan); margin-top: 0.25rem; }
    .modal-meta a { color: var(--amber-b); }
    .field label {
      display: block; font-family: var(--mono); font-size: 0.74rem; color: var(--cyan);
      text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.32rem;
    }
    .modal-foot {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.6rem;
      border-top: 1px solid var(--border); padding-top: 0.85rem;
    }
    .modal-status { font-family: var(--mono); font-size: 0.78rem; color: var(--emerald); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <span class="badge">RSS v4</span>
        <div>
          <h1>FRANKENSTEIN <span>INTEL &amp; BRIEF STUDIO</span></h1>
          <div class="sub">Full Untruncated Feeds &bull; Auto-check every {{ auto_hours }}h or Check On Demand</div>
        </div>
      </div>
      <div class="head-actions">
        <button class="btn btn-amber" id="btnRefresh" onclick="refreshFeeds(false)">&#8635; Check On Demand</button>
        <button class="btn" onclick="toggleDrawer()">&#9881; Manage Feeds</button>
        <a class="btn" href="/api/briefs" target="_blank">Briefs JSON</a>
        <a class="btn" href="/api/latest.json" target="_blank">Feeds JSON</a>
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
      <input type="text" id="searchBox" placeholder="Search live problems (e.g. outage, quantum, zero-day, patch, AI, G.SKILL)..." oninput="debouncedLoad()" />
      <select id="feedSelect" onchange="resetAndLoad()">
        <option value="all">All Sources</option>
      </select>
      <select id="perPageSelect" onchange="resetAndLoad()">
        <option value="12" selected>12 / page</option>
        <option value="24">24 / page</option>
        <option value="50">50 / page</option>
      </select>
    </div>

    <div class="chips" id="catChips">
      <button class="chip active" data-cat="all" onclick="pickCat(this)">All</button>
      <button class="chip" data-cat="cybersecurity" onclick="pickCat(this)">Cybersecurity</button>
      <button class="chip" data-cat="outages" onclick="pickCat(this)">Outages</button>
      <button class="chip" data-cat="ai-security" onclick="pickCat(this)">AI Security</button>
      <button class="chip" data-cat="ai-tech" onclick="pickCat(this)">AI &amp; Tech</button>
      <button class="chip" data-cat="starred" onclick="pickCat(this)">&#9733; Starred</button>
      <button class="chip briefs-chip" data-cat="briefs" onclick="pickCat(this)" id="briefsChip">&#128221; Human Briefs (0)</button>
      <button class="chip hide-used-chip" id="hideUsedChip" onclick="toggleHideUsed()">&#128308; Hide Used</button>
    </div>

    <div class="status-bar">
      <span id="statusLeft">Loading live headlines...</span>
      <span id="statusRight"></span>
    </div>

    <div class="pager" id="pagerTop"></div>
    <div class="grid" id="itemsGrid"></div>
    <div class="pager" id="pagerBottom"></div>
  </div>

  <!-- VIEW & EDIT MODAL (Nothing touches AI_series.db or human_briefs until Jack edits & confirms!) -->
  <div class="modal-backdrop" id="editBackdrop" onclick="if(event.target===this) closeEditor()">
    <div class="modal">
      <div class="modal-head">
        <div>
          <h3>&#9998; View &amp; Edit in Your Own Voice</h3>
          <div class="modal-meta" id="modalMeta"></div>
        </div>
        <button class="btn btn-sm" onclick="closeEditor()">&#10005; Close</button>
      </div>

      <div class="field">
        <label for="edTitle">Headline (Editable)</label>
        <input type="text" id="edTitle" style="width:100%;" />
      </div>

      <div class="field">
        <label for="edBody">Full Story Text / Human Rewrite (Untruncated — Edit Freely)</label>
        <textarea id="edBody" rows="8"></textarea>
      </div>

      <div class="field">
        <label for="edNote">Jack's Personal Commentary / FRANKENSTEIN STACK Comic Angle (Optional)</label>
        <textarea id="edNote" rows="3" placeholder="Add your own human perspective, punchline, or how this fits into Issue #8+..."></textarea>
      </div>

      <div class="modal-foot">
        <span class="modal-status" id="modalStatus"></span>
        <div style="display:flex;flex-wrap:wrap;gap:0.5rem;">
          <button class="btn" onclick="closeEditor()">Cancel</button>
          <button class="btn btn-cyan" id="btnSaveBrief" onclick="saveEdited(false)">&#128190; Save Human Brief Only</button>
          <button class="btn btn-emerald" id="btnSaveComic" onclick="saveEdited(true)">&#9889; Save Edited to Comic DB</button>
        </div>
      </div>
    </div>
  </div>

<script>
let activeCat = "all";
let hideUsed = false;
let currentPage = 1;
let timer = null;
let currentItemsById = {};
let editingItemId = null;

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
  currentPage = 1;
  loadItems();
}

function resetAndLoad() {
  currentPage = 1;
  loadItems();
}

function toggleHideUsed() {
  hideUsed = !hideUsed;
  const el = document.getElementById("hideUsedChip");
  el.classList.toggle("active", hideUsed);
  el.innerHTML = hideUsed ? "&#128308; Hiding Used ✓" : "&#128308; Hide Used";
  currentPage = 1;
  loadItems();
}

async function toggleUsed(itemId, currentlyUsed) {
  let issueNum = null;
  if (!currentlyUsed) {
    const raw = prompt("Mark as USED in which Issue # (e.g. 8, 9, or 99 for a blog post)?", "8");
    if (raw === null) return;
    issueNum = parseInt(raw, 10) || 1;
  } else {
    if (!confirm("Clear the USED flag so this story can be used in a future issue?")) return;
  }
  await fetch("/api/mark-used", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ item_id: itemId, issue_number: issueNum })
  });
  await updateBriefsCount();
  await loadItems();
}

function debouncedLoad() {
  clearTimeout(timer);
  timer = setTimeout(() => { currentPage = 1; loadItems(); }, 220);
}

function goPage(p) {
  currentPage = Math.max(1, p);
  loadItems().then(() => window.scrollTo({ top: 0, behavior: "smooth" }));
}

function renderPager(page, totalPages, total) {
  const topEl = document.getElementById("pagerTop");
  const botEl = document.getElementById("pagerBottom");
  if (!totalPages || totalPages <= 1) {
    topEl.innerHTML = "";
    botEl.innerHTML = "";
    return;
  }
  const nums = [];
  const add = n => { if (n >= 1 && n <= totalPages && !nums.includes(n)) nums.push(n); };
  add(1); add(2);
  for (let i = page - 2; i <= page + 2; i++) add(i);
  add(totalPages - 1); add(totalPages);
  nums.sort((a, b) => a - b);

  let html = `<button class="pager-btn" ${page <= 1 ? 'disabled' : ''} onclick="goPage(${page - 1})">&larr; Prev</button>`;
  let prev = 0;
  for (const n of nums) {
    if (prev && n - prev > 1) html += '<span class="pager-info">&hellip;</span>';
    html += `<button class="pager-btn ${n === page ? 'active' : ''}" onclick="goPage(${n})">${n}</button>`;
    prev = n;
  }
  html += `<button class="pager-btn" ${page >= totalPages ? 'disabled' : ''} onclick="goPage(${page + 1})">Next &rarr;</button>`;
  html += `<span class="pager-info">Page ${page} of ${totalPages} (${total} total)</span>`;
  topEl.innerHTML = html;
  botEl.innerHTML = html;
}

async function updateBriefsCount() {
  const res = await fetch("/api/briefs");
  const data = await res.json();
  document.getElementById("briefsChip").textContent = `📝 Human Briefs (${(data.briefs || []).length})`;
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
    document.getElementById("statusRight").textContent = "Last check: " + data.last_refresh.at + " (+" + data.last_refresh.added + " new)";
  }
  await updateBriefsCount();
}

async function loadItems() {
  const grid = document.getElementById("itemsGrid");

  if (activeCat === "briefs") {
    renderPager(1, 1, 0);
    const res = await fetch(`/api/briefs?unused=${hideUsed ? '1' : '0'}`);
    const data = await res.json();
    const briefs = data.briefs || [];
    document.getElementById("statusLeft").textContent = `Showing ${briefs.length} Human-Edited Briefs` + (hideUsed ? " (unused only)" : " (red glow = already published in an issue)");
    if (!briefs.length) {
      grid.innerHTML = '<div class="empty">No matching human briefs! Click "✎ View / Edit" on any fresh headline to write one.</div>';
      return;
    }
    grid.innerHTML = briefs.map(b => `
      <article class="card ${b.used_in_issue ? 'used-card' : ''}" style="${b.used_in_issue ? '' : 'border-color:rgba(52,211,153,0.4);'}">
        <div class="card-top">
          <span class="src-tag">${esc(b.source_name)}</span>
          ${b.used_in_issue
            ? `<button class="used-glow-btn" onclick="toggleUsed(${b.item_id}, true)" title="Already used — will NOT be reused automatically. Click to clear."><span class="used-dot"></span>USED IN ISSUE #${String(b.used_in_issue).padStart(2,'0')}</button>`
            : `<span class="cat-tag">${b.sent_to_comic ? 'READY FOR NEXT ISSUE ✓' : esc(b.category)}</span>`}
        </div>
        <div class="pub-date">Edited ${esc(fmtDate(b.updated_at))}</div>
        <h2><a href="${esc(b.source_url)}" target="_blank" rel="noopener">${esc(b.title)}</a></h2>
        <p class="summary">${esc(b.body)}</p>
        ${b.jack_note ? `<div class="jack-note-box"><strong>Jack's Note:</strong> ${esc(b.jack_note)}</div>` : ''}
        <div class="card-actions">
          <button class="btn btn-sm btn-amber" onclick="openEditor(${b.item_id})">&#9998; Re-Edit</button>
          <a class="btn btn-sm" href="${esc(b.source_url)}" target="_blank" rel="noopener">Source &#8599;</a>
          ${b.used_in_issue ? '' : `<button class="btn btn-sm btn-danger" onclick="toggleUsed(${b.item_id}, false)">&#128308; Mark Used</button>`}
          <button class="btn btn-sm btn-danger" onclick="deleteBrief(${b.id})">Delete Brief</button>
        </div>
      </article>
    `).join("");
    return;
  }

  const q = document.getElementById("searchBox").value.trim();
  const feed = document.getElementById("feedSelect").value;
  const perPage = document.getElementById("perPageSelect").value;
  const starred = activeCat === "starred" ? "1" : "0";
  const cat = activeCat === "starred" ? "all" : activeCat;

  const url = `/api/items?q=${encodeURIComponent(q)}&category=${encodeURIComponent(cat)}&feed_id=${encodeURIComponent(feed)}&starred=${starred}&hide_used=${hideUsed ? '1' : '0'}&page=${currentPage}&per_page=${perPage}`;
  const res = await fetch(url);
  const data = await res.json();
  currentPage = data.page || 1;
  const startIdx = data.total ? ((currentPage - 1) * data.per_page + 1) : 0;
  const endIdx = Math.min(data.total, currentPage * data.per_page);
  document.getElementById("statusLeft").textContent =
    data.total
      ? `Showing ${startIdx}–${endIdx} of ${data.total} untruncated headlines (Page ${currentPage}/${data.total_pages})` + (hideUsed ? " [unused only]" : "") + (q ? ` matching "${q}"` : "")
      : `0 headlines found` + (q ? ` matching "${q}"` : "");
  renderPager(currentPage, data.total_pages, data.total);

  currentItemsById = {};
  data.items.forEach(it => { currentItemsById[it.id] = it; });

  if (!data.items.length) {
    grid.innerHTML = '<div class="empty">No matching headlines yet. Click "↻ Check On Demand" above!</div>';
    return;
  }

  grid.innerHTML = data.items.map(it => `
    <article class="card ${it.used_in_issue ? 'used-card' : ''}">
      <div class="card-top">
        <span class="src-tag">${esc(it.feed_name)}</span>
        ${it.used_in_issue
          ? `<button class="used-glow-btn" onclick="toggleUsed(${it.id}, true)" title="Already used in Issue #${it.used_in_issue} — excluded from future issues. Click to clear."><span class="used-dot"></span>USED IN ISSUE #${String(it.used_in_issue).padStart(2,'0')}</button>`
          : `<span class="cat-tag">${esc(it.feed_category)}</span>`}
      </div>
      <div class="pub-date">${esc(fmtDate(it.published_at))}</div>
      <h2><a href="${esc(it.link)}" target="_blank" rel="noopener">${esc(it.title)}</a></h2>
      <p class="summary">${esc(it.summary)}</p>
      <div class="card-actions">
        <a class="btn btn-sm" href="${esc(it.link)}" target="_blank" rel="noopener">Read Article &#8599;</a>
        <button class="btn btn-sm ${it.starred ? 'starred' : ''}" onclick="toggleStar(${it.id}, ${it.starred ? 'false' : 'true'})">
          ${it.starred ? '&#9733; Starred' : '&#9734; Star'}
        </button>
        <button class="btn btn-sm ${it.sent_to_comic ? 'sent' : 'btn-emerald'}" onclick="openEditor(${it.id})">
          ${it.used_in_issue ? '&#9998; View Brief' : (it.sent_to_comic ? '&#9998; Edit (Queued ✓)' : '&#9998; View / Edit &amp; Send')}
        </button>
      </div>
    </article>
  `).join("");
}

async function openEditor(itemId) {
  editingItemId = itemId;
  document.getElementById("modalStatus").textContent = "";
  const res = await fetch(`/api/item/${itemId}`);
  const data = await res.json();
  if (!data.ok) {
    alert(data.error || "Could not load item");
    return;
  }
  const it = data.item;
  const br = data.brief;
  document.getElementById("modalMeta").innerHTML =
    `${esc(it.feed_name)} &bull; ${esc(fmtDate(it.published_at))} &bull; ` +
    `<a href="${esc(it.link)}" target="_blank" rel="noopener">Open Original Article &#8599;</a>`;
  document.getElementById("edTitle").value = br ? br.title : it.title;
  document.getElementById("edBody").value = br ? br.body : it.summary;
  document.getElementById("edNote").value = br ? (br.jack_note || "") : "";
  document.getElementById("editBackdrop").classList.add("open");
}

function closeEditor() {
  document.getElementById("editBackdrop").classList.remove("open");
  editingItemId = null;
}

async function saveEdited(sendToComic) {
  if (!editingItemId) return;
  const title = document.getElementById("edTitle").value.trim();
  const body = document.getElementById("edBody").value.trim();
  const jack_note = document.getElementById("edNote").value.trim();
  if (!title || !body) {
    document.getElementById("modalStatus").textContent = "Headline and story text cannot be empty.";
    return;
  }
  const b1 = document.getElementById("btnSaveBrief");
  const b2 = document.getElementById("btnSaveComic");
  b1.disabled = true; b2.disabled = true;
  document.getElementById("modalStatus").textContent = sendToComic ? "Saving edited brief to Comic DB..." : "Saving human brief...";
  try {
    const res = await fetch("/api/briefs/save", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ item_id: editingItemId, title, body, jack_note, send_to_comic: sendToComic })
    });
    const data = await res.json();
    if (!data.ok) {
      document.getElementById("modalStatus").textContent = "Error: " + (data.error || "save failed");
      return;
    }
    document.getElementById("modalStatus").textContent = sendToComic
      ? "✓ Saved Human Brief AND updated AI_series.db!"
      : "✓ Saved to Human Briefs!";
    await updateBriefsCount();
    await loadItems();
    setTimeout(closeEditor, 700);
  } finally {
    b1.disabled = false; b2.disabled = false;
  }
}

async function deleteBrief(briefId) {
  if (!confirm("Delete this Human Brief (and remove it from Comic DB if sent)?")) return;
  await fetch("/api/briefs/delete", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ id: briefId })
  });
  await updateBriefsCount();
  await loadItems();
}

async function refreshFeeds(force) {
  const btn = document.getElementById("btnRefresh");
  btn.disabled = true;
  btn.textContent = "Checking feeds...";
  try {
    const res = await fetch("/api/refresh", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ force })
    });
    const data = await res.json();
    if (data.ok) {
      document.getElementById("statusRight").textContent = `Checked ${data.at} (+${data.added} new)`;
    } else {
      document.getElementById("statusRight").textContent = data.message || "Refresh busy";
    }
    await loadFeeds();
    await loadItems();
  } finally {
    btn.disabled = false;
    btn.textContent = "↻ Check On Demand";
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
    return render_template_string(HTML_TEMPLATE, auto_hours=AUTO_REFRESH_HOURS)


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
    hide_used = request.args.get("hide_used", "0") == "1"
    per_page = min(100, max(1, int(request.args.get("per_page", request.args.get("limit", "12")))))
    page = max(1, int(request.args.get("page", "1")))
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        total = db.count_items(q=q, category=category, feed_id=feed_id, starred_only=starred, hide_used=hide_used)
        total_pages = max(1, (total + per_page - 1) // per_page)
        if page > total_pages:
            page = total_pages
        offset = (page - 1) * per_page
        items = db.query_items(
            q=q, category=category, feed_id=feed_id, starred_only=starred, hide_used=hide_used, limit=per_page, offset=offset
        )
        return jsonify({
            "ok": True,
            "items": items,
            "page": page,
            "per_page": per_page,
            "total": total,
            "total_pages": total_pages,
        })
    finally:
        db.close()


@app.route("/api/item/<int:item_id>", methods=["GET"])
def api_single_item(item_id: int):
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        item = db.get_item(item_id)
        if not item:
            return jsonify({"ok": False, "error": "Item not found"}), 404
        brief = db.get_brief_for_item(item_id)
        return jsonify({"ok": True, "item": item, "brief": brief})
    finally:
        db.close()


@app.route("/api/briefs", methods=["GET"])
def api_list_briefs():
    unused_only = request.args.get("unused", "0") == "1"
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        return jsonify({"ok": True, "briefs": db.list_human_briefs(unused_only=unused_only)})
    finally:
        db.close()


@app.route("/api/mark-used", methods=["POST"])
def api_mark_used():
    data = request.get_json(silent=True) or {}
    item_id = int(data.get("item_id", 0))
    issue_num = data.get("issue_number")
    issue_val = int(issue_num) if issue_num not in (None, "", 0, "0") else None
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        item = db.mark_used_in_issue(item_id, issue_val)
        return jsonify({"ok": item is not None, "item": item})
    finally:
        db.close()


@app.route("/api/briefs/save", methods=["POST"])
def api_save_brief():
    data = request.get_json(silent=True) or {}
    item_id = int(data.get("item_id", 0))
    title = str(data.get("title") or "").strip()
    body = str(data.get("body") or "").strip()
    jack_note = str(data.get("jack_note") or "").strip()
    send_to_comic = bool(data.get("send_to_comic", False))
    if not item_id or not title or not body:
        return jsonify({"ok": False, "error": "item_id, title, and body are required"}), 400

    db = RSSArchiveDB(DEFAULT_DB)
    try:
        item = db.get_item(item_id)
        if not item:
            return jsonify({"ok": False, "error": "Item not found"}), 404
        existing_brief = db.get_brief_for_item(item_id)
        comic_event_id = existing_brief.get("comic_event_id") if existing_brief else None

        if send_to_comic:
            from AI_series_db import DEFAULT_JSON, SeriesDB
            note_text = f"[HUMAN-EDITED RSS SEED | {item['feed_name']} | {item['published_at'][:10]}] {title} — {body}"
            if jack_note:
                note_text += f" | JACK'S ANGLE: {jack_note}"
            note_text += f" ({item['link']})"

            sdb = SeriesDB()
            try:
                if comic_event_id:
                    sdb.conn.execute(
                        "UPDATE continuity_events SET content=? WHERE id=?",
                        (note_text, int(comic_event_id)),
                    )
                    sdb.conn.commit()
                    sdb.rebuild_fts()
                else:
                    now_ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                    cur = sdb.conn.execute(
                        "INSERT INTO continuity_events (event_type, issue_number, content, created_at) VALUES (?, ?, ?, ?)",
                        ("director_note", 0, note_text, now_ts),
                    )
                    sdb.conn.commit()
                    comic_event_id = cur.lastrowid
                    sdb.rebuild_fts()
                sdb.export_to_json(DEFAULT_JSON, backup=True)
            finally:
                sdb.close()

        saved = db.save_human_brief(
            item_id=item_id,
            title=title,
            body=body,
            jack_note=jack_note,
            sent_to_comic=send_to_comic,
            comic_event_id=comic_event_id,
        )
        return jsonify({"ok": True, "brief": saved})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    finally:
        db.close()


@app.route("/api/briefs/delete", methods=["POST"])
def api_delete_brief():
    data = request.get_json(silent=True) or {}
    brief_id = int(data.get("id", 0))
    db = RSSArchiveDB(DEFAULT_DB)
    try:
        removed = db.delete_human_brief(brief_id)
        if not removed:
            return jsonify({"ok": False, "error": "Brief not found"}), 404
    finally:
        db.close()

    if removed.get("comic_event_id"):
        try:
            from AI_series_db import DEFAULT_JSON, SeriesDB
            sdb = SeriesDB()
            try:
                sdb.conn.execute("DELETE FROM continuity_events WHERE id=?", (int(removed["comic_event_id"]),))
                sdb.conn.commit()
                sdb.rebuild_fts()
                sdb.export_to_json(DEFAULT_JSON, backup=True)
            finally:
                sdb.close()
        except Exception:
            pass
    return jsonify({"ok": True})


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


def main() -> int:
    global AUTO_REFRESH_HOURS
    p = argparse.ArgumentParser(description="FRANKENSTEIN STACK Live RSS Intel & Human Brief Studio v3")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5002)
    p.add_argument("--interval-hours", type=int, default=AUTO_REFRESH_HOURS)
    p.add_argument("--no-startup-fetch", action="store_true")
    args = p.parse_args()

    AUTO_REFRESH_HOURS = max(1, args.interval_hours)

    if not args.no_startup_fetch:
        threading.Thread(target=run_fetch_locked, kwargs={"force": False}, daemon=True).start()

    threading.Thread(
        target=_bg_auto_refresh_loop,
        args=(AUTO_REFRESH_HOURS * 3600,),
        daemon=True,
    ).start()

    lan_ip = detect_lan_ip()
    print("=" * 72, flush=True)
    print(f"  FRANKENSTEIN RSS INTEL & HUMAN BRIEF STUDIO v4 LIVE", flush=True)
    print(f"  Local PC : http://127.0.0.1:{args.port}/", flush=True)
    print(f"  Phone LAN: http://{lan_ip}:{args.port}/", flush=True)
    print(f"  Auto-Sync: every {AUTO_REFRESH_HOURS} hours (or Check On Demand) -> {DEFAULT_DB}", flush=True)
    print("=" * 72, flush=True)

    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
