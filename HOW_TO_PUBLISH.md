# FRANKENSTEIN STACK — How to Produce & Publish an Issue

This guide documents the **exact end-to-end production & publishing workflow** Esperanza and Jack run for every issue of **FRANKENSTEIN STACK** — from curating RSS intel to pushing live over the US VPS Pacific Relay.

---

## Fast Path: Publish an Approved Issue Right Now

Once an issue is rendered, visually inspected, and staged locally in `/home/jack/Desktop/CPP/comics/<folder>/`, publishing it live to **both websites + Discord** is literally **one command**:

```bash
cd /home/jack/Desktop/frankenstein-stack
python3 deploy_via_vps_v3.py
```

### What `deploy_via_vps_v3.py` Does Automatically (3 Steps)
1. **Step `[1/3]` — Static SEO & Mobile-Responsive Site Build (`build_site_v3.py`):**
   - Scans `/home/jack/Desktop/CPP/comics/` (symlinked at `/home/jack/Desktop/frankenstein-stack/comics/`) for every folder containing `frankenstein_stack`.
   - Builds the homepage (`index.html`), each issue page (`issue-01.html` … `issue-09.html`), lightweight `cover.jpg` social cards (~110 KB), `robots.txt`, `sitemap.xml` with `<lastmod>`, JSON-LD (`CreativeWorkSeries` + `VideoObject`), canonical links, zero-tracking Share strip, and preserves `google*.html` verification files.
2. **Step `[2/3]` — Sync to US VPS Staging & Live Mirror (`<YOUR_VPS_IP>`):**
   - `rsync`s only changed/new files (with automatic 3-attempt retry for December transpacific bandwidth) into `/var/www/frankenstein-stack/site` and sets `chmod -R a+rX`.
   - Immediately updates the live mirror at **`https://flaskarchitect.com/frankenstein-stack/`**.
   - Immediately makes the new issue live to the 24/7 Discord Companion Bot (**`Frankenstein-Stack#9025`**), which reads `/var/www/frankenstein-stack/site/issue-*.html` dynamically.
3. **Step `[3/3]` — High-Speed Delta FTPS Mirror (`US VPS -> frankenstein-stack.com`):**
   - Compares SHA-256 hashes against `/var/www/frankenstein-stack/.vps_ftps_manifest.json` and uploads **only changed/new files** over TLS 1.2 FTPS at ~10 MB/s (credentials read locally from `frankenstein-stack.md`, never echoed).
   - Updates **`https://frankenstein-stack.com/`**.
4. **Optional — Announce in Discord:**
   - In Jack’s Discord server (`#showcase`), run `/announce` (or `/latest` to verify the new issue appears automatically).

> **Tip:** To force a full re-upload of every file instead of delta-only, run:
> `python3 deploy_via_vps_v3.py --force`

---

## Full Production Pipeline (Step-by-Step)

### Stage 1 — Curate Unused News Briefs (RSS Studio on `:5002`)
- **Live Studio:** `http://127.0.0.1:5002/` (LAN: `http://<LAN_IP>:5002/`)
- **Server Script:** `/home/jack/Desktop/CPP/RSS_FEEDS/rss_viewer_app_v4.py`
- **Database:** `/home/jack/Desktop/CPP/RSS_FEEDS/rss_feeds.db`
- Click **↻ Check On Demand** (or rely on the 12-hour auto-check) to pull fresh articles from the 7 feeds in `feeds.json`.
- Open any headline in the **View / Edit Modal**, polish the human brief, and save it.
- Briefs already used in a published/staged issue glow crimson **`● USED IN ISSUE #NN`** and are automatically excluded from future issue queries (`/api/briefs?unused=1`).

---

### Stage 2 — Write the Issue Script (`comic_script.json`)
Create the issue folder under `/home/jack/Desktop/CPP/comics/` using the required naming convention (must include `frankenstein_stack` so `build_site_v2.py` discovers it automatically):

```text
/home/jack/Desktop/CPP/comics/YYYYMMDD_HHMMSS_frankenstein_stack_issueNN_<slug>/
```

**Series Rules Enforced in Every Script:**
- **Zero external resource links/URLs** in comic text or synopses.
- **Rotate atmosphere** issue-to-issue (`overcast_rain`, `amber_dusk`, `fluorescent_day`, `crisp_morning`, `server_dark`).
- **Locked Cast & Kokoro Voices:**
  - **Jack (Dad):** Late 70s, full gray-white beard & mustache, charcoal canvas jacket over muted flannel (`am_adam`)
  - **Jenny (Daughter):** Late 20s software engineer, long straight blonde hair, stylish glasses, dark charcoal zip hoodie (`af_sarah`)
  - **Juliana:** Early 20s Latina, long messy dark hair, faded olive utility jacket, cracked smartphone (`af_bella`)
  - **Esperanza (AI):** Dark-haired woman in dark turtleneck, **strictly inside a matte desktop computer monitor with soft amber rim-light** (`bf_emma`)
  - **Narrator:** `bm_george`
  - **Quantum AI (`THE OVERSEER`):** Full-screen monitor extro only, 1–5 words max, signed `_THE OVERSEER` (`am_onyx @ 0.88x`)

---

### Stage 3 — Generate Panel Art, Face-Aware Lettering & PDF (`comic_book_v2.py`)
`comic_book_v2.py` (with `comic_book_v1.py` kept untouched as read-only baseline) generates the cover + 20 raw FLUX.2-klein panels and typesets every page using **OpenCV face-box avoidance** and **bottom-anchored bubbles with upward tails**:

```bash
# Full run (art generation + cover + pages + PDF):
python3 /home/jack/Desktop/CPP/comic_book_v2.py \
  --from-json /home/jack/Desktop/CPP/comics/<folder>/comic_script.json

# Instant ~8-second re-lettering pass (zero art regeneration, preserves comic_outro.png in PDF):
python3 /home/jack/Desktop/CPP/comic_book_v2.py \
  --reletter /home/jack/Desktop/CPP/comics/<folder>/comic_script.json \
  --no-novel-images
```

**Optional Per-Bubble Placement Controls inside `comic_script.json`:**
- `"side"`: `"left"` | `"right"` | `"center"`
- `"valign"`: `"top"` | `"bottom"` (bottom bubbles automatically draw crisp upward-pointing comic tails!)
- `"tail_dir"`: `"left"` | `"right"` | `"center"`
- `"x_pct"` / `"y_pct"`: optional `0.0..1.0` manual fine-tuning

---

### Stage 4 — Render Full-Screen Quantum AI Extro (`overseer_outro_v2.py`)
Stamps the short 1–5 word closing transmission + **`_THE OVERSEER`** signature onto the permanent dark matte monitor master (`/home/jack/Desktop/CPP/assets/overseer_screen_master.png`) and appends it to the PDF:

```bash
python3 /home/jack/Desktop/CPP/overseer_outro_v2.py \
  --dir /home/jack/Desktop/CPP/comics/<folder> \
  --text "I WATCH EVERYTHING!" \
  --issue 9 \
  --append-pdf
```

---

### Stage 5 — Visually Inspect Every Rendered Page
Before encoding video, inspect all 7 PNGs (`comic_cover.png`, `comic_page_01.png`–`comic_page_05.png`, `comic_outro.png`) to confirm:
- **Zero speech bubbles covering faces or eyes**
- **Every tail points cleanly at the right speaker**
- **Esperanza remains strictly inside her amber monitor**
- **No clipped captions or overlapping boxes**

If any bubble needs a nudge, edit `comic_script.json` and re-run `comic_book_v2.py --reletter` (~8 seconds).

---

### Stage 6 — Render 2.5D Living Cover & 6-Voice Motion Comic (`comic_to_mp4_v8.py`)
Renders the living parallax cover (`parallax_cover.mp4`), 6-voice Kokoro ONNX audio (with tech-acronym pronunciation), Ken Burns panel motion, 3D page turns, full-screen Quantum AI Extro, YouTube HD (`720×1080`), Facebook/mobile (`512×768`), MP3, and synced `.srt` subtitles:

```bash
/home/jack/Desktop/Kokoro-TTS-Pause/venv/bin/python3 \
  /home/jack/Desktop/CPP/comic_to_mp4_v8.py \
  /home/jack/Desktop/CPP/comics/<folder>/comic_script.json \
  --narrator-voice bm_george \
  --hero-voice af_sarah \
  --alien-voice am_adam \
  --parallax-cover \
  --cover-motion dolly \
  --cover-fx rain \
  --save-parallax-teaser
```

Outputs inside `/home/jack/Desktop/CPP/comics/<folder>/`:
- `comic_movie.mp4` (`720×1080` YouTube HD)
- `comic_movie_fb_512x768.mp4` (`512×768` Facebook / Mobile)
- `parallax_cover.mp4` (standalone 2.5D living cover loop)
- `comic_movie.srt` (synced subtitles)
- `comic_audio.mp3` (full voiced audio track)
- `frankenstein_stack_<N>_issue<N>.pdf` (full printable PDF with Cover + Pages + Extro)

---

### Stage 7 — Local Review Staging & Bookkeeping (Before Web Publish)
1. **Stage to Phone / LAN Gallery (`http://<LAN_IP>:5000/`):**
   - Copy `comic_movie.mp4` and `comic_movie_fb_512x768.mp4` into `/home/jack/Desktop/CPP/novel_images/` with timestamped `video-YYYYMMDD_HHMMSS_issueNN_...mp4` filenames and record them in `/home/jack/Desktop/CPP/record.js`.
2. **Update Continuity Database (`/home/jack/Desktop/CPP/AI_series.db` + `AI_story.json`):**
   - Log the new episode (`[RENDERED]`), arc, summary (no external links), and continuity events, then export `AI_story.json`.
3. **Lock Used RSS Briefs (`rss_feeds.db`):**
   - Mark the consumed `human_briefs` rows with `used_in_issue = <N>` so they glow red **`● USED IN ISSUE #NN`** in the RSS Studio (`:5002`) and are automatically skipped on future issues.
4. **Jack Watches & Approves Locally -> Run `deploy_via_vps_v2.py` (Fast Path above)!**

---

## Services, Paths & Versioning Policy

| Component | Location / URL |
|---|---|
| Comic Workspace | `/home/jack/Desktop/CPP/comics/` |
| Phone LAN Gallery | `http://<LAN_IP>:5000/` (`/home/jack/Desktop/CPP/novel_images/`) |
| RSS Intel & Brief Studio | `http://127.0.0.1:5002/` (`/home/jack/Desktop/CPP/RSS_FEEDS/rss_viewer_app_v4.py`) |
| Continuity Database | `/home/jack/Desktop/CPP/AI_series.db` + `AI_story.json` |
| Website Builder & Relay | `/home/jack/Desktop/frankenstein-stack/build_site_v3.py` & `deploy_via_vps_v3.py` |
| Primary Live Website | `https://frankenstein-stack.com/` |
| Live VPS Mirror | `https://flaskarchitect.com/frankenstein-stack/` |
| Discord Bot (`systemd`) | `/opt/fs-discord-bot/` on `<YOUR_VPS_IP>` (`fs-discord-bot.service`, `Frankenstein-Stack#9025`) |
| Overseer Monitor Master | `/home/jack/Desktop/CPP/assets/overseer_screen_master.png` *(read-only)* |

### Non-Destructive Versioning Policy
- Never overwrite working baseline scripts (`comic_book_v1.py`, `assets/overseer_screen_master.png`, etc.).
- Increment version suffixes (`v2`, `v3`, …) on substantial upgrades and archive prior milestones into `./versions/`.
- Jack always decides what old versions to keep or discard.
