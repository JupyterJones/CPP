#!/usr/bin/env python3
"""
AI_series_db.py — SQLite + FTS5 Story Continuity Database for FRANKENSTEIN STACK
================================================================================
Stores the entire long-running comic series in AI_series.db so the AI can
continue a guided, multi-dozen-issue story with exact character visuals,
dialogue history, continuity memory, and instant FTS5 callback search.

Usage:
  python3 AI_series_db.py --init-from AI_story.json
  python3 AI_series_db.py --search "Save-A-Buck"
  python3 AI_series_db.py --add-note "Introduce Jenny's burned-out QA colleague Marcus"
  python3 AI_series_db.py --show-issue 1
  python3 AI_series_db.py --export-json AI_story.json
"""

import argparse
import datetime
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB = BASE_DIR / "AI_series.db"
DEFAULT_JSON = BASE_DIR / "AI_story.json"
VERSIONS_DIR = BASE_DIR / "versions"

# Default required visual markers per character so AI_Orchestrator_v3 can
# deterministically enforce character consistency in every panel!
DEFAULT_REQUIRED_TRAITS = {
    "Jack": ["beard", "mustache", "70s"],
    "Jenny": ["blonde", "glasses"],
    "Juliana": ["latina", "messy"],
    "Esperanza": ["monitor", "screen"],
}


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class SeriesDB:
    def __init__(self, db_path: Path | str = DEFAULT_DB):
        self.db_path = Path(db_path).expanduser().resolve()
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def init_schema(self):
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS series_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS characters (
                name TEXT PRIMARY KEY,
                aliases_json TEXT NOT NULL DEFAULT '[]',
                role TEXT NOT NULL DEFAULT '',
                visual TEXT NOT NULL DEFAULT '',
                voice TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT '',
                required_traits_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS locations (
                name TEXT PRIMARY KEY,
                description TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS arcs (
                arc_number INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                issue_range TEXT NOT NULL,
                goal TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS issues (
                issue_number INTEGER PRIMARY KEY,
                arc_number INTEGER NOT NULL DEFAULT 1,
                title TEXT NOT NULL,
                short_title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'planned',
                pages INTEGER NOT NULL DEFAULT 4,
                cover INTEGER NOT NULL DEFAULT 1,
                cover_fx TEXT NOT NULL DEFAULT 'rain',
                cover_motion TEXT NOT NULL DEFAULT 'arc',
                featured_cast_json TEXT NOT NULL DEFAULT '[]',
                featured_locations_json TEXT NOT NULL DEFAULT '[]',
                premise TEXT NOT NULL DEFAULT '',
                cover_concept TEXT NOT NULL DEFAULT '',
                page_beats_json TEXT NOT NULL DEFAULT '[]',
                cliffhanger TEXT NOT NULL DEFAULT '',
                director_guidance TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                comic_folder TEXT,
                comic_script TEXT,
                rendered_at TEXT
            );

            CREATE TABLE IF NOT EXISTS panels (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                issue_number INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                panel_number INTEGER NOT NULL,
                caption TEXT NOT NULL DEFAULT '',
                bubbles_json TEXT NOT NULL DEFAULT '[]',
                speakers TEXT NOT NULL DEFAULT '',
                dialogue_text TEXT NOT NULL DEFAULT '',
                image_prompt TEXT NOT NULL DEFAULT '',
                UNIQUE(issue_number, page_number, panel_number)
            );

            CREATE TABLE IF NOT EXISTS continuity_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                issue_number INTEGER NOT NULL DEFAULT 0,
                event_type TEXT NOT NULL,
                content TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS issues_fts USING fts5(
                issue_number UNINDEXED,
                title,
                premise,
                summary,
                cliffhanger,
                director_guidance
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS panels_fts USING fts5(
                issue_number UNINDEXED,
                page_number UNINDEXED,
                panel_number UNINDEXED,
                speakers,
                caption,
                dialogue_text
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS continuity_fts USING fts5(
                event_id UNINDEXED,
                issue_number UNINDEXED,
                event_type UNINDEXED,
                content
            );
            """
        )
        self.conn.commit()

    def rebuild_fts(self):
        cur = self.conn.cursor()
        cur.execute("DELETE FROM issues_fts;")
        cur.execute(
            """
            INSERT INTO issues_fts (issue_number, title, premise, summary, cliffhanger, director_guidance)
            SELECT issue_number, title, premise, summary, cliffhanger, director_guidance FROM issues;
            """
        )
        cur.execute("DELETE FROM panels_fts;")
        cur.execute(
            """
            INSERT INTO panels_fts (issue_number, page_number, panel_number, speakers, caption, dialogue_text)
            SELECT issue_number, page_number, panel_number, speakers, caption, dialogue_text FROM panels;
            """
        )
        cur.execute("DELETE FROM continuity_fts;")
        cur.execute(
            """
            INSERT INTO continuity_fts (event_id, issue_number, event_type, content)
            SELECT id, issue_number, event_type, content FROM continuity_events;
            """
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Config / Cast / Locations / Arcs
    # ------------------------------------------------------------------

    def set_config(self, key: str, value):
        val_str = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
        self.conn.execute(
            "INSERT INTO series_config (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, val_str),
        )
        self.conn.commit()

    def get_config(self, key: str, default=None):
        row = self.conn.execute("SELECT value FROM series_config WHERE key=?", (key,)).fetchone()
        if not row:
            return default
        raw = row["value"]
        try:
            return json.loads(raw)
        except Exception:
            return raw

    def get_all_series_meta(self) -> dict:
        out = {}
        for row in self.conn.execute("SELECT key, value FROM series_config"):
            try:
                out[row["key"]] = json.loads(row["value"])
            except Exception:
                out[row["key"]] = row["value"]
        return out

    def upsert_character(
        self,
        name: str,
        aliases: list[str],
        role: str,
        visual: str,
        voice: str,
        status: str,
        required_traits: list[str] | None = None,
    ):
        traits = required_traits if required_traits is not None else DEFAULT_REQUIRED_TRAITS.get(name, [])
        self.conn.execute(
            """
            INSERT INTO characters (name, aliases_json, role, visual, voice, status, required_traits_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                aliases_json=excluded.aliases_json,
                role=excluded.role,
                visual=excluded.visual,
                voice=excluded.voice,
                status=excluded.status,
                required_traits_json=excluded.required_traits_json
            """,
            (name, json.dumps(aliases), role, visual, voice, status, json.dumps(traits)),
        )
        self.conn.commit()

    def get_characters(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for r in self.conn.execute("SELECT * FROM characters ORDER BY rowid"):
            out[r["name"]] = {
                "aliases": json.loads(r["aliases_json"]),
                "role": r["role"],
                "visual": r["visual"],
                "voice": r["voice"],
                "status": r["status"],
                "required_traits": json.loads(r["required_traits_json"]),
            }
        return out

    def upsert_location(self, name: str, description: str):
        self.conn.execute(
            "INSERT INTO locations (name, description) VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET description=excluded.description",
            (name, description),
        )
        self.conn.commit()

    def get_locations(self) -> dict[str, str]:
        return {r["name"]: r["description"] for r in self.conn.execute("SELECT * FROM locations ORDER BY rowid")}

    def upsert_arc(self, arc_number: int, name: str, issue_range: str, goal: str):
        self.conn.execute(
            """
            INSERT INTO arcs (arc_number, name, issue_range, goal) VALUES (?, ?, ?, ?)
            ON CONFLICT(arc_number) DO UPDATE SET name=excluded.name, issue_range=excluded.issue_range, goal=excluded.goal
            """,
            (arc_number, name, issue_range, goal),
        )
        self.conn.commit()

    def get_arcs(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM arcs ORDER BY arc_number")]

    def get_arc_for_issue(self, issue_number: int) -> dict:
        arcs = self.get_arcs()
        for arc in arcs:
            rng = str(arc.get("issue_range") or "")
            m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*\+?\s*$", rng)
            if m:
                lo, hi = int(m.group(1)), int(m.group(2))
                if "+" in rng and issue_number >= lo:
                    return arc
                if lo <= issue_number <= hi:
                    return arc
        return arcs[-1] if arcs else {"arc_number": 1, "name": "ONGOING", "issue_range": "1+", "goal": ""}

    # ------------------------------------------------------------------
    # Issues & Panels
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_issue(r: sqlite3.Row) -> dict:
        return {
            "issue_number": r["issue_number"],
            "arc_number": r["arc_number"],
            "title": r["title"],
            "short_title": r["short_title"],
            "status": r["status"],
            "pages": r["pages"],
            "cover": bool(r["cover"]),
            "cover_fx": r["cover_fx"],
            "cover_motion": r["cover_motion"],
            "featured_cast": json.loads(r["featured_cast_json"]),
            "featured_locations": json.loads(r["featured_locations_json"]),
            "premise": r["premise"],
            "cover_concept": r["cover_concept"],
            "page_beats": json.loads(r["page_beats_json"]),
            "cliffhanger": r["cliffhanger"],
            "director_guidance": r["director_guidance"],
            "summary": r["summary"],
            "comic_folder": r["comic_folder"],
            "comic_script": r["comic_script"],
            "rendered_at": r["rendered_at"],
        }

    def upsert_issue(self, issue: dict):
        self.conn.execute(
            """
            INSERT INTO issues (
                issue_number, arc_number, title, short_title, status, pages, cover,
                cover_fx, cover_motion, featured_cast_json, featured_locations_json,
                premise, cover_concept, page_beats_json, cliffhanger, director_guidance,
                summary, comic_folder, comic_script, rendered_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(issue_number) DO UPDATE SET
                arc_number=excluded.arc_number,
                title=excluded.title,
                short_title=excluded.short_title,
                status=excluded.status,
                pages=excluded.pages,
                cover=excluded.cover,
                cover_fx=excluded.cover_fx,
                cover_motion=excluded.cover_motion,
                featured_cast_json=excluded.featured_cast_json,
                featured_locations_json=excluded.featured_locations_json,
                premise=excluded.premise,
                cover_concept=excluded.cover_concept,
                page_beats_json=excluded.page_beats_json,
                cliffhanger=excluded.cliffhanger,
                director_guidance=excluded.director_guidance,
                summary=excluded.summary,
                comic_folder=excluded.comic_folder,
                comic_script=excluded.comic_script,
                rendered_at=excluded.rendered_at
            """,
            (
                int(issue["issue_number"]),
                int(issue.get("arc_number", 1)),
                str(issue.get("title") or ""),
                str(issue.get("short_title") or ""),
                str(issue.get("status") or "planned"),
                int(issue.get("pages", 4)),
                1 if issue.get("cover", True) else 0,
                str(issue.get("cover_fx") or "rain"),
                str(issue.get("cover_motion") or "arc"),
                json.dumps(issue.get("featured_cast") or []),
                json.dumps(issue.get("featured_locations") or []),
                str(issue.get("premise") or ""),
                str(issue.get("cover_concept") or ""),
                json.dumps(issue.get("page_beats") or []),
                str(issue.get("cliffhanger") or ""),
                str(issue.get("director_guidance") or ""),
                str(issue.get("summary") or ""),
                issue.get("comic_folder"),
                issue.get("comic_script"),
                issue.get("rendered_at"),
            ),
        )
        self.conn.commit()
        self.rebuild_fts()

    def get_issue(self, issue_number: int) -> dict | None:
        r = self.conn.execute("SELECT * FROM issues WHERE issue_number=?", (int(issue_number),)).fetchone()
        return self._row_to_issue(r) if r else None

    def get_all_issues(self) -> list[dict]:
        return [self._row_to_issue(r) for r in self.conn.execute("SELECT * FROM issues ORDER BY issue_number")]

    def next_issue_number(self) -> int:
        r = self.conn.execute("SELECT MAX(issue_number) AS mx FROM issues").fetchone()
        mx = r["mx"] if r and r["mx"] is not None else 0
        return max(1, int(mx) + 1)

    def save_panels_from_script(self, issue_number: int, script_data: dict):
        self.conn.execute("DELETE FROM panels WHERE issue_number=?", (int(issue_number),))
        for pg in script_data.get("pages") or []:
            pnum = int(pg.get("page_number", 1))
            for pn in pg.get("panels") or []:
                pn_num = int(pn.get("panel_number", 1))
                cap = str(pn.get("caption") or "").strip()
                bubs = pn.get("bubbles") or []
                speakers = ", ".join(dict.fromkeys(str(b.get("speaker") or "").strip() for b in bubs if b.get("speaker")))
                dialogue = " | ".join(f"{b.get('speaker', '')}: {b.get('text', '')}" for b in bubs if b.get("text"))
                ip = str(pn.get("image_prompt") or "").strip()
                self.conn.execute(
                    """
                    INSERT INTO panels (issue_number, page_number, panel_number, caption, bubbles_json, speakers, dialogue_text, image_prompt)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (int(issue_number), pnum, pn_num, cap, json.dumps(bubs, ensure_ascii=False), speakers, dialogue, ip),
                )
        self.conn.commit()
        self.rebuild_fts()

    def get_panels_for_issue(self, issue_number: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM panels WHERE issue_number=? ORDER BY page_number, panel_number",
            (int(issue_number),),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["bubbles"] = json.loads(d.pop("bubbles_json"))
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Continuity Events & Guided Memory Search (FTS5)
    # ------------------------------------------------------------------

    def add_continuity_event(self, event_type: str, content: str, issue_number: int = 0, status: str = "active"):
        content = content.strip()
        if not content:
            return
        exists = self.conn.execute(
            "SELECT id FROM continuity_events WHERE event_type=? AND content=?",
            (event_type, content),
        ).fetchone()
        if exists:
            return
        self.conn.execute(
            "INSERT INTO continuity_events (issue_number, event_type, content, status, created_at) VALUES (?, ?, ?, ?, ?)",
            (int(issue_number), event_type, content, status, now_iso()),
        )
        self.conn.commit()
        self.rebuild_fts()

    def get_continuity_events(self, event_type: str | None = None, status: str = "active") -> list[dict]:
        if event_type:
            rows = self.conn.execute(
                "SELECT * FROM continuity_events WHERE event_type=? AND status=? ORDER BY id",
                (event_type, status),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM continuity_events WHERE status=? ORDER BY id",
                (status,),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _fts_query_from_text(query_text: str) -> str:
        words = re.findall(r"[A-Za-z0-9]{3,}", query_text or "")
        stop = {
            "the", "and", "for", "that", "with", "this", "from", "into", "have",
            "about", "issue", "page", "story", "panel", "next", "more", "they",
            "their", "what", "when", "where", "there", "been", "being", "will",
        }
        terms = []
        for w in words:
            wl = w.lower()
            if wl not in stop and wl not in terms:
                terms.append(wl)
        if not terms:
            return ""
        return " OR ".join(f'"{t}"' for t in terms[:10])

    def search(self, query_text: str, limit: int = 8) -> dict:
        fts_q = self._fts_query_from_text(query_text)
        if not fts_q:
            return {"issues": [], "panels": [], "continuity": []}
        try:
            iss_rows = self.conn.execute(
                "SELECT issue_number, title, summary, cliffhanger FROM issues_fts WHERE issues_fts MATCH ? LIMIT ?",
                (fts_q, limit),
            ).fetchall()
            pan_rows = self.conn.execute(
                "SELECT issue_number, page_number, panel_number, speakers, caption, dialogue_text FROM panels_fts WHERE panels_fts MATCH ? LIMIT ?",
                (fts_q, limit),
            ).fetchall()
            con_rows = self.conn.execute(
                "SELECT issue_number, event_type, content FROM continuity_fts WHERE continuity_fts MATCH ? LIMIT ?",
                (fts_q, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return {"issues": [], "panels": [], "continuity": []}
        return {
            "issues": [dict(r) for r in iss_rows],
            "panels": [dict(r) for r in pan_rows],
            "continuity": [dict(r) for r in con_rows],
        }

    def build_guided_context(self, target_issue_num: int, guidance: str = "") -> dict:
        """Assemble structured + FTS5-retrieved continuity memory for planning or writing Issue #N."""
        all_issues = self.get_all_issues()
        prior_rendered = [
            i for i in all_issues
            if i["issue_number"] < target_issue_num and i["status"] == "rendered"
        ]
        recent_summaries = [
            {
                "issue_number": i["issue_number"],
                "title": i["title"],
                "summary": i["summary"] or i["premise"],
                "cliffhanger": i["cliffhanger"],
            }
            for i in prior_rendered[-5:]
        ]

        world_facts = [e["content"] for e in self.get_continuity_events("world_fact")]
        open_threads = [e["content"] for e in self.get_continuity_events("open_thread")]
        director_notes = [e["content"] for e in self.get_continuity_events("director_note")]

        arc = self.get_arc_for_issue(target_issue_num)
        query_seed = " ".join([guidance, arc.get("goal", ""), " ".join(open_threads[:3])])
        search_hits = self.search(query_seed, limit=6)
        panel_callbacks = [
            f"Issue #{p['issue_number']} P{p['page_number']}.{p['panel_number']} — {p['dialogue_text']}"
            for p in search_hits["panels"]
            if int(p["issue_number"]) < target_issue_num and p["dialogue_text"]
        ]

        previously_on = (
            " | ".join(f"Issue #{r['issue_number']}: {r['summary']}" for r in recent_summaries)
            if recent_summaries
            else "Series premiere — no prior issues rendered yet."
        )

        return {
            "arc": arc,
            "previously_on": previously_on,
            "recent_summaries": recent_summaries,
            "world_facts": world_facts,
            "open_threads": open_threads,
            "director_notes": director_notes,
            "panel_callbacks": panel_callbacks[:6],
        }

    # ------------------------------------------------------------------
    # Import from / Export to AI_story.json
    # ------------------------------------------------------------------

    def import_from_json(self, json_path: Path):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        series = data.get("series") or {}
        for k, v in series.items():
            self.set_config(k, v)
        if "voices" in data:
            self.set_config("voices", data["voices"])
        if "_notes" in data:
            self.set_config("_notes", data["_notes"])

        for name, info in (data.get("cast") or {}).items():
            self.upsert_character(
                name=name,
                aliases=info.get("aliases") or [],
                role=info.get("role") or "",
                visual=info.get("visual") or "",
                voice=info.get("voice") or "",
                status=info.get("status") or "",
                required_traits=info.get("required_traits") or DEFAULT_REQUIRED_TRAITS.get(name, []),
            )

        for name, desc in (data.get("locations") or {}).items():
            self.upsert_location(name, str(desc))

        for arc in data.get("arcs") or []:
            self.upsert_arc(
                int(arc["arc_number"]),
                str(arc["name"]),
                str(arc["issue_range"]),
                str(arc["goal"]),
            )

        cont = data.get("continuity") or {}
        self.set_config("current_arc", int(cont.get("current_arc", 1)))
        for wf in cont.get("world_state") or []:
            self.add_continuity_event("world_fact", str(wf), issue_number=0)
        for ot in cont.get("open_threads") or []:
            self.add_continuity_event("open_thread", str(ot), issue_number=0)

        for iss in data.get("issues") or []:
            self.upsert_issue(iss)
            sp = iss.get("comic_script")
            if sp and Path(sp).is_file():
                try:
                    script_data = json.loads(Path(sp).read_text(encoding="utf-8"))
                    self.save_panels_from_script(int(iss["issue_number"]), script_data)
                except Exception:
                    pass

        self.rebuild_fts()

    def export_to_json(self, json_path: Path, backup: bool = True):
        meta = self.get_all_series_meta()
        voices = meta.pop("voices", {})
        notes = meta.pop("_notes", [])
        current_arc = meta.pop("current_arc", 1)

        issues = self.get_all_issues()
        rendered = [i for i in issues if i["status"] == "rendered"]
        previously_on = (
            " | ".join(f"Issue #{i['issue_number']}: {i['summary']}" for i in rendered[-5:])
            if rendered
            else "Series premiere — no prior issues rendered yet."
        )

        payload = {
            "_notes": notes or [
                "AI_story.json — Human-readable mirror synced from AI_series.db (SQLite + FTS5 Series Database).",
                "Run: python3 AI_Orchestrator_v3.py --status",
            ],
            "series": meta,
            "voices": voices,
            "cast": self.get_characters(),
            "locations": self.get_locations(),
            "arcs": self.get_arcs(),
            "continuity": {
                "current_arc": current_arc,
                "world_state": [e["content"] for e in self.get_continuity_events("world_fact")],
                "previously_on": previously_on,
                "open_threads": [e["content"] for e in self.get_continuity_events("open_thread")],
                "director_notes": [e["content"] for e in self.get_continuity_events("director_note")],
            },
            "issues": issues,
        }

        if backup and json_path.is_file():
            VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(json_path, VERSIONS_DIR / f"{json_path.stem}_{ts}{json_path.suffix}")

        tmp = json_path.with_name(f".{json_path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, json_path)


def main():
    p = argparse.ArgumentParser(description="SQLite + FTS5 Story Continuity Database for FRANKENSTEIN STACK")
    p.add_argument("--db", type=str, default=str(DEFAULT_DB), help="Path to AI_series.db")
    p.add_argument("--init-from", type=str, default=None, help="Import initial Series Bible from AI_story.json")
    p.add_argument("--export-json", type=str, default=None, help="Export DB snapshot back to AI_story.json")
    p.add_argument("--search", type=str, default=None, help="Full-text search across issues, panels, and continuity")
    p.add_argument("--show-issue", type=int, default=None, help="Print full stored issue + panel dialogue from DB")
    p.add_argument("--add-note", type=str, default=None, help="Add a guided director note into continuity_events")
    p.add_argument("--add-fact", type=str, default=None, help="Add a world_fact into continuity_events")
    p.add_argument("--add-thread", type=str, default=None, help="Add an open_thread into continuity_events")
    args = p.parse_args()

    with SeriesDB(args.db) as db:
        if args.init_from:
            src = Path(args.init_from).expanduser().resolve()
            db.import_from_json(src)
            print(f"[✓] Imported {src.name} into {db.db_path} ({len(db.get_all_issues())} issues, "
                  f"{db.conn.execute('SELECT COUNT(*) FROM panels').fetchone()[0]} panels)")
        if args.add_note:
            db.add_continuity_event("director_note", args.add_note)
            print(f"[✓] Added director note to {db.db_path.name}")
        if args.add_fact:
            db.add_continuity_event("world_fact", args.add_fact)
            print(f"[✓] Added world fact to {db.db_path.name}")
        if args.add_thread:
            db.add_continuity_event("open_thread", args.add_thread)
            print(f"[✓] Added open thread to {db.db_path.name}")
        if args.show_issue is not None:
            iss = db.get_issue(args.show_issue)
            if not iss:
                print(f"Issue #{args.show_issue} not found in {db.db_path.name}")
            else:
                print(f"\n=== ISSUE #{iss['issue_number']}: {iss['title']} [{iss['status'].upper()}] ===")
                print(f"Summary:     {iss['summary']}")
                print(f"Cliffhanger: {iss['cliffhanger']}")
                panels = db.get_panels_for_issue(args.show_issue)
                if panels:
                    print(f"Stored Panels ({len(panels)}):")
                    for pn in panels:
                        print(f"  P{pn['page_number']}.{pn['panel_number']} [{pn['speakers']}]: {pn['dialogue_text']}")
        if args.search:
            res = db.search(args.search)
            print(f"\n=== FTS5 Search Results for '{args.search}' ===")
            for i in res["issues"]:
                print(f"  [Issue #{i['issue_number']}] {i['title']} — {i['summary']}")
            for c in res["continuity"]:
                print(f"  [{c['event_type']} #{c['issue_number']}] {c['content']}")
            for pn in res["panels"]:
                print(f"  [Panel #{pn['issue_number']} P{pn['page_number']}.{pn['panel_number']}] {pn['dialogue_text']}")
        if args.export_json:
            dst = Path(args.export_json).expanduser().resolve()
            db.export_to_json(dst)
            print(f"[✓] Exported {db.db_path.name} -> {dst.name}")


if __name__ == "__main__":
    main()
