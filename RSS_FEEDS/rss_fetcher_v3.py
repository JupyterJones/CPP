#!/usr/bin/env python3
"""
rss_fetcher_v3.py — Untruncated RSS 2.0 + Atom Aggregator, Human Briefs & Used-Story Tracking
==============================================================================================
v3 upgrade (v2 archived to ./versions/rss_fetcher_v2.py):
  - Tracks used_in_issue on both items and human_briefs so any headline already turned into a
    FRANKENSTEIN STACK issue displays a pulsing crimson-red glow badge and is AUTOMATICALLY
    excluded from future issue queues (list_human_briefs(unused_only=True) / hide_used=True)!
"""

from __future__ import annotations

import argparse
import datetime
import email.utils
import html
import json
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

RSS_DIR = Path(__file__).resolve().parent
DEFAULT_FEEDS_JSON = RSS_DIR / "feeds.json"
DEFAULT_DB = RSS_DIR / "rss_feeds.db"
DEFAULT_LATEST_JSON = RSS_DIR / "latest.json"
DEFAULT_BRIEFS_JSON = RSS_DIR / "human_briefs.json"

USER_AGENT = "FrankensteinStack-RSS/2.0 (+https://frankenstein-stack.com/)"
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
BRACKET_ELLIPSIS_RE = re.compile(r"\s*\[\s*(?:\.\.\.|…|&#8230;)\s*\]\s*")


def clean_html(raw: str, max_len: int | None = None) -> str:
    txt = html.unescape(raw or "")
    txt = TAG_RE.sub(" ", txt)
    txt = BRACKET_ELLIPSIS_RE.sub(" ", txt)
    txt = WS_RE.sub(" ", txt).strip()
    if max_len is not None and len(txt) > max_len:
        txt = txt[: max_len].rstrip()
    return txt


def parse_pub_date(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    # RFC 2822 (RSS)
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc).isoformat(timespec="seconds")
    except Exception:
        pass
    # ISO 8601 (Atom)
    try:
        iso = raw.replace("Z", "+00:00")
        dt = datetime.datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc).isoformat(timespec="seconds")
    except Exception:
        return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def parse_feed_xml(xml_bytes: bytes) -> list[dict[str, str]]:
    """Parse both RSS 2.0 and Atom XML into a normalized list of item dicts."""
    root = ET.fromstring(xml_bytes)
    root_name = _local_name(root.tag)
    items: list[dict[str, str]] = []

    if root_name == "feed":
        # Atom feed
        for entry in root:
            if _local_name(entry.tag) != "entry":
                continue
            title = ""
            link = ""
            guid = ""
            summary = ""
            published = ""
            for child in entry:
                cn = _local_name(child.tag)
                if cn == "title" and not title:
                    title = "".join(child.itertext()).strip()
                elif cn == "id" and not guid:
                    guid = "".join(child.itertext()).strip()
                elif cn == "link":
                    rel = (child.attrib.get("rel") or "alternate").lower()
                    href = (child.attrib.get("href") or "").strip()
                    if href and (rel == "alternate" or not link):
                        link = href
                elif cn == "content":
                    c_txt = "".join(child.itertext()).strip()
                    if len(c_txt) > len(summary):
                        summary = c_txt
                elif cn == "summary" and not summary:
                    summary = "".join(child.itertext()).strip()
                elif cn in ("published", "updated") and not published:
                    published = "".join(child.itertext()).strip()
            if title and (link or guid):
                items.append(
                    {
                        "guid": guid or link,
                        "title": clean_html(title),
                        "link": link or guid,
                        "summary": clean_html(summary),
                        "published_at": parse_pub_date(published),
                    }
                )
    else:
        # RSS 2.0 / RDF
        for elem in root.iter():
            if _local_name(elem.tag) != "item":
                continue
            title = ""
            link = ""
            guid = ""
            summary = ""
            published = ""
            for child in elem:
                cn = _local_name(child.tag)
                if cn == "title" and not title:
                    title = "".join(child.itertext()).strip()
                elif cn == "link" and not link:
                    link = "".join(child.itertext()).strip()
                elif cn == "guid" and not guid:
                    guid = "".join(child.itertext()).strip()
                elif cn == "encoded":
                    c_txt = "".join(child.itertext()).strip()
                    if len(c_txt) > len(summary):
                        summary = c_txt
                elif cn == "description" and not summary:
                    summary = "".join(child.itertext()).strip()
                elif cn in ("pubdate", "date") and not published:
                    published = "".join(child.itertext()).strip()
            if title and (link or guid):
                items.append(
                    {
                        "guid": guid or link,
                        "title": clean_html(title),
                        "link": link or guid,
                        "summary": clean_html(summary),
                        "published_at": parse_pub_date(published),
                    }
                )
    return items


class RSSArchiveDB:
    def __init__(self, db_path: Path = DEFAULT_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS feeds (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                url TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL DEFAULT 'tech',
                enabled INTEGER NOT NULL DEFAULT 1,
                etag TEXT DEFAULT '',
                last_modified TEXT DEFAULT '',
                last_fetch_at TEXT DEFAULT '',
                last_status TEXT DEFAULT '',
                item_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feed_id TEXT NOT NULL,
                guid TEXT NOT NULL,
                title TEXT NOT NULL,
                link TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                published_at TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                starred INTEGER NOT NULL DEFAULT 0,
                sent_to_comic INTEGER NOT NULL DEFAULT 0,
                UNIQUE(feed_id, guid),
                FOREIGN KEY(feed_id) REFERENCES feeds(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_items_pub ON items(published_at DESC);
            CREATE INDEX IF NOT EXISTS idx_items_feed ON items(feed_id);
            CREATE INDEX IF NOT EXISTS idx_items_star ON items(starred);

            CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
                title, summary, feed_name, category,
                content='',
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS human_briefs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id INTEGER UNIQUE,
                source_name TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'cybersecurity',
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                jack_note TEXT NOT NULL DEFAULT '',
                sent_to_comic INTEGER NOT NULL DEFAULT 0,
                comic_event_id INTEGER DEFAULT NULL,
                used_in_issue INTEGER DEFAULT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        # Non-destructive schema migration for existing rss_feeds.db
        for tbl in ("items", "human_briefs"):
            cols = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({tbl})")}
            if "used_in_issue" not in cols:
                self.conn.execute(f"ALTER TABLE {tbl} ADD COLUMN used_in_issue INTEGER DEFAULT NULL")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def sync_feeds_from_json(self, feeds_json: Path = DEFAULT_FEEDS_JSON) -> list[dict[str, Any]]:
        if not feeds_json.is_file():
            return self.get_feeds()
        rows = json.loads(feeds_json.read_text(encoding="utf-8"))
        for f in rows:
            fid = str(f["id"]).strip()
            self.conn.execute(
                """
                INSERT INTO feeds (id, name, url, category, enabled)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    url=excluded.url,
                    category=excluded.category,
                    enabled=excluded.enabled
                """,
                (
                    fid,
                    str(f["name"]).strip(),
                    str(f["url"]).strip(),
                    str(f.get("category") or "tech").strip().lower(),
                    1 if f.get("enabled", True) else 0,
                ),
            )
        self.conn.commit()
        return self.get_feeds()

    def export_feeds_to_json(self, feeds_json: Path = DEFAULT_FEEDS_JSON) -> None:
        data = [
            {
                "id": f["id"],
                "name": f["name"],
                "url": f["url"],
                "category": f["category"],
                "enabled": bool(f["enabled"]),
            }
            for f in self.get_feeds()
        ]
        feeds_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def add_feed(self, name: str, url: str, category: str = "cybersecurity") -> dict[str, Any]:
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:28] or f"feed_{int(time.time())}"
        fid = slug
        suffix = 1
        while self.conn.execute("SELECT 1 FROM feeds WHERE id=?", (fid,)).fetchone():
            suffix += 1
            fid = f"{slug}_{suffix}"
        self.conn.execute(
            "INSERT INTO feeds (id, name, url, category, enabled) VALUES (?, ?, ?, ?, 1)",
            (fid, name.strip(), url.strip(), category.strip().lower() or "tech"),
        )
        self.conn.commit()
        self.export_feeds_to_json()
        return dict(self.conn.execute("SELECT * FROM feeds WHERE id=?", (fid,)).fetchone())

    def toggle_feed(self, feed_id: str, enabled: bool) -> None:
        self.conn.execute("UPDATE feeds SET enabled=? WHERE id=?", (1 if enabled else 0, feed_id))
        self.conn.commit()
        self.export_feeds_to_json()

    def get_feeds(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM feeds ORDER BY category, name")]

    def rebuild_fts(self) -> None:
        self.conn.execute("DROP TABLE IF EXISTS items_fts;")
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE items_fts USING fts5(
                title, summary, feed_name, category,
                content='',
                tokenize='porter unicode61'
            );
            """
        )
        self.conn.execute(
            """
            INSERT INTO items_fts (rowid, title, summary, feed_name, category)
            SELECT i.id, i.title, i.summary, f.name, f.category
            FROM items i JOIN feeds f ON f.id = i.feed_id
            """
        )
        self.conn.commit()

    def fetch_single_feed(self, feed: dict[str, Any], timeout: int = 18, force: bool = False) -> dict[str, Any]:
        url = feed["url"]
        headers = {"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.5"}
        if not force:
            if feed.get("etag"):
                headers["If-None-Match"] = feed["etag"]
            if feed.get("last_modified"):
                headers["If-Modified-Since"] = feed["last_modified"]

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        req = urllib.request.Request(url, headers=headers)
        added = 0
        status_msg = "OK"
        etag = feed.get("etag") or ""
        last_mod = feed.get("last_modified") or ""

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                etag = resp.headers.get("ETag") or etag
                last_mod = resp.headers.get("Last-Modified") or last_mod
                parsed = parse_feed_xml(raw_bytes)
                for it in parsed:
                    existing = self.conn.execute(
                        "SELECT id, summary FROM items WHERE feed_id=? AND guid=?",
                        (feed["id"], it["guid"]),
                    ).fetchone()
                    if existing is None:
                        self.conn.execute(
                            """
                            INSERT INTO items (feed_id, guid, title, link, summary, published_at, fetched_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                feed["id"],
                                it["guid"],
                                it["title"],
                                it["link"],
                                it["summary"],
                                it["published_at"],
                                now_iso,
                            ),
                        )
                        added += 1
                    elif force and it["summary"] != existing["summary"]:
                        self.conn.execute(
                            "UPDATE items SET title=?, summary=? WHERE id=?",
                            (it["title"], it["summary"], existing["id"]),
                        )
                status_msg = f"200 OK (+{added} new / {len(parsed)} seen)"
        except urllib.error.HTTPError as e:
            if e.code == 304:
                status_msg = "304 Not Modified (up to date)"
            else:
                status_msg = f"HTTP {e.code}: {e.reason}"
        except Exception as e:
            status_msg = f"Error: {str(e)[:120]}"

        cnt = self.conn.execute("SELECT COUNT(*) FROM items WHERE feed_id=?", (feed["id"],)).fetchone()[0]
        self.conn.execute(
            """
            UPDATE feeds
               SET etag=?, last_modified=?, last_fetch_at=?, last_status=?, item_count=?
             WHERE id=?
            """,
            (etag, last_mod, now_iso, status_msg, cnt, feed["id"]),
        )
        self.conn.commit()
        return {"id": feed["id"], "name": feed["name"], "added": added, "total": cnt, "status": status_msg}

    def fetch_all(self, timeout: int = 18, force: bool = False) -> list[dict[str, Any]]:
        self.sync_feeds_from_json()
        results = []
        for f in self.get_feeds():
            if not f["enabled"]:
                continue
            results.append(self.fetch_single_feed(f, timeout=timeout, force=force))
        self.rebuild_fts()
        self.export_latest_json()
        return results

    def query_items(
        self,
        q: str = "",
        category: str = "",
        feed_id: str = "",
        starred_only: bool = False,
        hide_used: bool = False,
        limit: int = 80,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        params: list[Any] = []
        where: list[str] = []

        if q.strip():
            tokens = [re.sub(r"[^a-zA-Z0-9_-]", "", tok) for tok in q.strip().split()]
            tokens = [f"{t}*" for t in tokens if t]
            if tokens:
                fts_q = " ".join(tokens)
                where.append("i.id IN (SELECT rowid FROM items_fts WHERE items_fts MATCH ?)")
                params.append(fts_q)

        if category.strip() and category.lower() != "all":
            where.append("f.category = ?")
            params.append(category.strip().lower())

        if feed_id.strip() and feed_id.lower() != "all":
            where.append("i.feed_id = ?")
            params.append(feed_id.strip())

        if starred_only:
            where.append("i.starred = 1")

        if hide_used:
            where.append("i.used_in_issue IS NULL")

        sql = (
            "SELECT i.*, f.name AS feed_name, f.category AS feed_category "
            "FROM items i JOIN feeds f ON f.id = i.feed_id "
            + ("WHERE " + " AND ".join(where) + " " if where else "")
            + "ORDER BY i.published_at DESC, i.id DESC LIMIT ? OFFSET ?"
        )
        params.extend([int(limit), max(0, int(offset))])
        return [dict(r) for r in self.conn.execute(sql, params)]

    def count_items(
        self,
        q: str = "",
        category: str = "",
        feed_id: str = "",
        starred_only: bool = False,
        hide_used: bool = False,
    ) -> int:
        params: list[Any] = []
        where: list[str] = []

        if q.strip():
            tokens = [re.sub(r"[^a-zA-Z0-9_-]", "", tok) for tok in q.strip().split()]
            tokens = [f"{t}*" for t in tokens if t]
            if tokens:
                fts_q = " ".join(tokens)
                where.append("i.id IN (SELECT rowid FROM items_fts WHERE items_fts MATCH ?)")
                params.append(fts_q)

        if category.strip() and category.lower() != "all":
            where.append("f.category = ?")
            params.append(category.strip().lower())

        if feed_id.strip() and feed_id.lower() != "all":
            where.append("i.feed_id = ?")
            params.append(feed_id.strip())

        if starred_only:
            where.append("i.starred = 1")

        if hide_used:
            where.append("i.used_in_issue IS NULL")

        sql = (
            "SELECT COUNT(*) FROM items i JOIN feeds f ON f.id = i.feed_id "
            + ("WHERE " + " AND ".join(where) if where else "")
        )
        return int(self.conn.execute(sql, params).fetchone()[0])

    def set_starred(self, item_id: int, starred: bool) -> dict[str, Any] | None:
        self.conn.execute("UPDATE items SET starred=? WHERE id=?", (1 if starred else 0, int(item_id)))
        self.conn.commit()
        r = self.conn.execute(
            "SELECT i.*, f.name AS feed_name, f.category AS feed_category FROM items i JOIN feeds f ON f.id=i.feed_id WHERE i.id=?",
            (int(item_id),),
        ).fetchone()
        return dict(r) if r else None

    def mark_sent_to_comic(self, item_id: int) -> dict[str, Any] | None:
        self.conn.execute("UPDATE items SET sent_to_comic=1, starred=1 WHERE id=?", (int(item_id),))
        self.conn.commit()
        r = self.conn.execute(
            "SELECT i.*, f.name AS feed_name, f.category AS feed_category FROM items i JOIN feeds f ON f.id=i.feed_id WHERE i.id=?",
            (int(item_id),),
        ).fetchone()
        return dict(r) if r else None

    def get_item(self, item_id: int) -> dict[str, Any] | None:
        r = self.conn.execute(
            "SELECT i.*, f.name AS feed_name, f.category AS feed_category FROM items i JOIN feeds f ON f.id=i.feed_id WHERE i.id=?",
            (int(item_id),),
        ).fetchone()
        return dict(r) if r else None

    def get_brief_for_item(self, item_id: int) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM human_briefs WHERE item_id=?", (int(item_id),)).fetchone()
        return dict(r) if r else None

    def list_human_briefs(self, unused_only: bool = False) -> list[dict[str, Any]]:
        if unused_only:
            return [
                dict(r)
                for r in self.conn.execute(
                    "SELECT * FROM human_briefs WHERE used_in_issue IS NULL ORDER BY updated_at DESC, id DESC"
                )
            ]
        return [dict(r) for r in self.conn.execute("SELECT * FROM human_briefs ORDER BY updated_at DESC, id DESC")]

    def mark_used_in_issue(self, item_id: int, issue_number: int | None) -> dict[str, Any] | None:
        val = int(issue_number) if issue_number else None
        self.conn.execute("UPDATE items SET used_in_issue=? WHERE id=?", (val, int(item_id)))
        self.conn.execute("UPDATE human_briefs SET used_in_issue=? WHERE item_id=?", (val, int(item_id)))
        self.conn.commit()
        self.export_human_briefs_json()
        self.export_latest_json()
        return self.get_item(item_id)

    def save_human_brief(
        self,
        item_id: int,
        title: str,
        body: str,
        jack_note: str = "",
        sent_to_comic: bool = False,
        comic_event_id: int | None = None,
    ) -> dict[str, Any]:
        item = self.get_item(item_id)
        if not item:
            raise ValueError(f"Item {item_id} not found")
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        self.conn.execute(
            """
            INSERT INTO human_briefs (item_id, source_name, source_url, category, title, body, jack_note, sent_to_comic, comic_event_id, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                title=excluded.title,
                body=excluded.body,
                jack_note=excluded.jack_note,
                sent_to_comic=MAX(human_briefs.sent_to_comic, excluded.sent_to_comic),
                comic_event_id=COALESCE(excluded.comic_event_id, human_briefs.comic_event_id),
                updated_at=excluded.updated_at
            """,
            (
                int(item_id),
                item["feed_name"],
                item["link"],
                item["feed_category"],
                title.strip(),
                body.strip(),
                jack_note.strip(),
                1 if sent_to_comic else 0,
                comic_event_id,
                now_iso,
            ),
        )
        self.conn.execute(
            "UPDATE items SET starred=1, sent_to_comic=MAX(sent_to_comic, ?) WHERE id=?",
            (1 if sent_to_comic else 0, int(item_id)),
        )
        self.conn.commit()
        self.export_human_briefs_json()
        return self.get_brief_for_item(item_id)

    def delete_human_brief(self, brief_id: int) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM human_briefs WHERE id=?", (int(brief_id),)).fetchone()
        if not r:
            return None
        row = dict(r)
        self.conn.execute("DELETE FROM human_briefs WHERE id=?", (int(brief_id),))
        if row.get("item_id"):
            self.conn.execute("UPDATE items SET sent_to_comic=0 WHERE id=?", (int(row["item_id"]),))
        self.conn.commit()
        self.export_human_briefs_json()
        return row

    def export_human_briefs_json(self, out_path: Path = DEFAULT_BRIEFS_JSON) -> None:
        payload = {
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "briefs": self.list_human_briefs(),
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def export_latest_json(self, out_path: Path = DEFAULT_LATEST_JSON, limit: int = 100) -> None:
        payload = {
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "feeds": self.get_feeds(),
            "items": self.query_items(limit=limit),
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch live RSS feeds into ./RSS_FEEDS/rss_feeds.db")
    p.add_argument("--force", action="store_true", help="Ignore ETag/Last-Modified cache")
    p.add_argument("--timeout", type=int, default=18, help="Per-feed HTTP timeout in seconds")
    args = p.parse_args()

    db = RSSArchiveDB()
    try:
        results = db.fetch_all(timeout=args.timeout, force=args.force)
        total_new = sum(r["added"] for r in results)
        print(f"=== RSS FETCH COMPLETE (+{total_new} new items) ===")
        for r in results:
            print(f"  - {r['name']:24s} | {r['status']} (stored: {r['total']})")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
