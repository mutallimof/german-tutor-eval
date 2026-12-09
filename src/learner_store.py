"""Your private vocabulary list and grammar notes, stored in a small SQLite file.

The file is data/learner/learner.db. It is git-ignored, because it is about you.
"""
import csv
import random
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("data/learner/learner.db")


def connect(path=None):
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS vocab (
            id INTEGER PRIMARY KEY, de TEXT UNIQUE, en TEXT, example TEXT, level TEXT,
            asked INTEGER DEFAULT 1, known INTEGER DEFAULT 0, again INTEGER DEFAULT 0,
            created TEXT, last_seen TEXT);
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY, title TEXT, body TEXT, level TEXT, created TEXT);
    """)
    return con


def now():
    return datetime.now().isoformat(timespec="seconds")


# ---------- vocabulary ----------
def add_vocab(de, en, example="", level="", path=None):
    """Add a word. If it is already there, count one more ask instead of duplicating it."""
    de, en = de.strip(), en.strip()
    if not de or not en:
        return False
    with connect(path) as con:
        cur = con.execute("SELECT id FROM vocab WHERE lower(de)=lower(?)", (de,))
        row = cur.fetchone()
        if row:
            con.execute("UPDATE vocab SET asked=asked+1, last_seen=? WHERE id=?", (now(), row["id"]))
        else:
            con.execute("INSERT INTO vocab (de,en,example,level,created,last_seen) VALUES (?,?,?,?,?,?)",
                        (de, en, example.strip(), level, now(), now()))
    return True


def list_vocab(path=None):
    with connect(path) as con:
        return [dict(r) for r in con.execute("SELECT * FROM vocab ORDER BY created DESC")]


def delete_vocab(de, path=None):
    with connect(path) as con:
        con.execute("DELETE FROM vocab WHERE lower(de)=lower(?)", (de.strip(),))


def next_review(path=None):
    """Pick a word to practise: words you often get wrong come up more often."""
    words = list_vocab(path)
    if not words:
        return None
    weights = [1 + 2 * w["again"] - 0.5 * min(w["known"], 2) for w in words]
    weights = [max(0.3, x) for x in weights]
    return random.choices(words, weights=weights, k=1)[0]


def mark_review(de, knew, path=None):
    col = "known" if knew else "again"
    with connect(path) as con:
        con.execute(f"UPDATE vocab SET {col}={col}+1, last_seen=? WHERE lower(de)=lower(?)", (now(), de.strip()))


def export_vocab_csv(out="data/learner/vocabulary.csv", path=None):
    rows = list_vocab(path)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["German", "English", "Example"])
        for r in rows:
            w.writerow([r["de"], r["en"], r["example"]])
    return out


# ---------- notes ----------
def add_note(title, body, level="", path=None):
    if not body.strip():
        return False
    with connect(path) as con:
        con.execute("INSERT INTO notes (title,body,level,created) VALUES (?,?,?,?)",
                    (title.strip() or "Notiz", body.strip(), level, now()))
    return True


def list_notes(path=None):
    with connect(path) as con:
        return [dict(r) for r in con.execute("SELECT * FROM notes ORDER BY created DESC")]


def delete_note(note_id, path=None):
    with connect(path) as con:
        con.execute("DELETE FROM notes WHERE id=?", (int(note_id),))
