"""Built-in SQLite demo database with synthetic analytics data.

When no DATABASE_URL is configured the app creates and seeds this in-memory
database so the entire pipeline can be demonstrated end-to-end without any
external infrastructure.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta


_conn: sqlite3.Connection | None = None


def get_demo_connection() -> sqlite3.Connection:
    """Return a module-level SQLite connection (created & seeded once)."""
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(":memory:", check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _seed_database(_conn)
    return _conn


def _seed_database(conn: sqlite3.Connection) -> None:
    """Create tables and populate them with realistic synthetic data."""
    cur = conn.cursor()
    rng = random.Random(42)

    # ── Tables ────────────────────────────────────────────────────────

    cur.execute("""
        CREATE TABLE users (
            user_id   INTEGER PRIMARY KEY,
            username  TEXT,
            created_at TEXT,
            age_group TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE user_cohorts (
            user_id    INTEGER,
            cohort     TEXT,
            joined_at  TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)

    cur.execute("""
        CREATE TABLE user_posts (
            post_id    INTEGER PRIMARY KEY,
            user_id    INTEGER,
            content    TEXT,
            created_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)

    cur.execute("""
        CREATE TABLE sentiment_scores (
            post_id         INTEGER,
            sentiment_score REAL,
            label           TEXT,
            FOREIGN KEY (post_id) REFERENCES user_posts(post_id)
        )
    """)

    cur.execute("""
        CREATE TABLE narrative_engagement (
            engagement_id INTEGER PRIMARY KEY,
            user_id       INTEGER,
            narrative     TEXT,
            engagement_type TEXT,
            created_at    TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)

    cur.execute("""
        CREATE TABLE content_shares (
            share_id   INTEGER PRIMARY KEY,
            user_id    INTEGER,
            post_id    INTEGER,
            shared_at  TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)

    cur.execute("""
        CREATE TABLE content_tags (
            post_id INTEGER,
            tag     TEXT,
            FOREIGN KEY (post_id) REFERENCES user_posts(post_id)
        )
    """)

    # ── Seed users ────────────────────────────────────────────────────

    cohorts = [
        "Economic Anxiety", "Climate Urgency", "Tech Optimism",
        "Healthcare Access", "Political Outrage", "Social Justice",
    ]
    age_groups = ["18-24", "25-34", "35-44", "45-54", "55+"]
    start_date = date(2024, 1, 1)

    users_data = []
    for uid in range(1, 2001):
        created = start_date + timedelta(days=rng.randint(0, 500))
        users_data.append((uid, f"user_{uid}", created.isoformat(), rng.choice(age_groups)))
    cur.executemany("INSERT INTO users VALUES (?,?,?,?)", users_data)

    # ── Assign cohorts (each user gets 1-2 cohorts) ───────────────────

    cohort_data = []
    for uid in range(1, 2001):
        n_cohorts = rng.choice([1, 1, 1, 2])
        for cohort in rng.sample(cohorts, n_cohorts):
            joined = start_date + timedelta(days=rng.randint(0, 500))
            cohort_data.append((uid, cohort, joined.isoformat()))
    cur.executemany("INSERT INTO user_cohorts VALUES (?,?,?)", cohort_data)

    # ── Seed posts & sentiment ────────────────────────────────────────
    # Economic Anxiety users get lower sentiment; Tech Optimism gets higher

    economic_users = set()
    tech_users = set()
    for uid, cohort, _ in cohort_data:
        if cohort == "Economic Anxiety":
            economic_users.add(uid)
        if cohort == "Tech Optimism":
            tech_users.add(uid)

    post_id = 0
    posts_data = []
    sentiment_data = []
    tags_data = []
    for uid in range(1, 2001):
        n_posts = rng.randint(2, 15)
        for _ in range(n_posts):
            post_id += 1
            created = start_date + timedelta(days=rng.randint(0, 700))
            posts_data.append((post_id, uid, f"Post content {post_id}", created.isoformat()))

            # Biased sentiment
            if uid in economic_users:
                score = rng.gauss(-0.3, 0.25)
            elif uid in tech_users:
                score = rng.gauss(0.4, 0.2)
            else:
                score = rng.gauss(0.05, 0.3)
            score = max(-1.0, min(1.0, score))
            label = "positive" if score > 0.1 else ("negative" if score < -0.1 else "neutral")
            sentiment_data.append((post_id, round(score, 4), label))

            # Tags
            if rng.random() < 0.3:
                tag = rng.choice(["climate", "economy", "tech", "health", "politics", "culture"])
                tags_data.append((post_id, tag))

    cur.executemany("INSERT INTO user_posts VALUES (?,?,?,?)", posts_data)
    cur.executemany("INSERT INTO sentiment_scores VALUES (?,?,?)", sentiment_data)
    cur.executemany("INSERT INTO content_tags VALUES (?,?)", tags_data)

    # ── Narrative engagement (climate peaks in summer) ─────────────────

    narratives = ["climate", "economy", "tech", "health", "politics"]
    engagement_types = ["view", "like", "comment", "share"]
    eng_data = []
    eid = 0
    for uid in range(1, 2001):
        n_eng = rng.randint(1, 20)
        for _ in range(n_eng):
            eid += 1
            day_offset = rng.randint(0, 700)
            eng_date = start_date + timedelta(days=day_offset)
            month = eng_date.month

            # Climate engagement peaks in summer
            narrative = rng.choice(narratives)
            if 6 <= month <= 8 and rng.random() < 0.4:
                narrative = "climate"

            eng_data.append((
                eid, uid, narrative,
                rng.choice(engagement_types),
                eng_date.isoformat(),
            ))
    cur.executemany("INSERT INTO narrative_engagement VALUES (?,?,?,?,?)", eng_data)

    # ── Content shares (tech optimism users share more) ───────────────

    share_data = []
    sid = 0
    for uid in range(1, 2001):
        base_shares = rng.randint(0, 5)
        if uid in tech_users:
            base_shares = int(base_shares * 1.5) + rng.randint(1, 4)
        for _ in range(base_shares):
            sid += 1
            shared_date = start_date + timedelta(days=rng.randint(0, 700))
            share_data.append((sid, uid, rng.randint(1, post_id), shared_date.isoformat()))
    cur.executemany("INSERT INTO content_shares VALUES (?,?,?,?)", share_data)

    conn.commit()


def get_demo_schema(table_name: str) -> list[dict]:
    """Return column info for a demo table."""
    conn = get_demo_connection()
    cur = conn.execute(f"PRAGMA table_info({table_name})")
    rows = cur.fetchall()
    return [
        {"column_name": r[1], "data_type": r[2], "is_nullable": "YES" if not r[3] else "NO"}
        for r in rows
    ]


def get_demo_tables() -> list[str]:
    """List all tables in the demo database."""
    conn = get_demo_connection()
    cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    return [r[0] for r in cur.fetchall()]
