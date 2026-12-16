"""Lightweight SQLite persistence adapter (upgradeable via DATABASE_URL) for SpineProfile."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_RAW_MEDIA_KEYS = frozenset(
    {
        "image",
        "images",
        "raw_image",
        "image_bytes",
        "image_b64",
        "xray_bytes",
        "xray_image",
        "frame_bytes",
        "video_bytes",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_metrics_payload(value: Any) -> Any:
    """Strip raw image buffers/bytes so only structured JSON metrics are stored."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise ValueError("Raw binary image/video bytes must not be stored in ProfileStore")
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in _RAW_MEDIA_KEYS:
                continue
            cleaned[key_str] = _sanitize_metrics_payload(v)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_metrics_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_metrics_payload(item) for item in value]
    return value


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt_bytes, n=16384, r=8, p=1)
    return f"{salt_bytes.hex()}:{digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    return hmac.compare_digest(digest.hex(), expected_hex)


class ProfileStore:
    """Stores users, SpineProfiles, screening runs, and workout sets as JSON metrics."""

    def __init__(self, db_path: Path | str = "exports/posebalance.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT UNIQUE,
                    password_hash TEXT,
                    is_guest INTEGER NOT NULL DEFAULT 1,
                    session_token TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS spine_profiles (
                    profile_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    tab1_json TEXT,
                    tab2_json TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS screening_runs (
                    run_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    tab TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (profile_id) REFERENCES spine_profiles(profile_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS workout_sets (
                    set_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    exercise TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (profile_id) REFERENCES spine_profiles(profile_id) ON DELETE CASCADE
                );
                """
            )

    def create_guest_session(self) -> dict[str, Any]:
        user_id = f"guest_{uuid.uuid4().hex[:12]}"
        profile_id = f"prof_{uuid.uuid4().hex[:12]}"
        session_token = secrets.token_urlsafe(24)
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO users (user_id, email, password_hash, is_guest, session_token, created_at) VALUES (?, NULL, NULL, 1, ?, ?)",
                (user_id, session_token, now),
            )
            conn.execute(
                "INSERT INTO spine_profiles (profile_id, user_id, tab1_json, tab2_json, updated_at) VALUES (?, ?, NULL, NULL, ?)",
                (profile_id, user_id, now),
            )
        return {
            "user_id": user_id,
            "profile_id": profile_id,
            "session_token": session_token,
            "is_guest": True,
            "email": None,
        }

    def register_user(self, email: str, password: str, guest_profile_id: str | None = None) -> dict[str, Any]:
        norm_email = str(email or "").strip().lower()
        if "@" not in norm_email or "." not in norm_email.split("@")[-1]:
            raise ValueError("Invalid email address")
        if len(str(password or "")) < 6:
            raise ValueError("Password must be at least 6 characters")

        user_id = f"user_{uuid.uuid4().hex[:12]}"
        session_token = secrets.token_urlsafe(24)
        pw_hash = _hash_password(password)
        now = _utc_now()

        with self._connect() as conn:
            existing = conn.execute("SELECT user_id FROM users WHERE email = ?", (norm_email,)).fetchone()
            if existing is not None:
                raise ValueError("Email already registered")
            conn.execute(
                "INSERT INTO users (user_id, email, password_hash, is_guest, session_token, created_at) VALUES (?, ?, ?, 0, ?, ?)",
                (user_id, norm_email, pw_hash, session_token, now),
            )
            profile_id: str | None = None
            if guest_profile_id:
                row = conn.execute(
                    "SELECT profile_id FROM spine_profiles WHERE profile_id = ?",
                    (guest_profile_id,),
                ).fetchone()
                if row is not None:
                    profile_id = str(row["profile_id"])
                    conn.execute(
                        "UPDATE spine_profiles SET user_id = ?, updated_at = ? WHERE profile_id = ?",
                        (user_id, now, profile_id),
                    )
            if profile_id is None:
                profile_id = f"prof_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "INSERT INTO spine_profiles (profile_id, user_id, tab1_json, tab2_json, updated_at) VALUES (?, ?, NULL, NULL, ?)",
                    (profile_id, user_id, now),
                )
        return {
            "user_id": user_id,
            "email": norm_email,
            "profile_id": profile_id,
            "session_token": session_token,
            "is_guest": False,
        }

    def login_user(self, email: str, password: str) -> dict[str, Any]:
        norm_email = str(email or "").strip().lower()
        with self._connect() as conn:
            user = conn.execute(
                "SELECT user_id, email, password_hash, is_guest FROM users WHERE email = ?",
                (norm_email,),
            ).fetchone()
            if user is None or not user["password_hash"] or not _verify_password(password, user["password_hash"]):
                raise ValueError("Invalid email or password")
            session_token = secrets.token_urlsafe(24)
            conn.execute(
                "UPDATE users SET session_token = ? WHERE user_id = ?",
                (session_token, user["user_id"]),
            )
            profile = conn.execute(
                "SELECT profile_id FROM spine_profiles WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
                (user["user_id"],),
            ).fetchone()
            profile_id = str(profile["profile_id"]) if profile is not None else f"prof_{uuid.uuid4().hex[:12]}"
            if profile is None:
                conn.execute(
                    "INSERT INTO spine_profiles (profile_id, user_id, tab1_json, tab2_json, updated_at) VALUES (?, ?, NULL, NULL, ?)",
                    (profile_id, user["user_id"], _utc_now()),
                )
        return {
            "user_id": str(user["user_id"]),
            "email": str(user["email"]),
            "profile_id": profile_id,
            "session_token": session_token,
            "is_guest": bool(user["is_guest"]),
        }

    def resolve_session(self, session_token: str) -> dict[str, Any] | None:
        if not session_token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.user_id, u.email, u.is_guest, p.profile_id
                FROM users u
                LEFT JOIN spine_profiles p ON p.user_id = u.user_id
                WHERE u.session_token = ?
                ORDER BY p.updated_at DESC
                LIMIT 1
                """,
                (session_token,),
            ).fetchone()
        if row is None or row["profile_id"] is None:
            return None
        return {
            "user_id": str(row["user_id"]),
            "email": row["email"],
            "is_guest": bool(row["is_guest"]),
            "profile_id": str(row["profile_id"]),
        }

    def save_screening_run(self, profile_id: str, tab: str, payload: dict[str, Any]) -> dict[str, Any]:
        clean = _sanitize_metrics_payload(payload)
        if not isinstance(clean, dict):
            raise ValueError("Screening payload must be a JSON object")
        tab_norm = str(tab).strip().lower()
        if tab_norm not in {"tab1_static", "tab1_gait", "tab2_xray", "tab3_coach"}:
            raise ValueError(f"Unsupported screening tab: {tab}")
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        serialized = json.dumps(clean, ensure_ascii=False)
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT profile_id, tab1_json FROM spine_profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown profile_id: {profile_id}")
            conn.execute(
                "INSERT INTO screening_runs (run_id, profile_id, tab, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, profile_id, tab_norm, serialized, now),
            )
            if tab_norm.startswith("tab1"):
                merged = json.loads(exists["tab1_json"]) if exists["tab1_json"] else {}
                merged.update(clean)
                conn.execute(
                    "UPDATE spine_profiles SET tab1_json = ?, updated_at = ? WHERE profile_id = ?",
                    (json.dumps(merged, ensure_ascii=False), now, profile_id),
                )
            elif tab_norm == "tab2_xray":
                conn.execute(
                    "UPDATE spine_profiles SET tab2_json = ?, updated_at = ? WHERE profile_id = ?",
                    (serialized, now, profile_id),
                )
        return {"run_id": run_id, "profile_id": profile_id, "tab": tab_norm, "created_at": now}

    def save_workout_set(self, profile_id: str, set_summary: dict[str, Any]) -> dict[str, Any]:
        clean = _sanitize_metrics_payload(set_summary)
        if not isinstance(clean, dict):
            raise ValueError("Workout set summary must be a JSON object")
        set_id = f"set_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        exercise = str(clean.get("exercise") or "Unknown")
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM spine_profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown profile_id: {profile_id}")
            conn.execute(
                "INSERT INTO workout_sets (set_id, profile_id, exercise, summary_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (set_id, profile_id, exercise, json.dumps(clean, ensure_ascii=False), now),
            )
            conn.execute(
                "UPDATE spine_profiles SET updated_at = ? WHERE profile_id = ?",
                (now, profile_id),
            )
        return {"set_id": set_id, "profile_id": profile_id, "exercise": exercise, "created_at": now}

    def get_profile_bundle(self, profile_id: str) -> dict[str, Any]:
        from .reconciliation import build_spine_profile_payload

        with self._connect() as conn:
            prof = conn.execute(
                "SELECT profile_id, user_id, tab1_json, tab2_json, updated_at FROM spine_profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            if prof is None:
                raise KeyError(f"Unknown profile_id: {profile_id}")
            runs_rows = conn.execute(
                "SELECT run_id, tab, payload_json, created_at FROM screening_runs WHERE profile_id = ? ORDER BY created_at ASC",
                (profile_id,),
            ).fetchall()
            sets_rows = conn.execute(
                "SELECT set_id, exercise, summary_json, created_at FROM workout_sets WHERE profile_id = ? ORDER BY created_at ASC",
                (profile_id,),
            ).fetchall()
        tab1_raw = json.loads(prof["tab1_json"]) if prof["tab1_json"] else None
        tab2_raw = json.loads(prof["tab2_json"]) if prof["tab2_json"] else None
        profile_payload = build_spine_profile_payload(
            profile_id=str(prof["profile_id"]),
            tab1_screening=tab1_raw,
            tab2_xray=tab2_raw,
        )
        return {
            "profile": profile_payload,
            "user_id": str(prof["user_id"]),
            "updated_at": str(prof["updated_at"]),
            "screening_runs": [
                {
                    "run_id": str(r["run_id"]),
                    "tab": str(r["tab"]),
                    "payload": json.loads(r["payload_json"]),
                    "created_at": str(r["created_at"]),
                }
                for r in runs_rows
            ],
            "workout_sets": [
                {
                    "set_id": str(s["set_id"]),
                    "exercise": str(s["exercise"]),
                    "summary": json.loads(s["summary_json"]),
                    "created_at": str(s["created_at"]),
                }
                for s in sets_rows
            ],
        }
