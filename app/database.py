"""
Turbofan RUL Decision-Support System - Database & Authentication Module
Uses Python's standard library (sqlite3, hashlib, secrets) with zero external dependencies.
"""

import json
import re
import secrets
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = APP_DIR / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "app.db"
DEFAULT_USERS_JSON = APP_DIR / "users.json"
DEFAULT_USERS_BAK = APP_DIR / "users.json.bak"

PBKDF2_ITERATIONS = 600_000
SALT_BYTES = 16

FLEET_MANAGER_EXACT_ALLOWLIST = {
    "fleet manager",
    "fleet manager (admin)",
    "admin",
    "administrator",
}

FIELD_TECHNICIAN_EXACT_ALLOWLIST = {
    "field technician",
    "field technician (user)",
    "technician",
    "user",
    "operator",
}

USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]{3,50}$")


# -----------------------------------------------------------------------------
# Database Connection & Initialization
# -----------------------------------------------------------------------------
def get_db_connection(
    db_path: Optional[Path | str] = None, timeout: float = 10.0
) -> sqlite3.Connection:
    """Returns an active SQLite connection with foreign keys enabled."""
    target_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), timeout=timeout)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db_schema(db_path: Optional[Path | str] = None) -> None:
    """Initializes the database schema if tables do not exist."""
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt_hex TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('Field Technician', 'Fleet Manager')),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS migration_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    total_records INTEGER NOT NULL,
                    imported_count INTEGER NOT NULL,
                    skipped_count INTEGER NOT NULL,
                    failed_count INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('SUCCESS_COMPLETE', 'PARTIAL_WITH_SKIPPED', 'FAILED')),
                    details_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inspection_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    unit_id INTEGER NOT NULL,
                    observed_cycle INTEGER,
                    technician_username TEXT NOT NULL,
                    predicted_rul REAL NOT NULL,
                    actual_rul REAL,
                    status_label TEXT NOT NULL,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS system_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_trail (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_username TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    target_username TEXT,
                    details TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS manager_invites (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code_hash TEXT UNIQUE NOT NULL,
                    label TEXT,
                    created_by TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP NOT NULL,
                    used_by TEXT,
                    used_at TIMESTAMP,
                    is_revoked INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    priority TEXT NOT NULL CHECK(priority IN ('High', 'Medium', 'General')),
                    created_by TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS alert_acknowledgements (
                    alert_id INTEGER NOT NULL,
                    technician_username TEXT NOT NULL,
                    acknowledged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (alert_id, technician_username),
                    FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE CASCADE
                );
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(inspection_notes)").fetchall()
            }
            if "observed_cycle" not in cols:
                conn.execute("ALTER TABLE inspection_notes ADD COLUMN observed_cycle INTEGER")
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# Cryptographic Password Utilities (PBKDF2-HMAC-SHA256, 600k iters)
# -----------------------------------------------------------------------------
import hashlib


def hash_password(password: str, salt: Optional[bytes] = None) -> Tuple[str, str]:
    """
    Hashes a password with PBKDF2-HMAC-SHA256 using 600,000 iterations.
    Returns (hash_hex, salt_hex).
    """
    if salt is None:
        salt = secrets.token_bytes(SALT_BYTES)
    derived = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return derived.hex(), salt.hex()


def verify_password(password: str, stored_hash_hex: str, salt_hex: str) -> bool:
    """Verifies a password using constant-time comparison."""
    salt = bytes.fromhex(salt_hex)
    computed_hash_hex, _ = hash_password(password, salt=salt)
    return secrets.compare_digest(computed_hash_hex, stored_hash_hex)


# -----------------------------------------------------------------------------
# Legacy Migration Protocol (users.json -> SQLite)
# -----------------------------------------------------------------------------
def preserve_legacy_files(
    json_path: Path = DEFAULT_USERS_JSON, bak_path: Path = DEFAULT_USERS_BAK
) -> bool:
    """
    Preserves users.json by creating users.json.bak if not present.
    Never overwrites an existing backup. Original users.json is never deleted.
    """
    if json_path.exists() and not bak_path.exists():
        import shutil

        shutil.copy2(str(json_path), str(bak_path))
        return True
    return False


def get_migration_status(db_path: Optional[Path | str] = None) -> Optional[str]:
    """Returns the recorded migration status from system_settings, if any."""
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT value FROM system_settings WHERE key = 'migration_status'"
        )
        row = cursor.fetchone()
        return row["value"] if row else None
    finally:
        conn.close()


def run_legacy_migration(
    json_path: Path = DEFAULT_USERS_JSON,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Atomically migrates accounts from users.json to SQLite with exact role allowlists
    and password redaction from all logs and diagnostics.
    """
    report: Dict[str, Any] = {
        "total_records": 0,
        "imported_count": 0,
        "skipped_count": 0,
        "failed_count": 0,
        "status": "FAILED",
        "skipped_details": [],
        "imported_usernames": [],
        "error_message": None,
    }

    if not json_path.exists():
        report["status"] = "SUCCESS_COMPLETE"
        report["error_message"] = "No legacy users.json file to migrate."
        return report

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except Exception as e:
        report["failed_count"] = 1
        report["status"] = "FAILED"
        report["error_message"] = f"Failed to read legacy users.json: {e}"
        _record_migration_failure(report, db_path=db_path)
        return report

    if not isinstance(raw_data, dict):
        report["failed_count"] = 1
        report["status"] = "FAILED"
        report["error_message"] = "Invalid users.json format: top-level must be an object."
        _record_migration_failure(report, db_path=db_path)
        return report

    report["total_records"] = len(raw_data)
    valid_accounts: List[Dict[str, str]] = []
    seen_usernames = set()

    # Pre-validation & normalization pass
    for key_raw, payload in raw_data.items():
        if not isinstance(payload, dict):
            report["skipped_details"].append(
                {
                    "username": str(key_raw),
                    "reason": "Payload is not a JSON object",
                    "payload_redacted": {"key": str(key_raw)},
                }
            )
            report["skipped_count"] += 1
            continue

        raw_name = str(payload.get("name", "")).strip()
        raw_password = str(payload.get("password", ""))
        raw_role = str(payload.get("role", "")).strip()

        # Build redacted payload for reporting (NEVER include plaintext password)
        redacted_payload = {
            "name": raw_name,
            "role": raw_role,
            "password": "[REDACTED]",
        }

        # 1. Validate username
        norm_username = str(key_raw).strip().lower()
        if not USERNAME_PATTERN.match(norm_username):
            report["skipped_details"].append(
                {
                    "username": norm_username or str(key_raw),
                    "reason": "Invalid username format (must be 3-50 alphanumeric, _, ., -)",
                    "payload_redacted": redacted_payload,
                }
            )
            report["skipped_count"] += 1
            continue

        # In-memory duplicate check
        if norm_username in seen_usernames:
            report["skipped_details"].append(
                {
                    "username": norm_username,
                    "reason": "Duplicate username after normalization",
                    "payload_redacted": redacted_payload,
                }
            )
            report["skipped_count"] += 1
            continue
        seen_usernames.add(norm_username)

        # 2. Validate password
        if not raw_password:
            report["skipped_details"].append(
                {
                    "username": norm_username,
                    "reason": "Missing or empty password",
                    "payload_redacted": redacted_payload,
                }
            )
            report["skipped_count"] += 1
            continue

        # 3. Validate role via exact allowlists
        norm_role = raw_role.lower()
        if norm_role in FLEET_MANAGER_EXACT_ALLOWLIST:
            canonical_role = "Fleet Manager"
        elif norm_role in FIELD_TECHNICIAN_EXACT_ALLOWLIST:
            canonical_role = "Field Technician"
        else:
            report["skipped_details"].append(
                {
                    "username": norm_username,
                    "reason": f"Ambiguous or unrecognized role: '{raw_role}' (not in exact allowlist)",
                    "payload_redacted": redacted_payload,
                }
            )
            report["skipped_count"] += 1
            continue

        # Hash password in-memory (plaintext is discarded)
        pw_hash, salt_hex = hash_password(raw_password)
        valid_accounts.append(
            {
                "username": norm_username,
                "password_hash": pw_hash,
                "salt_hex": salt_hex,
                "full_name": raw_name or norm_username,
                "role": canonical_role,
            }
        )

    # Database insertion in a single atomic transaction
    conn = get_db_connection(db_path=db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.cursor()

        for acc in valid_accounts:
            cursor.execute(
                """
                INSERT INTO users (username, password_hash, salt_hex, full_name, role)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(username) DO NOTHING
                """,
                (
                    acc["username"],
                    acc["password_hash"],
                    acc["salt_hex"],
                    acc["full_name"],
                    acc["role"],
                ),
            )
            if cursor.rowcount > 0:
                report["imported_count"] += 1
                report["imported_usernames"].append(acc["username"])
            else:
                report["skipped_count"] += 1
                report["skipped_details"].append(
                    {
                        "username": acc["username"],
                        "reason": "Account already exists in database",
                        "payload_redacted": {
                            "name": acc["full_name"],
                            "role": acc["role"],
                            "password": "[REDACTED]",
                        },
                    }
                )

        # Determine terminal migration outcome
        if report["skipped_count"] == 0 and report["failed_count"] == 0:
            terminal_status = "SUCCESS_COMPLETE"
        else:
            terminal_status = "PARTIAL_WITH_SKIPPED"
        report["status"] = terminal_status

        # Write migration log (zero plaintext passwords in details_json)
        cursor.execute(
            """
            INSERT INTO migration_log 
            (total_records, imported_count, skipped_count, failed_count, status, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                report["total_records"],
                report["imported_count"],
                report["skipped_count"],
                report["failed_count"],
                terminal_status,
                json.dumps(
                    {
                        "imported": report["imported_usernames"],
                        "skipped": report["skipped_details"],
                    }
                ),
            ),
        )

        cursor.execute(
            "INSERT OR REPLACE INTO system_settings (key, value) VALUES ('migration_status', ?)",
            (terminal_status,),
        )
        conn.commit()
    except Exception as exc:
        conn.rollback()
        report["failed_count"] = 1
        report["status"] = "FAILED"
        report["error_message"] = f"Database error during migration: {exc}"
        _record_migration_failure(report, db_path=db_path)
    finally:
        conn.close()

    return report


def _record_migration_failure(
    report: Dict[str, Any], db_path: Optional[Path | str] = None
) -> None:
    """
    Attempts to record FAILED status in a separate independent transaction.
    If recording fails, catches exception and reports honestly without false claims.
    """
    try:
        log_conn = get_db_connection(db_path=db_path)
        try:
            with log_conn:
                log_conn.execute("BEGIN IMMEDIATE")
                log_conn.execute(
                    """
                    INSERT INTO migration_log 
                    (total_records, imported_count, skipped_count, failed_count, status, details_json)
                    VALUES (?, ?, ?, ?, 'FAILED', ?)
                    """,
                    (
                        report["total_records"],
                        report["imported_count"],
                        report["skipped_count"],
                        report["failed_count"],
                        json.dumps({"error": report.get("error_message")}),
                    ),
                )
                log_conn.execute(
                    "INSERT OR REPLACE INTO system_settings (key, value) VALUES ('migration_status', 'FAILED')"
                )
            report["failure_logged_successfully"] = True
        finally:
            log_conn.close()
    except Exception as log_err:
        report["failure_logged_successfully"] = False
        report["failure_logging_error"] = str(log_err)


# -----------------------------------------------------------------------------
# Manager Bootstrap Protocol (Eligible iff ZERO Fleet Managers exist)
# -----------------------------------------------------------------------------
def is_manager_bootstrap_eligible(db_path: Optional[Path | str] = None) -> bool:
    """
    Checks if initial manager bootstrap is available.
    Returns True IF AND ONLY IF zero Fleet Manager accounts exist.
    """
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'Fleet Manager'")
        count = cursor.fetchone()[0]
        return count == 0
    finally:
        conn.close()


def create_initial_manager_atomic(
    username: str,
    password_hash: str,
    salt_hex: str,
    full_name: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """
    Atomically creates the single initial Fleet Manager if and only if
    zero Fleet Manager accounts exist. Existing technician accounts remain intact.
    """
    norm_username = username.lower().strip()
    if not USERNAME_PATTERN.match(norm_username):
        raise ValueError("Invalid username format (must be 3-50 alphanumeric, _, ., -)")

    conn = get_db_connection(db_path=db_path)
    try:
        # Acquire reserved write lock; competing transactions wait up to busy_timeout
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.cursor()

        # Recheck manager count inside the locked transaction
        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'Fleet Manager'")
        manager_count = cursor.fetchone()[0]

        if manager_count > 0:
            conn.rollback()
            raise PermissionError(
                "Bootstrap unavailable: An existing Fleet Manager account already exists."
            )

        cursor.execute(
            """
            INSERT INTO users (username, password_hash, salt_hex, full_name, role)
            VALUES (?, ?, ?, ?, 'Fleet Manager')
            """,
            (norm_username, password_hash, salt_hex, full_name.strip()),
        )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# User Account Management & Role Protections
# -----------------------------------------------------------------------------
def create_technician_account(
    username: str,
    password_hash: str,
    salt_hex: str,
    full_name: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """Public registration: Creates ONLY Field Technician accounts."""
    norm_username = username.lower().strip()
    if not USERNAME_PATTERN.match(norm_username):
        raise ValueError("Invalid username format (must be 3-50 alphanumeric, _, ., -)")

    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO users (username, password_hash, salt_hex, full_name, role)
                VALUES (?, ?, ?, ?, 'Field Technician')
                """,
                (norm_username, password_hash, salt_hex, full_name.strip()),
            )
        return True
    finally:
        conn.close()


def authenticate_user(
    username: str, password: str, db_path: Optional[Path | str] = None
) -> Optional[Dict[str, Any]]:
    """Authenticates a user against SQLite. Returns user dict or None."""
    norm_username = username.lower().strip()
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, username, password_hash, salt_hex, full_name, role FROM users WHERE username = ?",
            (norm_username,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        if verify_password(password, row["password_hash"], row["salt_hex"]):
            with conn:
                conn.execute(
                    "UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?",
                    (row["id"],),
                )
            return {
                "id": row["id"],
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
            }
        return None
    finally:
        conn.close()


def get_user(
    username: str, db_path: Optional[Path | str] = None
) -> Optional[Dict[str, Any]]:
    """Fetches user details by username."""
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, username, full_name, role, created_at, last_login FROM users WHERE username = ?",
            (username.lower().strip(),),
        )
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_all_users(db_path: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """Returns all users in the system."""
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, username, full_name, role, created_at, last_login FROM users ORDER BY id ASC"
        )
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


def elevate_user_role(
    target_username: str,
    new_role: str,
    acting_manager_username: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """
    Changes a user's role atomically with audit logging.
    - Acting user MUST be verified in SQLite as an existing Fleet Manager.
    - Prevents self-demotion.
    - Prevents demoting the last remaining Fleet Manager.
    - Rolls back if audit logging fails.
    """
    if new_role not in ("Field Technician", "Fleet Manager"):
        raise ValueError("Invalid target role")

    norm_target = target_username.lower().strip()
    norm_acting = acting_manager_username.lower().strip()

    # Invariant: Prevent self-demotion
    if norm_target == norm_acting and new_role != "Fleet Manager":
        raise PermissionError("Fleet Managers cannot demote their own account.")

    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            # Server-side / DB-side verification of acting manager inside transaction
            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError("Only an existing Fleet Manager can modify user roles.")

            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_target,))
            row = cursor.fetchone()
            if not row:
                raise ValueError("Target user not found")

            old_role = row["role"]

            # Invariant: Prevent demoting last Fleet Manager
            if old_role == "Fleet Manager" and new_role != "Fleet Manager":
                cursor.execute(
                    "SELECT COUNT(*) FROM users WHERE role = 'Fleet Manager'"
                )
                manager_count = cursor.fetchone()[0]
                if manager_count <= 1:
                    raise PermissionError(
                        "Cannot demote the last remaining Fleet Manager."
                    )

            cursor.execute(
                "UPDATE users SET role = ? WHERE username = ?",
                (new_role, norm_target),
            )
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'ROLE_ELEVATION', ?, ?)
                """,
                (norm_acting, norm_target, f"Role changed from {old_role} to {new_role}"),
            )
        return True
    finally:
        conn.close()


def create_fleet_manager_by_admin(
    username: str,
    password: str,
    full_name: str,
    acting_manager_username: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """
    Creates a new Fleet Manager account atomically with audit logging.
    - Acting user MUST be verified in SQLite as an existing Fleet Manager.
    - Enforces username format and strong password requirements.
    - Rolls back if audit logging fails.
    """
    norm_username = username.lower().strip()
    norm_acting = acting_manager_username.lower().strip()
    clean_name = full_name.strip()

    if not clean_name:
        raise ValueError("Full name is required.")
    if not USERNAME_PATTERN.match(norm_username):
        raise ValueError("Invalid username format (must be 3-50 alphanumeric, _, ., -)")

    pw_checks = validate_password_strength(password)
    if not pw_checks["all_pass"]:
        raise ValueError(
            "Password does not meet strength requirements (min 12 chars, upper, lower, digit, special)."
        )

    pw_hash, salt_hex = hash_password(password)

    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            # Server-side / DB-side verification of acting manager inside transaction
            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError(
                    "Only an existing Fleet Manager can create Fleet Manager accounts."
                )

            cursor.execute(
                """
                INSERT INTO users (username, password_hash, salt_hex, full_name, role)
                VALUES (?, ?, ?, ?, 'Fleet Manager')
                """,
                (norm_username, pw_hash, salt_hex, clean_name),
            )
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'MANAGER_CREATED', ?, ?)
                """,
                (norm_acting, norm_username, f"Created Fleet Manager account '{norm_username}'"),
            )
        return True
    finally:
        conn.close()


def delete_user_account(
    target_username: str,
    acting_manager_username: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """
    Deletes a user account atomically with audit logging.
    - Acting user MUST be verified in SQLite as an existing Fleet Manager.
    - Prevents self-deletion.
    - Prevents deleting the last remaining Fleet Manager.
    - Rolls back if audit logging fails.
    """
    norm_target = target_username.lower().strip()
    norm_acting = acting_manager_username.lower().strip()

    # Invariant: Prevent self-deletion
    if norm_target == norm_acting:
        raise PermissionError("Fleet Managers cannot delete their own account.")

    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            # Server-side / DB-side verification of acting manager inside transaction
            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError("Only an existing Fleet Manager can delete accounts.")

            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_target,))
            row = cursor.fetchone()
            if not row:
                raise ValueError("Target user not found")

            deleted_role = row["role"]

            # Invariant: Prevent deleting last Fleet Manager
            if deleted_role == "Fleet Manager":
                cursor.execute(
                    "SELECT COUNT(*) FROM users WHERE role = 'Fleet Manager'"
                )
                manager_count = cursor.fetchone()[0]
                if manager_count <= 1:
                    raise PermissionError(
                        "Cannot delete the last remaining Fleet Manager."
                    )

            cursor.execute("DELETE FROM users WHERE username = ?", (norm_target,))
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'ACCOUNT_DELETION', ?, ?)
                """,
                (norm_acting, norm_target, f"Deleted {deleted_role} account '{norm_target}'"),
            )
        return True
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# Threshold Configuration (Enforcing Low < Advisory)
# -----------------------------------------------------------------------------
def get_thresholds(
    db_path: Optional[Path | str] = None,
) -> Tuple[float, float]:
    """Returns (low_threshold, advisory_threshold). Defaults to (20.0, 50.0)."""
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT key, value FROM system_settings WHERE key IN ('low_threshold', 'advisory_threshold')"
        )
        settings = {r["key"]: float(r["value"]) for r in cursor.fetchall()}
        low = settings.get("low_threshold", 20.0)
        advisory = settings.get("advisory_threshold", 50.0)
        return low, advisory
    finally:
        conn.close()


def set_thresholds(
    low: float, advisory: float, db_path: Optional[Path | str] = None
) -> None:
    """Sets low and advisory thresholds. Enforces low < advisory."""
    if low >= advisory:
        raise ValueError(
            f"Low threshold ({low}) must be strictly less than Advisory threshold ({advisory})."
        )
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO system_settings (key, value) VALUES ('low_threshold', ?)",
                (str(low),),
            )
            conn.execute(
                "INSERT OR REPLACE INTO system_settings (key, value) VALUES ('advisory_threshold', ?)",
                (str(advisory),),
            )
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# Inspection Notes Persistence
# -----------------------------------------------------------------------------
MAX_INSPECTION_NOTE_LEN = 1000
MIN_INSPECTION_NOTE_LEN = 5


def add_inspection_note(
    unit_id: int,
    technician_username: str,
    predicted_rul: float,
    actual_rul: Optional[float],
    status_label: str,
    notes: str,
    observed_cycle: Optional[int] = None,
    db_path: Optional[Path | str] = None,
) -> int:
    """Validates and persists an inspection observation note."""
    if not isinstance(unit_id, int) or unit_id < 1:
        raise ValueError("Simulated Engine ID must be a positive integer.")
    clean_author = technician_username.strip().lower()
    if not clean_author:
        raise ValueError("Author username is required.")
    clean_notes = notes.strip()
    if len(clean_notes) < MIN_INSPECTION_NOTE_LEN:
        raise ValueError(
            f"Observation must be at least {MIN_INSPECTION_NOTE_LEN} characters."
        )
    if len(clean_notes) > MAX_INSPECTION_NOTE_LEN:
        raise ValueError(
            f"Observation cannot exceed {MAX_INSPECTION_NOTE_LEN} characters."
        )
    if observed_cycle is not None and observed_cycle < 1:
        raise ValueError("Observed cycle must be a positive integer.")

    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO inspection_notes 
                (unit_id, observed_cycle, technician_username, predicted_rul, actual_rul, status_label, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    unit_id,
                    observed_cycle,
                    clean_author,
                    predicted_rul,
                    actual_rul,
                    status_label,
                    clean_notes,
                ),
            )
            return cursor.lastrowid
    finally:
        conn.close()


def get_inspection_notes(
    limit: int = 200, db_path: Optional[Path | str] = None
) -> List[Dict[str, Any]]:
    """Returns recent inspection notes."""
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, unit_id, observed_cycle, technician_username, predicted_rul, actual_rul, 
                   status_label, notes, created_at 
            FROM inspection_notes 
            ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


def delete_inspection_note_by_manager(
    note_id: int,
    acting_manager_username: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """
    Deletes an inspection observation atomically with audit logging.
    - Acting user MUST be verified in SQLite as an existing Fleet Manager.
    - Rolls back if audit logging fails.
    """
    norm_acting = acting_manager_username.lower().strip()
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError(
                    "Only an existing Fleet Manager can delete inspection observations."
                )

            cursor.execute(
                "SELECT id, unit_id, technician_username FROM inspection_notes WHERE id = ?",
                (note_id,),
            )
            note_row = cursor.fetchone()
            if not note_row:
                raise ValueError(f"Inspection observation #{note_id} not found.")

            cursor.execute("DELETE FROM inspection_notes WHERE id = ?", (note_id,))
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'INSPECTION_NOTE_DELETED', ?, ?)
                """,
                (
                    norm_acting,
                    note_row["technician_username"],
                    f"Deleted inspection note #{note_id} for Unit #{note_row['unit_id']}",
                ),
            )
        return True
    finally:
        conn.close()

# -----------------------------------------------------------------------------
# Password Strength Validation (New password creation only)
# Applies to: bootstrap, public registration, and account recovery.
# NEVER applied retroactively to already-migrated accounts.
# -----------------------------------------------------------------------------
def validate_password_strength(password: str) -> Dict[str, bool]:
    """
    Validates a candidate password against project-defined strength requirements.
    Returns a dict of individual criteria and an overall 'all_pass' flag.
    Does NOT raise; callers check 'all_pass'.
    """
    checks = {
        "length_ok": len(password) >= 12,
        "has_upper": bool(re.search(r"[A-Z]", password)),
        "has_lower": bool(re.search(r"[a-z]", password)),
        "has_digit": bool(re.search(r"[0-9]", password)),
        "has_special": bool(re.search(r"[!@#$%^&*()_+\-=\[\]{};':\"\\|,.<>/?`~]", password)),
    }
    checks["all_pass"] = all(checks.values())
    return checks


# -----------------------------------------------------------------------------
# Audit Trail Logging (Role Changes, Account Actions â€” Passwords Never Logged)
# -----------------------------------------------------------------------------
def log_audit_event(
    actor_username: str,
    action_type: str,
    target_username: Optional[str] = None,
    details: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> None:
    """
    Appends an entry to the audit_trail table.
    Passwords and sensitive credential fields are NEVER passed to this function.
    action_type examples: 'ROLE_ELEVATION', 'ACCOUNT_DELETION', 'BOOTSTRAP_CREATED', 'REGISTRATION'
    """
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, ?, ?, ?)
                """,
                (actor_username, action_type, target_username, details),
            )
    finally:
        conn.close()


def get_audit_trail(
    limit: int = 200, db_path: Optional[Path | str] = None
) -> List[Dict[str, Any]]:
    """Returns recent audit trail entries, newest first."""
    conn = get_db_connection(db_path=db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, actor_username, action_type, target_username, details, timestamp
            FROM audit_trail
            ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# Manager Invitation Management & Protected Manager Sign-Up
# Invitation codes are SHA-256 hashed before storage and NEVER logged.
# -----------------------------------------------------------------------------
def _hash_invite_code(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def create_manager_invite(
    acting_manager_username: str,
    label: str = "",
    expires_hours: int = 72,
    db_path: Optional[Path | str] = None,
) -> str:
    """
    Generates a single-use Manager invitation code.
    - Verifies acting user is an existing Fleet Manager in SQLite.
    - Stores only SHA-256 hash of the code.
    - Logs creation to audit_trail without exposing the code.
    Returns the plaintext code once for display to the Fleet Manager.
    """
    if expires_hours < 1 or expires_hours > 720:
        raise ValueError("Invitation expiration must be between 1 and 720 hours.")

    norm_acting = acting_manager_username.lower().strip()
    raw_code = f"MGR-{secrets.token_urlsafe(9).upper()}"
    code_hash = _hash_invite_code(raw_code)
    clean_label = label.strip()[:80]

    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError(
                    "Only an existing Fleet Manager can generate Manager invitation codes."
                )

            cursor.execute(
                """
                INSERT INTO manager_invites (code_hash, label, created_by, expires_at)
                VALUES (?, ?, ?, datetime('now', ?))
                """,
                (code_hash, clean_label, norm_acting, f"+{int(expires_hours)} hours"),
            )
            invite_id = cursor.lastrowid
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'MANAGER_INVITE_CREATED', NULL, ?)
                """,
                (
                    norm_acting,
                    f"Generated manager invite #{invite_id}"
                    + (f" ({clean_label})" if clean_label else ""),
                ),
            )
        return raw_code
    finally:
        conn.close()


def list_manager_invites(
    db_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Returns Manager invitations without exposing code hashes."""
    conn = get_db_connection(db_path=db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, label, created_by, created_at, expires_at, used_by, used_at, is_revoked
            FROM manager_invites
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def revoke_manager_invite(
    invite_id: int,
    acting_manager_username: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """Revokes an unused Manager invitation code atomically with audit logging."""
    norm_acting = acting_manager_username.lower().strip()
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError(
                    "Only an existing Fleet Manager can revoke invitation codes."
                )

            cursor.execute(
                "SELECT id, used_by, is_revoked FROM manager_invites WHERE id = ?",
                (invite_id,),
            )
            inv = cursor.fetchone()
            if not inv:
                raise ValueError(f"Invitation #{invite_id} not found.")
            if inv["used_by"] is not None:
                raise ValueError("Cannot revoke an invitation that has already been used.")
            if inv["is_revoked"]:
                raise ValueError("Invitation is already revoked.")

            cursor.execute(
                "UPDATE manager_invites SET is_revoked = 1 WHERE id = ?",
                (invite_id,),
            )
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'MANAGER_INVITE_REVOKED', NULL, ?)
                """,
                (norm_acting, f"Revoked manager invite #{invite_id}"),
            )
        return True
    finally:
        conn.close()


def register_manager_with_invite(
    username: str,
    password: str,
    full_name: str,
    invite_code: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """
    Registers a Fleet Manager account ONLY with a valid, unused, unrevoked,
    unexpired invitation code. Atomically marks the invite used and logs to audit_trail.
    """
    norm_username = username.lower().strip()
    clean_name = full_name.strip()
    clean_code = invite_code.strip()

    if not clean_name:
        raise ValueError("Full name is required.")
    if not USERNAME_PATTERN.match(norm_username):
        raise ValueError("Invalid username format (must be 3-50 alphanumeric, _, ., -)")
    if not clean_code:
        raise PermissionError("A valid Manager invitation code is required.")

    pw_checks = validate_password_strength(password)
    if not pw_checks["all_pass"]:
        raise ValueError(
            "Password does not meet strength requirements (min 12 chars, upper, lower, digit, special)."
        )

    code_hash = _hash_invite_code(clean_code)
    pw_hash, salt_hex = hash_password(password)

    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, created_by, used_by, is_revoked,
                       (expires_at <= CURRENT_TIMESTAMP) AS is_expired
                FROM manager_invites
                WHERE code_hash = ?
                """,
                (code_hash,),
            )
            inv = cursor.fetchone()
            if not inv or inv["is_revoked"] or inv["used_by"] is not None or inv["is_expired"]:
                raise PermissionError(
                    "Invalid, expired, revoked, or already-used Manager invitation code."
                )

            cursor.execute(
                """
                INSERT INTO users (username, password_hash, salt_hex, full_name, role)
                VALUES (?, ?, ?, ?, 'Fleet Manager')
                """,
                (norm_username, pw_hash, salt_hex, clean_name),
            )
            cursor.execute(
                """
                UPDATE manager_invites
                SET used_by = ?, used_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (norm_username, inv["id"]),
            )
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'MANAGER_REGISTERED_WITH_INVITE', ?, ?)
                """,
                (
                    inv["created_by"],
                    norm_username,
                    f"Registered Fleet Manager '{norm_username}' using invite #{inv['id']}",
                ),
            )
        return True
    finally:
        conn.close()


def create_technician_by_admin(
    username: str,
    password: str,
    full_name: str,
    acting_manager_username: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """Allows an authenticated Fleet Manager to create a Field Technician account with audit logging."""
    norm_username = username.lower().strip()
    norm_acting = acting_manager_username.lower().strip()
    clean_name = full_name.strip()

    if not clean_name:
        raise ValueError("Full name is required.")
    if not USERNAME_PATTERN.match(norm_username):
        raise ValueError("Invalid username format (must be 3-50 alphanumeric, _, ., -)")

    pw_checks = validate_password_strength(password)
    if not pw_checks["all_pass"]:
        raise ValueError(
            "Password does not meet strength requirements (min 12 chars, upper, lower, digit, special)."
        )

    pw_hash, salt_hex = hash_password(password)
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError(
                    "Only an existing Fleet Manager can create accounts from User Management."
                )

            cursor.execute(
                """
                INSERT INTO users (username, password_hash, salt_hex, full_name, role)
                VALUES (?, ?, ?, ?, 'Field Technician')
                """,
                (norm_username, pw_hash, salt_hex, clean_name),
            )
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'TECHNICIAN_CREATED', ?, ?)
                """,
                (norm_acting, norm_username, f"Created Field Technician account '{norm_username}'"),
            )
        return True
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# Manager Alert Center & Technician Notifications (Persistent SQLite)
# -----------------------------------------------------------------------------
ALERT_PRIORITIES = ("High", "Medium", "General")


def create_alert(
    title: str,
    message: str,
    priority: str,
    acting_manager_username: str,
    db_path: Optional[Path | str] = None,
) -> int:
    """Creates a persistent Manager alert broadcast to all Field Technicians."""
    clean_title = title.strip()
    clean_msg = message.strip()
    if len(clean_title) < 3 or len(clean_title) > 120:
        raise ValueError("Alert title must be between 3 and 120 characters.")
    if len(clean_msg) < 5 or len(clean_msg) > 1000:
        raise ValueError("Alert message must be between 5 and 1,000 characters.")
    if priority not in ALERT_PRIORITIES:
        raise ValueError(f"Priority must be one of {ALERT_PRIORITIES}.")

    norm_acting = acting_manager_username.lower().strip()
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("SELECT role FROM users WHERE username = ?", (norm_acting,))
            acting_row = cursor.fetchone()
            if not acting_row or acting_row["role"] != "Fleet Manager":
                raise PermissionError("Only an existing Fleet Manager can broadcast alerts.")

            cursor.execute(
                """
                INSERT INTO alerts (title, message, priority, created_by)
                VALUES (?, ?, ?, ?)
                """,
                (clean_title, clean_msg, priority, norm_acting),
            )
            alert_id = cursor.lastrowid
            cursor.execute(
                """
                INSERT INTO audit_trail (actor_username, action_type, target_username, details)
                VALUES (?, 'ALERT_CREATED', NULL, ?)
                """,
                (norm_acting, f"Broadcast {priority} alert #{alert_id}: {clean_title}"),
            )
            return alert_id
    finally:
        conn.close()


def get_alerts_with_ack_summary(
    limit: int = 100, db_path: Optional[Path | str] = None
) -> List[Dict[str, Any]]:
    """
    Returns all alerts along with delivered technician roster,
    acknowledged technicians, and pending technicians.
    """
    conn = get_db_connection(db_path=db_path)
    try:
        tech_rows = conn.execute(
            "SELECT username, full_name FROM users WHERE role = 'Field Technician' ORDER BY username ASC"
        ).fetchall()
        tech_usernames = [r["username"] for r in tech_rows]

        alert_rows = conn.execute(
            """
            SELECT id, title, message, priority, created_by, created_at
            FROM alerts
            ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()

        ack_rows = conn.execute(
            "SELECT alert_id, technician_username, acknowledged_at FROM alert_acknowledgements"
        ).fetchall()
        ack_map: Dict[int, Dict[str, str]] = {}
        for a in ack_rows:
            ack_map.setdefault(a["alert_id"], {})[a["technician_username"]] = a["acknowledged_at"]

        results = []
        for al in alert_rows:
            acks = ack_map.get(al["id"], {})
            acked_users = [u for u in tech_usernames if u in acks]
            pending_users = [u for u in tech_usernames if u not in acks]
            results.append(
                {
                    "id": al["id"],
                    "title": al["title"],
                    "message": al["message"],
                    "priority": al["priority"],
                    "created_by": al["created_by"],
                    "created_at": al["created_at"],
                    "total_technicians": len(tech_usernames),
                    "acknowledged_by": acked_users,
                    "pending_by": pending_users,
                    "acknowledged_count": len(acked_users),
                    "pending_count": len(pending_users),
                }
            )
        return results
    finally:
        conn.close()


def get_technician_alerts(
    technician_username: str, db_path: Optional[Path | str] = None
) -> List[Dict[str, Any]]:
    """Returns all alerts with acknowledgement status for a specific technician."""
    norm_tech = technician_username.lower().strip()
    conn = get_db_connection(db_path=db_path)
    try:
        rows = conn.execute(
            """
            SELECT a.id, a.title, a.message, a.priority, a.created_by, a.created_at,
                   aa.acknowledged_at
            FROM alerts a
            LEFT JOIN alert_acknowledgements aa
              ON aa.alert_id = a.id AND aa.technician_username = ?
            ORDER BY
                CASE WHEN aa.acknowledged_at IS NULL THEN 0 ELSE 1 END,
                CASE a.priority WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END,
                a.id DESC
            """,
            (norm_tech,),
        ).fetchall()
        return [
            {
                **dict(r),
                "is_acknowledged": r["acknowledged_at"] is not None,
            }
            for r in rows
        ]
    finally:
        conn.close()


def acknowledge_alert(
    alert_id: int,
    technician_username: str,
    db_path: Optional[Path | str] = None,
) -> bool:
    """Marks an alert as acknowledged by the given Field Technician."""
    norm_tech = technician_username.lower().strip()
    conn = get_db_connection(db_path=db_path)
    try:
        with conn:
            user_row = conn.execute(
                "SELECT role FROM users WHERE username = ?", (norm_tech,)
            ).fetchone()
            if not user_row:
                raise ValueError("Technician account not found.")
            alert_row = conn.execute(
                "SELECT id FROM alerts WHERE id = ?", (alert_id,)
            ).fetchone()
            if not alert_row:
                raise ValueError(f"Alert #{alert_id} not found.")

            conn.execute(
                """
                INSERT OR IGNORE INTO alert_acknowledgements (alert_id, technician_username)
                VALUES (?, ?)
                """,
                (alert_id, norm_tech),
            )
        return True
    finally:
        conn.close()
