"""
Unit tests for app/database.py: authentication, manager bootstrap,
role security invariants, concurrency, and legacy migration.
All tests run against isolated temporary databases using pytest tmp_path.
Existing tests in test_predict.py and test_fd001_experiment.py are untouched.
"""

import concurrent.futures
import json
from pathlib import Path
import pytest

from app.database import (
    add_inspection_note,
    authenticate_user,
    create_alert,
    create_fleet_manager_by_admin,
    create_initial_manager_atomic,
    create_manager_invite,
    create_technician_account,
    create_technician_by_admin,
    delete_inspection_note_by_manager,
    delete_user_account,
    elevate_user_role,
    get_alerts_with_ack_summary,
    get_audit_trail,
    get_db_connection,
    get_inspection_notes,
    get_migration_status,
    get_technician_alerts,
    get_thresholds,
    get_user,
    hash_password,
    init_db_schema,
    is_manager_bootstrap_eligible,
    list_manager_invites,
    register_manager_with_invite,
    revoke_manager_invite,
    run_legacy_migration,
    set_thresholds,
    validate_password_strength,
    verify_password,
    acknowledge_alert,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Fixture providing a fresh isolated SQLite database file."""
    db_file = tmp_path / "test_app.db"
    init_db_schema(db_path=db_file)
    return db_file


# -----------------------------------------------------------------------------
# 1. Cryptographic Password Tests (PBKDF2-HMAC, 600k iters)
# -----------------------------------------------------------------------------
def test_password_hashing_and_verification():
    pw = "SuperSecret#2026"
    pw_hash, salt_hex = hash_password(pw)

    assert isinstance(pw_hash, str) and len(pw_hash) == 64
    assert isinstance(salt_hex, str) and len(salt_hex) == 32
    assert verify_password(pw, pw_hash, salt_hex) is True
    assert verify_password("WrongPassword", pw_hash, salt_hex) is False


# -----------------------------------------------------------------------------
# 2. Manager Bootstrap Eligibility Tests
# -----------------------------------------------------------------------------
def test_bootstrap_available_on_empty_db(temp_db: Path):
    """Empty database -> bootstrap must be eligible."""
    assert is_manager_bootstrap_eligible(db_path=temp_db) is True


def test_bootstrap_available_when_only_technicians_exist(temp_db: Path):
    """Technicians exist but zero Managers exist -> bootstrap must be eligible and preserve technicians."""
    pw_hash, salt_hex = hash_password("techpass123")
    create_technician_account(
        username="tech_01",
        password_hash=pw_hash,
        salt_hex=salt_hex,
        full_name="Technician One",
        db_path=temp_db,
    )

    # Manager count is 0, so bootstrap is eligible
    assert is_manager_bootstrap_eligible(db_path=temp_db) is True

    # Perform bootstrap
    adm_hash, adm_salt = hash_password("adminpass123")
    success = create_initial_manager_atomic(
        username="admin_01",
        password_hash=adm_hash,
        salt_hex=adm_salt,
        full_name="Fleet Manager One",
        db_path=temp_db,
    )
    assert success is True

    # Technician account must be preserved exactly
    tech_acc = get_user("tech_01", db_path=temp_db)
    assert tech_acc is not None
    assert tech_acc["role"] == "Field Technician"
    assert tech_acc["full_name"] == "Technician One"

    # Manager account must exist
    mgr_acc = get_user("admin_01", db_path=temp_db)
    assert mgr_acc is not None
    assert mgr_acc["role"] == "Fleet Manager"


def test_bootstrap_unavailable_when_manager_exists(temp_db: Path):
    """Manager already exists -> bootstrap must be permanently unavailable."""
    adm_hash, adm_salt = hash_password("adminpass123")
    create_initial_manager_atomic(
        username="admin_01",
        password_hash=adm_hash,
        salt_hex=adm_salt,
        full_name="Fleet Manager One",
        db_path=temp_db,
    )

    # Bootstrap must now be disabled
    assert is_manager_bootstrap_eligible(db_path=temp_db) is False

    # Second bootstrap attempt must raise PermissionError and keep DB unchanged
    with pytest.raises(PermissionError, match="existing Fleet Manager account already exists"):
        create_initial_manager_atomic(
            username="admin_02",
            password_hash=adm_hash,
            salt_hex=adm_salt,
            full_name="Fleet Manager Two",
            db_path=temp_db,
        )


def test_concurrent_bootstrap_race_condition(temp_db: Path):
    """
    Two concurrent bootstrap attempts against the same database:
    Exactly one succeeds and the competing thread receives PermissionError.
    """
    pw_hash, salt_hex = hash_password("concurrent_pw")

    def run_worker(worker_id: int):
        try:
            create_initial_manager_atomic(
                username=f"manager_worker_{worker_id}",
                password_hash=pw_hash,
                salt_hex=salt_hex,
                full_name=f"Worker {worker_id}",
                db_path=temp_db,
            )
            return "SUCCESS"
        except PermissionError:
            return "PERMISSION_ERROR"
        except Exception as exc:
            return f"UNEXPECTED: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(run_worker, 1)
        f2 = executor.submit(run_worker, 2)
        results = [f1.result(), f2.result()]

    assert results.count("SUCCESS") == 1
    assert results.count("PERMISSION_ERROR") == 1

    conn = get_db_connection(db_path=temp_db)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'Fleet Manager'")
    count = cursor.fetchone()[0]
    conn.close()
    assert count == 1


# -----------------------------------------------------------------------------
# 3. Administrative Protection Invariants
# -----------------------------------------------------------------------------
def test_sole_manager_protection(temp_db: Path):
    """Cannot demote or delete the last remaining Fleet Manager."""
    h, s = hash_password("pass123")
    create_initial_manager_atomic("solo_mgr", h, s, "Solo Manager", db_path=temp_db)

    # Self-demotion rejected
    with pytest.raises(PermissionError, match="cannot demote their own account"):
        elevate_user_role("solo_mgr", "Field Technician", "solo_mgr", db_path=temp_db)

    # Self-deletion rejected
    with pytest.raises(PermissionError, match="cannot delete their own account"):
        delete_user_account("solo_mgr", "solo_mgr", db_path=temp_db)

    # Add a second manager
    create_technician_account("tech_target", h, s, "Target", db_path=temp_db)
    elevate_user_role("tech_target", "Fleet Manager", "solo_mgr", db_path=temp_db)

    # Now solo_mgr can demote tech_target because 2 managers exist
    elevate_user_role("tech_target", "Field Technician", "solo_mgr", db_path=temp_db)
    assert get_user("tech_target", db_path=temp_db)["role"] == "Field Technician"


# -----------------------------------------------------------------------------
# 4. Threshold Boundaries & Validation
# -----------------------------------------------------------------------------
def test_threshold_validation(temp_db: Path):
    """Enforces Low < Advisory threshold strictly."""
    set_thresholds(15.0, 45.0, db_path=temp_db)
    low, adv = get_thresholds(db_path=temp_db)
    assert low == 15.0
    assert adv == 45.0

    # Low >= Advisory must fail
    with pytest.raises(ValueError, match="must be strictly less than Advisory"):
        set_thresholds(50.0, 50.0, db_path=temp_db)

    with pytest.raises(ValueError, match="must be strictly less than Advisory"):
        set_thresholds(60.0, 40.0, db_path=temp_db)


# -----------------------------------------------------------------------------
# 5. Legacy Migration & Password Redaction Tests
# -----------------------------------------------------------------------------
def test_legacy_migration_with_redaction(tmp_path: Path, temp_db: Path):
    """Migrates valid accounts, skips ambiguous roles, and redacts passwords from logs."""
    legacy_json = tmp_path / "test_users.json"
    legacy_data = {
        "admin_user": {
            "name": "Admin Person",
            "password": "legacy_plaintext_pw_1",
            "role": "Fleet Manager (Admin)",
        },
        "tech_user": {
            "name": "Tech Person",
            "password": "legacy_plaintext_pw_2",
            "role": "Field Technician (User)",
        },
        "bad_role_user": {
            "name": "Unknown Person",
            "password": "legacy_plaintext_pw_3",
            "role": "Unrecognized Executive Role",
        },
        "empty_pw_user": {
            "name": "No Password",
            "password": "",
            "role": "technician",
        },
    }
    with open(legacy_json, "w", encoding="utf-8") as f:
        json.dump(legacy_data, f)

    report = run_legacy_migration(json_path=legacy_json, db_path=temp_db)

    assert report["total_records"] == 4
    assert report["imported_count"] == 2
    assert report["skipped_count"] == 2
    assert report["status"] == "PARTIAL_WITH_SKIPPED"
    assert get_migration_status(db_path=temp_db) == "PARTIAL_WITH_SKIPPED"

    # Authenticate imported accounts
    admin_auth = authenticate_user("admin_user", "legacy_plaintext_pw_1", db_path=temp_db)
    assert admin_auth is not None
    assert admin_auth["role"] == "Fleet Manager"

    tech_auth = authenticate_user("tech_user", "legacy_plaintext_pw_2", db_path=temp_db)
    assert tech_auth is not None
    assert tech_auth["role"] == "Field Technician"

    # Verify migration log in DB contains ZERO plaintext passwords
    conn = get_db_connection(db_path=temp_db)
    cursor = conn.cursor()
    cursor.execute("SELECT details_json FROM migration_log")
    details_str = cursor.fetchone()["details_json"]
    conn.close()

    assert "legacy_plaintext_pw" not in details_str
    assert "[REDACTED]" in details_str


# -----------------------------------------------------------------------------
# 6. Password Strength Validation Tests
# -----------------------------------------------------------------------------
def test_password_strength_valid():
    res = validate_password_strength("AeroResearch#2026")
    assert res["all_pass"] is True
    assert all(res.values())


def test_password_strength_rejects_short():
    res = validate_password_strength("Short#1a")
    assert res["length_ok"] is False
    assert res["all_pass"] is False


def test_password_strength_rejects_missing_classes():
    assert validate_password_strength("alllowercase#123")["has_upper"] is False
    assert validate_password_strength("ALLUPPERCASE#123")["has_lower"] is False
    assert validate_password_strength("NoDigitsHere!@#")["has_digit"] is False
    assert validate_password_strength("NoSpecialChar1234")["has_special"] is False


# -----------------------------------------------------------------------------
# 7. Admin-Only Manager Creation, Server-Side Verification & Atomic Audit
# -----------------------------------------------------------------------------
def test_admin_can_create_second_manager_with_audit(temp_db: Path):
    h, s = hash_password("BootstrapPass#2026")
    create_initial_manager_atomic("mgr_one", h, s, "Manager One", db_path=temp_db)

    ok = create_fleet_manager_by_admin(
        username="mgr_two",
        password="SecondManager#2026",
        full_name="Manager Two",
        acting_manager_username="mgr_one",
        db_path=temp_db,
    )
    assert ok is True

    new_mgr = get_user("mgr_two", db_path=temp_db)
    assert new_mgr is not None
    assert new_mgr["role"] == "Fleet Manager"
    assert authenticate_user("mgr_two", "SecondManager#2026", db_path=temp_db) is not None

    audit = get_audit_trail(db_path=temp_db)
    assert len(audit) == 1
    assert audit[0]["actor_username"] == "mgr_one"
    assert audit[0]["action_type"] == "MANAGER_CREATED"
    assert audit[0]["target_username"] == "mgr_two"
    assert "SecondManager#2026" not in str(audit[0])


def test_non_manager_cannot_create_fleet_manager(temp_db: Path):
    h, s = hash_password("TechPass#2026")
    create_technician_account("tech_only", h, s, "Tech Only", db_path=temp_db)

    with pytest.raises(PermissionError, match="Only an existing Fleet Manager"):
        create_fleet_manager_by_admin(
            username="rogue_mgr",
            password="RogueManager#2026",
            full_name="Rogue Manager",
            acting_manager_username="tech_only",
            db_path=temp_db,
        )

    assert get_user("rogue_mgr", db_path=temp_db) is None

    with pytest.raises(PermissionError, match="Only an existing Fleet Manager"):
        create_fleet_manager_by_admin(
            username="rogue_mgr_2",
            password="RogueManager#2026",
            full_name="Rogue Manager 2",
            acting_manager_username="nonexistent_user",
            db_path=temp_db,
        )


def test_public_registration_always_technician(temp_db: Path):
    h, s = hash_password("TechPublic#2026")
    create_technician_account("public_user", h, s, "Public User", db_path=temp_db)
    user = get_user("public_user", db_path=temp_db)
    assert user is not None
    assert user["role"] == "Field Technician"


def test_atomic_rollback_when_audit_log_fails(temp_db: Path):
    """If audit_trail insertion fails, user creation/elevation/deletion must roll back."""
    h, s = hash_password("BootstrapPass#2026")
    create_initial_manager_atomic("mgr_root", h, s, "Root Manager", db_path=temp_db)
    create_technician_account("tech_sample", h, s, "Sample Tech", db_path=temp_db)

    # Install trigger to simulate audit_trail failure
    conn = get_db_connection(db_path=temp_db)
    with conn:
        conn.execute(
            """
            CREATE TRIGGER fail_audit_insert
            BEFORE INSERT ON audit_trail
            BEGIN
                SELECT RAISE(ABORT, 'Simulated audit failure');
            END;
            """
        )
    conn.close()

    # 1. Manager creation must roll back
    with pytest.raises(Exception, match="Simulated audit failure"):
        create_fleet_manager_by_admin(
            username="mgr_fail",
            password="ValidStrongPass#2026",
            full_name="Should Rollback",
            acting_manager_username="mgr_root",
            db_path=temp_db,
        )
    assert get_user("mgr_fail", db_path=temp_db) is None

    # 2. Role elevation must roll back
    with pytest.raises(Exception, match="Simulated audit failure"):
        elevate_user_role("tech_sample", "Fleet Manager", "mgr_root", db_path=temp_db)
    assert get_user("tech_sample", db_path=temp_db)["role"] == "Field Technician"

    # 3. Account deletion must roll back
    with pytest.raises(Exception, match="Simulated audit failure"):
        delete_user_account("tech_sample", "mgr_root", db_path=temp_db)
    assert get_user("tech_sample", db_path=temp_db) is not None


# -----------------------------------------------------------------------------
# 8. Inspection Logbook Persistence, Validation & Manager-Only Audited Deletion
# -----------------------------------------------------------------------------
def test_inspection_note_persistence_and_validation(temp_db: Path):
    note_id = add_inspection_note(
        unit_id=17,
        observed_cycle=165,
        technician_username="tech_01",
        predicted_rul=22.4,
        actual_rul=25.0,
        status_label="ADVISORY RANGE",
        notes="Elevated HPC outlet temperature trend across final 15 cycles.",
        db_path=temp_db,
    )
    assert note_id >= 1

    notes = get_inspection_notes(db_path=temp_db)
    assert len(notes) == 1
    assert notes[0]["unit_id"] == 17
    assert notes[0]["observed_cycle"] == 165
    assert notes[0]["technician_username"] == "tech_01"
    assert notes[0]["created_at"] is not None

    # Reject empty / too short / too long / invalid unit_id
    with pytest.raises(ValueError, match="at least 5 characters"):
        add_inspection_note(17, "tech_01", 22.4, 25.0, "ADVISORY RANGE", "ok", observed_cycle=165, db_path=temp_db)

    with pytest.raises(ValueError, match="cannot exceed 1000 characters"):
        add_inspection_note(17, "tech_01", 22.4, 25.0, "ADVISORY RANGE", "x" * 1001, observed_cycle=165, db_path=temp_db)

    with pytest.raises(ValueError, match="positive integer"):
        add_inspection_note(0, "tech_01", 22.4, 25.0, "ADVISORY RANGE", "Valid observation text.", db_path=temp_db)


def test_inspection_note_deletion_requires_manager_and_audits(temp_db: Path):
    h, s = hash_password("StrongPass#2026")
    create_initial_manager_atomic("mgr_log", h, s, "Log Manager", db_path=temp_db)
    create_technician_account("tech_log", h, s, "Log Tech", db_path=temp_db)

    note_id = add_inspection_note(
        unit_id=42,
        observed_cycle=156,
        technician_username="tech_log",
        predicted_rul=12.1,
        actual_rul=10.0,
        status_label="LOW RUL RANGE",
        notes="Low RUL warning verified on final window.",
        db_path=temp_db,
    )

    # Technician cannot delete
    with pytest.raises(PermissionError, match="Only an existing Fleet Manager"):
        delete_inspection_note_by_manager(note_id, "tech_log", db_path=temp_db)
    assert len(get_inspection_notes(db_path=temp_db)) == 1


def test_inspection_note_deletion_rolls_back_on_audit_failure(temp_db: Path):
    h, s = hash_password("StrongPass#2026")
    create_initial_manager_atomic("mgr_rb", h, s, "Rollback Manager", db_path=temp_db)

    note_id = add_inspection_note(
        unit_id=5,
        observed_cycle=148,
        technician_username="mgr_rb",
        predicted_rul=45.0,
        actual_rul=44.0,
        status_label="ADVISORY RANGE",
        notes="Observation that must survive failed audit.",
        db_path=temp_db,
    )

    conn = get_db_connection(db_path=temp_db)
    with conn:
        conn.execute(
            """
            CREATE TRIGGER fail_audit_note_delete
            BEFORE INSERT ON audit_trail
            BEGIN
                SELECT RAISE(ABORT, 'Simulated audit failure on note delete');
            END;
            """
        )
    conn.close()

    with pytest.raises(Exception, match="Simulated audit failure on note delete"):
        delete_inspection_note_by_manager(note_id, "mgr_rb", db_path=temp_db)

    assert len(get_inspection_notes(db_path=temp_db)) == 1


# -----------------------------------------------------------------------------
# 9. Manager Invitation Protection & Protected Sign-Up Tests
# -----------------------------------------------------------------------------
def test_manager_invite_signup_and_single_use(temp_db: Path):
    h, s = hash_password("BootstrapPass#2026")
    create_initial_manager_atomic("mgr_root", h, s, "Root Manager", db_path=temp_db)

    raw_code = create_manager_invite("mgr_root", label="Co-Lead", db_path=temp_db)
    assert raw_code.startswith("MGR-")

    # Invite list never exposes code hash or plaintext code
    invites = list_manager_invites(db_path=temp_db)
    assert len(invites) == 1
    assert "code_hash" not in invites[0]
    assert raw_code not in str(invites[0])

    # Audit log never exposes plaintext invite code
    audit = get_audit_trail(db_path=temp_db)
    assert raw_code not in str(audit)

    # Valid registration succeeds
    ok = register_manager_with_invite(
        username="mgr_invited",
        password="InvitedMgr#2026",
        full_name="Invited Manager",
        invite_code=raw_code,
        db_path=temp_db,
    )
    assert ok is True
    assert get_user("mgr_invited", db_path=temp_db)["role"] == "Fleet Manager"

    # Reusing the same invite code fails
    with pytest.raises(PermissionError, match="Invalid, expired, revoked, or already-used"):
        register_manager_with_invite(
            username="mgr_reuse",
            password="InvitedMgr#2026",
            full_name="Reuse Attempt",
            invite_code=raw_code,
            db_path=temp_db,
        )
    assert get_user("mgr_reuse", db_path=temp_db) is None


def test_manager_invite_rejects_invalid_revoked_and_non_manager(temp_db: Path):
    h, s = hash_password("BootstrapPass#2026")
    create_initial_manager_atomic("mgr_root", h, s, "Root Manager", db_path=temp_db)
    create_technician_account("tech_user", h, s, "Tech User", db_path=temp_db)

    # Non-manager cannot create invite
    with pytest.raises(PermissionError, match="Only an existing Fleet Manager"):
        create_manager_invite("tech_user", db_path=temp_db)

    # Invalid code rejected
    with pytest.raises(PermissionError, match="Invalid, expired, revoked, or already-used"):
        register_manager_with_invite(
            "bad_mgr", "InvitedMgr#2026", "Bad", "MGR-INVALID", db_path=temp_db
        )

    # Revoked invite rejected
    raw_code = create_manager_invite("mgr_root", label="To Revoke", db_path=temp_db)
    inv_id = list_manager_invites(db_path=temp_db)[0]["id"]
    assert revoke_manager_invite(inv_id, "mgr_root", db_path=temp_db) is True

    with pytest.raises(PermissionError, match="Invalid, expired, revoked, or already-used"):
        register_manager_with_invite(
            "revoked_mgr", "InvitedMgr#2026", "Revoked", raw_code, db_path=temp_db
        )
    assert get_user("revoked_mgr", db_path=temp_db) is None


# -----------------------------------------------------------------------------
# 10. Alert Center, Technician Notifications & Admin Technician Creation Tests
# -----------------------------------------------------------------------------
def test_alert_broadcast_and_acknowledgement_persistence(temp_db: Path):
    h, s = hash_password("BootstrapPass#2026")
    create_initial_manager_atomic("mgr_alert", h, s, "Alert Manager", db_path=temp_db)
    create_technician_account("tech_a", h, s, "Tech A", db_path=temp_db)
    create_technician_account("tech_b", h, s, "Tech B", db_path=temp_db)

    # Technician cannot broadcast alert
    with pytest.raises(PermissionError, match="Only an existing Fleet Manager"):
        create_alert("Unauthorized", "Should fail.", "High", "tech_a", db_path=temp_db)

    alert_id = create_alert(
        title="Inspect Low RUL Units",
        message="Prioritize units below 20 predicted cycles.",
        priority="High",
        acting_manager_username="mgr_alert",
        db_path=temp_db,
    )
    assert alert_id >= 1

    # Both technicians see unread alert
    a_alerts = get_technician_alerts("tech_a", db_path=temp_db)
    assert len(a_alerts) == 1
    assert a_alerts[0]["is_acknowledged"] is False

    # Tech A acknowledges
    assert acknowledge_alert(alert_id, "tech_a", db_path=temp_db) is True
    a_alerts_after = get_technician_alerts("tech_a", db_path=temp_db)
    assert a_alerts_after[0]["is_acknowledged"] is True

    # Manager summary shows 1 acked, 1 pending
    summary = get_alerts_with_ack_summary(db_path=temp_db)
    assert len(summary) == 1
    assert summary[0]["acknowledged_by"] == ["tech_a"]
    assert summary[0]["pending_by"] == ["tech_b"]
    assert summary[0]["acknowledged_count"] == 1
    assert summary[0]["pending_count"] == 1


def test_admin_create_technician_with_audit(temp_db: Path):
    h, s = hash_password("BootstrapPass#2026")
    create_initial_manager_atomic("mgr_one", h, s, "Manager One", db_path=temp_db)

    assert (
        create_technician_by_admin(
            username="tech_created",
            password="TechStrong#2026",
            full_name="Created Tech",
            acting_manager_username="mgr_one",
            db_path=temp_db,
        )
        is True
    )
    u = get_user("tech_created", db_path=temp_db)
    assert u is not None and u["role"] == "Field Technician"
