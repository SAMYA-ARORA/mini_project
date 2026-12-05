import base64
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from app.database import (
    acknowledge_alert,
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
    hash_password,
    init_db_schema,
    is_manager_bootstrap_eligible,
    list_all_users,
    list_manager_invites,
    preserve_legacy_files,
    register_manager_with_invite,
    revoke_manager_invite,
    run_legacy_migration,
    set_thresholds,
    validate_password_strength,
)

# -----------------------------------------------------------------------------
# Configuration & Strict Paths
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
ASSETS_DIR = APP_DIR / "assets"

# Strictly Pinned Model Checkpoint & Scaler (No Silent Fallback Permitted)
MODEL_CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "lstm_14sensor_fair_fd001_seed42.keras"
)
SCALER_ARTIFACT_PATH = (
    PROJECT_ROOT / "models" / "scaler_14sensor_fair_fd001.pkl"
)

TEST_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "test_FD001.txt"
RUL_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "RUL_FD001.txt"

WINDOW_SIZE = 30
EXPECTED_INPUT_SHAPE = (None, 30, 14)
EXPECTED_SENSOR_COUNT = 14

VERIFIED_SENSOR_NAMES = (
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
)

SENSOR_METADATA = {
    "sensor_2": {"name": "LPC Outlet Temperature (T24)", "unit": "°R"},
    "sensor_3": {"name": "HPC Outlet Temperature (T30)", "unit": "°R"},
    "sensor_4": {"name": "LPT Outlet Temperature (T50)", "unit": "°R"},
    "sensor_7": {"name": "HPC Outlet Static Pressure (P30)", "unit": "psia"},
    "sensor_8": {"name": "Physical Fan Speed (Nf)", "unit": "rpm"},
    "sensor_9": {"name": "Physical Core Speed (Nc)", "unit": "rpm"},
    "sensor_11": {"name": "Static Pressure (Ps30)", "unit": "psia"},
    "sensor_12": {"name": "Ratio of Fuel Flow to Ps30 (phi)", "unit": "pps/psia"},
    "sensor_13": {"name": "Corrected Fan Speed (NRf)", "unit": "rpm"},
    "sensor_14": {"name": "Corrected Core Speed (NRc)", "unit": "rpm"},
    "sensor_15": {"name": "Bypass Ratio (BPR)", "unit": "-"},
    "sensor_17": {"name": "Bleed Enthalpy (ht)", "unit": "-"},
    "sensor_20": {"name": "HPT Coolant Bleed (W31)", "unit": "lbm/s"},
    "sensor_21": {"name": "LPT Coolant Bleed (W32)", "unit": "lbm/s"},
}

RAW_COLUMNS = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]

# -----------------------------------------------------------------------------
# Streamlit App Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Turbofan RUL Decision-Support Platform | C-MAPSS FD001",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="auto",
)

if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "dark"
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "tech_nav" not in st.session_state:
    st.session_state.tech_nav = "Engine Diagnostics"
if "mgr_nav" not in st.session_state:
    st.session_state.mgr_nav = "Fleet Overview"
if "selected_engine_id" not in st.session_state:
    st.session_state.selected_engine_id = 1


def load_background_asset() -> Tuple[str, str]:
    """
    Loads local turbofan background asset as (base64_data, mime_type).
    Automatically picks up a real turbofan_bg.jpg/.png if added later,
    falling back to the local vector schematic turbofan_bg.svg.
    """
    candidates = [
        (ASSETS_DIR / "turbofan_bg.jpg", "image/jpeg"),
        (ASSETS_DIR / "turbofan_bg.jpeg", "image/jpeg"),
        (ASSETS_DIR / "turbofan_bg.png", "image/png"),
        (ASSETS_DIR / "turbofan_bg.svg", "image/svg+xml"),
    ]
    for path, mime in candidates:
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return encoded, mime
    return "", ""


THEME_TOKENS = {
    "dark": {
        "bg_app": "#0b1120",
        "bg_sidebar": "#0f172a",
        "bg_card": "#111827",
        "bg_auth_card": "rgba(17, 24, 39, 0.94)",
        "bg_surface": "#1e293b",
        "bg_input": "#0f172a",
        "bg_hover": "#1e293b",
        "text_primary": "#f1f5f9",
        "text_secondary": "#cbd5e1",
        "text_muted": "#94a3b8",
        "accent": "#3b82f6",
        "accent_alt": "#60a5fa",
        "accent_text": "#ffffff",
        "border": "#1e293b",
        "border_input": "#334155",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.35)",
        "low_bg": "rgba(239, 68, 68, 0.14)",
        "low_fg": "#f87171",
        "low_border": "#ef4444",
        "adv_bg": "rgba(245, 158, 11, 0.14)",
        "adv_fg": "#fbbf24",
        "adv_border": "#f59e0b",
        "nom_bg": "rgba(34, 197, 94, 0.14)",
        "nom_fg": "#4ade80",
        "nom_border": "#22c55e",
        "banner_bg": "#111827",
        "login_scrim": "linear-gradient(135deg, rgba(11, 17, 32, 0.78) 0%, rgba(15, 23, 42, 0.72) 100%)",
        "nav_bg": "#111827",
        "nav_active_bg": "rgba(59, 130, 246, 0.16)",
    },
    "light": {
        "bg_app": "#f8fafc",
        "bg_sidebar": "#ffffff",
        "bg_card": "#ffffff",
        "bg_auth_card": "#ffffff",
        "bg_surface": "#f1f5f9",
        "bg_input": "#ffffff",
        "bg_hover": "#e2e8f0",
        "text_primary": "#0f172a",
        "text_secondary": "#334155",
        "text_muted": "#64748b",
        "accent": "#2563eb",
        "accent_alt": "#1d4ed8",
        "accent_text": "#ffffff",
        "border": "#e2e8f0",
        "border_input": "#cbd5e1",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.06)",
        "low_bg": "#fef2f2",
        "low_fg": "#b91c1c",
        "low_border": "#dc2626",
        "adv_bg": "#fffbeb",
        "adv_fg": "#b45309",
        "adv_border": "#d97706",
        "nom_bg": "#f0fdf4",
        "nom_fg": "#15803d",
        "nom_border": "#16a34a",
        "banner_bg": "#eff6ff",
        "login_scrim": "linear-gradient(135deg, rgba(248, 250, 252, 0.90) 0%, rgba(241, 245, 249, 0.88) 100%)",
        "nav_bg": "#ffffff",
        "nav_active_bg": "#eff6ff",
    },
}


def apply_theme_css(is_authenticated: bool) -> Dict[str, str]:
    """Injects theme-calibrated CSS for clean Light and Dark modes."""
    t = THEME_TOKENS[st.session_state.ui_theme]
    bg_b64, bg_mime = load_background_asset()

    # Use subtle turbofan schematic on Dark Login only; keep Light Mode & workspace clean and distraction-free
    if not is_authenticated and bg_b64 and st.session_state.ui_theme == "dark":
        app_bg_css = (
            f"background-image: {t['login_scrim']}, url('data:{bg_mime};base64,{bg_b64}');"
            "background-size: cover; background-position: center center; background-attachment: fixed;"
        )
    else:
        app_bg_css = f"background-color: {t['bg_app']}; background-image: none;"

    st.markdown(
        f"""
        <style>
        /* Global App Surface */
        .stApp {{
            background-color: {t['bg_app']} !important;
            {app_bg_css}
            color: {t['text_primary']} !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .block-container {{
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
        }}

        /* Typography & Markdown */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
        .stApp p, .stApp li, .stApp span, .stMarkdown {{
            color: {t['text_primary']};
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {t['text_muted']} !important;
        }}

        /* Hide Password Reveal/Eye Toggle (Enforce Masked Default) */
        div[data-baseweb="input"]:has(input[type="password"]) button,
        button[aria-label*="Show password" i],
        button[aria-label*="Hide password" i] {{
            display: none !important;
            visibility: hidden !important;
            pointer-events: none !important;
        }}

        /* Form Inputs, Textareas, Selectboxes */
        input[type="text"], input[type="password"], input[type="email"],
        textarea,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input,
        div[data-baseweb="select"] > div {{
            background-color: {t['bg_input']} !important;
            color: {t['text_primary']} !important;
            border: 1px solid {t['border_input']} !important;
            border-radius: 6px !important;
        }}
        input::placeholder, textarea::placeholder {{
            color: {t['text_muted']} !important;
            opacity: 0.85 !important;
        }}
        div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{
            color: {t['text_primary']} !important;
            fill: {t['text_primary']} !important;
        }}
        ul[role="listbox"], ul[role="listbox"] li {{
            background-color: {t['bg_surface']} !important;
            color: {t['text_primary']} !important;
        }}
        ul[role="listbox"] li:hover {{
            background-color: {t['bg_hover']} !important;
        }}

        /* Labels */
        label, .stTextInput label, .stSelectbox label, .stTextArea label, .stSlider label {{
            color: {t['text_secondary']} !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            letter-spacing: 0.4px !important;
        }}

        /* Forms & Cards */
        div[data-testid="stForm"] {{
            background: {t['bg_auth_card']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            padding: 20px 22px !important;
            box-shadow: {t['shadow']} !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }}

        /* Buttons */
        .stButton > button, div[data-testid="stFormSubmitButton"] > button {{
            background-color: {t['bg_surface']} !important;
            color: {t['text_primary']} !important;
            border: 1px solid {t['border_input']} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.15s ease;
        }}
        .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
            border-color: {t['accent']} !important;
            color: {t['accent']} !important;
        }}
        div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
        .stButton > button[kind="primary"] {{
            background-color: {t['accent']} !important;
            color: {t['accent_text']} !important;
            border-color: {t['accent']} !important;
        }}
        div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover,
        .stButton > button[kind="primary"]:hover {{
            background-color: {t['accent_alt']} !important;
            color: {t['accent_text']} !important;
            border-color: {t['accent_alt']} !important;
        }}

        /* Sidebar Navigation Surface */
        section[data-testid="stSidebar"] {{
            background-color: {t['bg_sidebar']} !important;
            border-right: 1px solid {t['border']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 10px 14px !important;
            font-size: 13.5px !important;
            border-radius: 8px !important;
        }}

        /* Tabs (Auth Gateway) */
        div[data-baseweb="tab-list"] {{
            background: {t['nav_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            padding: 4px !important;
            gap: 6px !important;
        }}
        div[data-baseweb="tab"] {{
            color: {t['text_muted']} !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="tab"][aria-selected="true"] {{
            background: {t['nav_active_bg']} !important;
            color: {t['accent']} !important;
        }}

        /* Top Command Navbar */
        .command-navbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            background: {t['nav_bg']};
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 14px 22px;
            margin-bottom: 14px;
            box-shadow: {t['shadow']};
        }}
        .command-title-box h1 {{
            font-size: 20px;
            font-weight: 700;
            color: {t['text_primary']} !important;
            letter-spacing: -0.3px;
            margin: 0;
        }}
        .command-title-box p {{
            font-size: 11px;
            color: {t['accent_alt']} !important;
            letter-spacing: 1.1px;
            text-transform: uppercase;
            margin: 3px 0 0 0;
            font-weight: 600;
        }}

        /* Auth Header Card */
        .auth-hero {{
            background: {t['bg_auth_card']};
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 18px 22px;
            text-align: center;
            margin-bottom: 16px;
            box-shadow: {t['shadow']};
        }}
        .auth-hero h2 {{
            font-size: 22px;
            font-weight: 700;
            color: {t['text_primary']} !important;
            margin: 0;
        }}
        .auth-hero p {{
            font-size: 11px;
            color: {t['accent_alt']} !important;
            letter-spacing: 1.4px;
            text-transform: uppercase;
            margin: 6px 0 0 0;
            font-weight: 600;
        }}

        /* KPI Metric Cards */
        .kpi-card {{
            background: {t['bg_card']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 16px;
            text-align: center;
            box-shadow: {t['shadow']};
        }}
        .kpi-card .kpi-label {{
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            color: {t['text_muted']};
            letter-spacing: 0.9px;
        }}
        .kpi-card .kpi-value {{
            font-size: 30px;
            font-weight: 800;
            color: {t['accent']};
            margin-top: 6px;
            font-family: "JetBrains Mono", "SF Mono", Consolas, monospace;
            font-feature-settings: "tnum" 1;
        }}
        .kpi-card .kpi-subtext {{
            font-size: 11px;
            color: {t['text_muted']};
            margin-top: 4px;
        }}

        /* Status Pills */
        .status-pill {{
            display: inline-block;
            padding: 5px 12px;
            font-size: 11.5px;
            font-weight: 700;
            border-radius: 9999px;
            letter-spacing: 0.7px;
            text-transform: uppercase;
            font-family: "JetBrains Mono", Consolas, monospace;
        }}
        .status-low {{
            background: {t['low_bg']};
            color: {t['low_fg']} !important;
            border: 1px solid {t['low_border']};
        }}
        .status-advisory {{
            background: {t['adv_bg']};
            color: {t['adv_fg']} !important;
            border: 1px solid {t['adv_border']};
        }}
        .status-nominal {{
            background: {t['nom_bg']};
            color: {t['nom_fg']} !important;
            border: 1px solid {t['nom_border']};
        }}

        /* Advisory Panel */
        .advisory-panel {{
            background: {t['bg_card']};
            border-radius: 10px;
            padding: 16px 20px;
            margin: 16px 0 20px 0;
            border: 1px solid {t['border']};
            border-left: 4px solid {t['accent']};
            box-shadow: {t['shadow']};
        }}
        .advisory-panel.panel-low {{
            border-left-color: {t['low_border']};
            background: {t['low_bg']};
        }}
        .advisory-panel.panel-advisory {{
            border-left-color: {t['adv_border']};
            background: {t['adv_bg']};
        }}
        .advisory-panel.panel-nominal {{
            border-left-color: {t['nom_border']};
            background: {t['nom_bg']};
        }}

        /* Academic Disclaimer Banner */
        .academic-banner {{
            background: {t['banner_bg']};
            border: 1px solid {t['border']};
            border-radius: 8px;
            padding: 8px 14px;
            font-size: 11.5px;
            color: {t['text_secondary']} !important;
            text-align: center;
            margin-bottom: 14px;
        }}

        /* Password Policy Box */
        .pw-policy-box {{
            background: {t['bg_surface']};
            border: 1px solid {t['border']};
            border-radius: 8px;
            padding: 10px 14px;
            margin: 8px 0 12px 0;
            font-size: 12px;
            color: {t['text_secondary']};
        }}

        /* Metrics & Dataframes */
        div[data-testid="stMetric"] {{
            background: {t['bg_card']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 12px 16px;
            box-shadow: {t['shadow']};
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetricValue"] {{
            color: {t['text_primary']} !important;
        }}
        div[data-testid="stDataFrame"] {{
            border-radius: 8px;
            border: 1px solid {t['border']};
            background: {t['bg_card']};
        }}
        div[data-testid="stExpander"] {{
            background: {t['bg_card']};
            border: 1px solid {t['border']};
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return t


def render_password_policy_notice() -> None:
    """Displays the mandatory strong password requirements inside new-password forms."""
    st.markdown(
        """
        <div class="pw-policy-box">
            <strong>Password Requirements:</strong>
            Minimum <strong>12 characters</strong>, including at least
            <strong>1 uppercase</strong> (A-Z), <strong>1 lowercase</strong> (a-z),
            <strong>1 digit</strong> (0-9), and <strong>1 special character</strong> (!@#$%...).
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_password_errors(password: str, confirm_password: str) -> List[str]:
    """Validates password strength and confirmation match, returning error messages."""
    checks = validate_password_strength(password)
    errors: List[str] = []
    if not checks["length_ok"]:
        errors.append("at least 12 characters")
    if not checks["has_upper"]:
        errors.append("at least 1 uppercase letter (A-Z)")
    if not checks["has_lower"]:
        errors.append("at least 1 lowercase letter (a-z)")
    if not checks["has_digit"]:
        errors.append("at least 1 numeric digit (0-9)")
    if not checks["has_special"]:
        errors.append("at least 1 special character (!@#$%^&*...)")

    msgs: List[str] = []
    if errors:
        msgs.append("Password must include: " + ", ".join(errors) + ".")
    if password != confirm_password:
        msgs.append("Password and confirmation do not match.")
    return msgs


# -----------------------------------------------------------------------------
# Strict Machine Learning Pre-Flight Validation
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Validating Pinned Machine Learning Core...")
def load_and_validate_ml_core():
    """
    Loads and strictly validates the pinned 14-sensor model and scaler.
    Halts execution on mismatch or missing artifacts. Zero silent fallbacks.
    """
    if not MODEL_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Pinned model checkpoint not found: {MODEL_CHECKPOINT_PATH}"
        )
    if not SCALER_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Pinned scaler artifact not found: {SCALER_ARTIFACT_PATH}"
        )

    from tensorflow import keras

    model = keras.models.load_model(MODEL_CHECKPOINT_PATH, compile=False)
    scaler = joblib.load(SCALER_ARTIFACT_PATH)

    if model.input_shape != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Model input shape mismatch: expected {EXPECTED_INPUT_SHAPE}, got {model.input_shape}"
        )

    scaler_feature_count = getattr(scaler, "n_features_in_", None)
    if scaler_feature_count != EXPECTED_SENSOR_COUNT:
        raise ValueError(
            f"Scaler feature count mismatch: expected {EXPECTED_SENSOR_COUNT}, got {scaler_feature_count}"
        )

    scaler_names = getattr(scaler, "feature_names_in_", None)
    if scaler_names is not None and tuple(scaler_names) != VERIFIED_SENSOR_NAMES:
        raise ValueError(
            f"Scaler feature names mismatch: expected {VERIFIED_SENSOR_NAMES}, got {tuple(scaler_names)}"
        )

    return model, scaler


@st.cache_data(show_spinner="Loading C-MAPSS FD001 Telemetry...")
def load_test_fleet_data() -> Tuple[pd.DataFrame, np.ndarray]:
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing test telemetry: {TEST_DATA_PATH}")
    if not RUL_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing benchmark RUL labels: {RUL_DATA_PATH}")

    test_df = pd.read_csv(
        TEST_DATA_PATH, sep=r"\s+", header=None, names=RAW_COLUMNS
    )
    rul_labels = np.loadtxt(RUL_DATA_PATH)
    return test_df, rul_labels


# -----------------------------------------------------------------------------
# Mathematical Threshold Evaluation (Strictly Non-Overlapping)
# -----------------------------------------------------------------------------
def classify_rul(
    rul: float, low_t: float, adv_t: float
) -> Tuple[str, str, str, str]:
    """
    Classifies RUL according to strict project-defined research boundaries:
    - Low: RUL <= low_t
    - Advisory: low_t < RUL <= adv_t
    - Nominal: RUL > adv_t
    """
    if rul <= low_t:
        return (
            "LOW RUL RANGE",
            "status-low",
            "panel-low",
            f"Project Status: Low RUL Range (RUL ≤ {low_t:.1f} cycles). Prioritize research review based on experimental degradation trajectory.",
        )
    elif rul <= adv_t:
        return (
            "ADVISORY RANGE",
            "status-advisory",
            "panel-advisory",
            f"Project Status: Advisory Range ({low_t:.1f} < RUL ≤ {adv_t:.1f} cycles). Telemetry suggests progressive wear in experimental component.",
        )
    else:
        return (
            "NOMINAL RANGE",
            "status-nominal",
            "panel-nominal",
            f"Project Status: Nominal Range (RUL > {adv_t:.1f} cycles). Simulated unit is operating within higher remaining cycle horizon.",
        )


def calculate_nasa_phm_score(error: float) -> float:
    """Calculates official NASA PHM08 benchmark asymmetric score for one engine."""
    if error < 0:
        return float(np.expm1(-error / 13.0))
    else:
        return float(np.expm1(error / 10.0))


# -----------------------------------------------------------------------------
# STARTUP SEQUENCE (5-Step Deterministic Sequence)
# -----------------------------------------------------------------------------
preserve_legacy_files()
init_db_schema()

migration_status = get_migration_status()
if migration_status is None:
    migration_report = run_legacy_migration()
    migration_status = migration_report["status"]

if migration_status == "FAILED":
    st.error(
        "CRITICAL STARTUP ERROR: Legacy account migration failed. "
        "Application startup has been halted to prevent unauthorized access or inconsistent state. "
        "Please inspect migration logs or contact system administrator."
    )
    st.stop()

try:
    ml_model, ml_scaler = load_and_validate_ml_core()
    fleet_test_df, true_ruls = load_test_fleet_data()
except Exception as ml_err:
    st.error(f"MACHINE LEARNING INTEGRITY ERROR: {ml_err}")
    st.stop()

low_threshold, advisory_threshold = get_thresholds()
manager_bootstrap_eligible = is_manager_bootstrap_eligible()

theme = apply_theme_css(is_authenticated=st.session_state.auth_user is not None)


# -----------------------------------------------------------------------------
# AUTHENTICATION SCREEN: LOGIN, REGISTRATION & INITIAL BOOTSTRAP
# -----------------------------------------------------------------------------
if st.session_state.auth_user is None:
    top_l, top_r = st.columns([8, 2])
    with top_l:
        st.markdown(
            """
            <div class="academic-banner">
                <strong>Academic Research Disclaimer:</strong> This decision-support platform is developed strictly for algorithmic evaluation
                using the simulated NASA C-MAPSS FD001 benchmark dataset. It carries no official affiliation with NASA and is not certified for aviation maintenance operations.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_r:
        next_label = "☀️ Light Mode" if st.session_state.ui_theme == "dark" else "🌙 Dark Mode"
        if st.button(next_label, key="auth_theme_toggle", use_container_width=True):
            st.session_state.ui_theme = "light" if st.session_state.ui_theme == "dark" else "dark"
            st.rerun()

    col_l, col_center, col_r = st.columns([1, 2.2, 1])
    with col_center:
        st.markdown(
            """
            <div class="auth-hero">
                <h2>Turbofan RUL Decision-Support Platform</h2>
                <p>C-MAPSS FD001 Academic Benchmark • Authentication Gateway</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # MODE A: ONE-TIME FLEET MANAGER BOOTSTRAP (Eligible iff ZERO Fleet Managers exist)
        if manager_bootstrap_eligible:
            st.warning(
                "System Initialization: Zero Fleet Manager accounts exist. "
                "Initial Manager Bootstrap is available. Existing technician accounts remain intact."
            )
            with st.form("bootstrap_form"):
                st.subheader("Initialize Primary Fleet Manager")
                b_name = st.text_input("Administrator Full Name", placeholder="e.g. Samya Arora")
                b_user = st.text_input("Manager Username", placeholder="e.g. admin")
                b_pass = st.text_input("Manager Password", type="password", placeholder="Minimum 12 characters")
                b_pass_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                render_password_policy_notice()
                submit_bootstrap = st.form_submit_button(
                    "Bootstrap Fleet Manager Account", type="primary", use_container_width=True
                )

                if submit_bootstrap:
                    pw_errors = format_password_errors(b_pass, b_pass_confirm)
                    if not b_user.strip() or not b_pass or not b_name.strip():
                        st.error("All bootstrap fields are required.")
                    elif pw_errors:
                        for err in pw_errors:
                            st.error(err)
                    else:
                        pw_hash, salt_hex = hash_password(b_pass)
                        try:
                            create_initial_manager_atomic(
                                username=b_user,
                                password_hash=pw_hash,
                                salt_hex=salt_hex,
                                full_name=b_name,
                            )
                            st.success("Fleet Manager account successfully initialized! Please sign in.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Bootstrap Failed: {e}")

        # MODE B: STANDARD SIGN IN & SIGN UP
        else:
            tab_signin, tab_signup = st.tabs(["Sign In", "Sign Up"])

            with tab_signin:
                with st.form("signin_form"):
                    u_name = st.text_input("Username", placeholder="Enter your username")
                    u_pass = st.text_input("Password", type="password", placeholder="Enter your password")
                    btn_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)

                    if btn_login:
                        user_record = authenticate_user(u_name, u_pass)
                        if user_record:
                            st.session_state.auth_user = user_record
                            st.session_state.tech_nav = "Engine Diagnostics"
                            st.session_state.mgr_nav = "Fleet Overview"
                            st.rerun()
                        else:
                            st.error("Authentication failed: Invalid username or password.")

            with tab_signup:
                account_type = st.radio(
                    "Account Type",
                    ["Technician", "Manager"],
                    horizontal=True,
                    key="signup_account_type",
                )
                if account_type == "Technician":
                    st.caption("Open registration for Field Technician accounts.")
                else:
                    st.caption(
                        "Manager registration requires a valid single-use invitation code issued by an existing Fleet Manager."
                    )

                with st.form("signup_form"):
                    r_fullname = st.text_input("Full Name", placeholder="e.g. Samya Arora")
                    r_username = st.text_input("Username", placeholder="Choose a username")
                    r_password = st.text_input("Password", type="password", placeholder="Minimum 12 characters")
                    r_password_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                    r_invite_code = ""
                    if account_type == "Manager":
                        r_invite_code = st.text_input(
                            "Manager Invitation Code",
                            type="password",
                            placeholder="Enter invitation code from an existing Manager",
                        )
                    render_password_policy_notice()
                    btn_reg = st.form_submit_button(
                        f"Create {account_type} Account", type="primary", use_container_width=True
                    )

                    if btn_reg:
                        pw_errors = format_password_errors(r_password, r_password_confirm)
                        if not r_username.strip() or not r_password or not r_fullname.strip():
                            st.error("Full Name, Username, and Password are required.")
                        elif pw_errors:
                            for err in pw_errors:
                                st.error(err)
                        elif account_type == "Manager" and not r_invite_code.strip():
                            st.error("A valid Manager Invitation Code is required for Manager accounts.")
                        else:
                            try:
                                if account_type == "Technician":
                                    pw_hash, salt_hex = hash_password(r_password)
                                    create_technician_account(
                                        username=r_username,
                                        password_hash=pw_hash,
                                        salt_hex=salt_hex,
                                        full_name=r_fullname,
                                    )
                                    st.success("Technician account created! You can now Sign In.")
                                else:
                                    register_manager_with_invite(
                                        username=r_username,
                                        password=r_password,
                                        full_name=r_fullname,
                                        invite_code=r_invite_code,
                                    )
                                    st.success("Fleet Manager account created! You can now Sign In.")
                            except Exception as reg_err:
                                st.error(f"Sign Up error: {reg_err}")

    st.stop()


# -----------------------------------------------------------------------------
# AUTHENTICATED APPLICATION: COMPACT HEADER & SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
current_user = st.session_state.auth_user
role_pill_cls = "status-nominal" if current_user["role"] == "Fleet Manager" else "status-advisory"

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 4px 2px 12px 2px; border-bottom: 1px solid {theme['border']}; margin-bottom: 14px;">
            <div style="font-size: 14px; font-weight: 700; color: {theme['text_primary']};">
                C-MAPSS FD001
            </div>
            <div style="font-size: 11px; color: {theme['text_muted']}; margin-top: 2px;">
                Predictive Maintenance
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if current_user["role"] == "Field Technician":
        tech_alerts = get_technician_alerts(current_user["username"])
        unread_count = sum(1 for a in tech_alerts if not a["is_acknowledged"])
        nav_items = [
            ("Engine Diagnostics", "Engine Diagnostics"),
            ("Notifications", f"Notifications ({unread_count})" if unread_count > 0 else "Notifications"),
            ("Inspection Logbook", "Inspection Logbook"),
            ("Research SOP", "Research SOP"),
        ]
        if st.session_state.tech_nav not in [k for k, _ in nav_items]:
            st.session_state.tech_nav = "Engine Diagnostics"
        for key_name, label in nav_items:
            is_active = st.session_state.tech_nav == key_name
            if st.button(
                label,
                key=f"sb_tech_{key_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.tech_nav = key_name
                st.rerun()
    elif current_user["role"] == "Fleet Manager":
        nav_items = [
            ("Fleet Overview", "Fleet Overview"),
            ("Engine Diagnostics", "Engine Diagnostics"),
            ("Alert Center", "Alert Center"),
            ("Inspection Logbook", "Inspection Logbook"),
            ("User Management", "User Management"),
            ("Model Evaluation", "Model Evaluation"),
        ]
        if st.session_state.mgr_nav not in [k for k, _ in nav_items]:
            st.session_state.mgr_nav = "Fleet Overview"
        for key_name, label in nav_items:
            is_active = st.session_state.mgr_nav == key_name
            if st.button(
                label,
                key=f"sb_mgr_{key_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.mgr_nav = key_name
                st.rerun()

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.caption(f"Signed in: **{current_user['username']}** ({current_user['role']})")

# Compact Top Header
hdr_left, hdr_right_user, hdr_theme, hdr_logout = st.columns([5.2, 2.6, 1.2, 1.0])
with hdr_left:
    st.markdown(
        f"""
        <div style="padding: 4px 0;">
            <div style="font-size: 19px; font-weight: 700; color: {theme['text_primary']}; line-height: 1.2;">
                Turbofan RUL Decision-Support Platform
            </div>
            <div style="font-size: 11px; color: {theme['text_muted']}; text-transform: uppercase; letter-spacing: 0.8px; margin-top: 2px;">
                Simulated NASA C-MAPSS FD001 Benchmark
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right_user:
    st.markdown(
        f"""
        <div style="text-align: right; padding-top: 4px;">
            <span style="font-size: 13px; color: {theme['text_secondary']}; margin-right: 8px;">
                <strong>{current_user['full_name']}</strong>
            </span>
            <span class="status-pill {role_pill_cls}">{current_user['role']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_theme:
    theme_btn_label = "Light" if st.session_state.ui_theme == "dark" else "Dark"
    if st.button(f"Theme: {theme_btn_label}", key="nav_theme_toggle", use_container_width=True):
        st.session_state.ui_theme = "light" if st.session_state.ui_theme == "dark" else "dark"
        st.rerun()
with hdr_logout:
    if st.button("Sign Out", key="btn_logout", use_container_width=True):
        st.session_state.auth_user = None
        st.rerun()

st.markdown(
    """
    <div class="academic-banner">
        <strong>Academic Project Notice:</strong> Simulated research data from NASA C-MAPSS FD001.
        This is an experimental decision-support model and is not a certified aviation maintenance system.
    </div>
    """,
    unsafe_allow_html=True,
)


def map_health_status(rul: float, low_t: float, adv_t: float) -> Tuple[str, str, str, str]:
    """Maps RUL thresholds to consistent Healthy (Green), Warning (Amber), Critical (Red)."""
    if rul <= low_t:
        return (
            "Critical",
            "status-low",
            "panel-low",
            f"Predicted RUL is at or below {low_t:.0f} cycles. Prioritize diagnostic review.",
        )
    elif rul <= adv_t:
        return (
            "Warning",
            "status-advisory",
            "panel-advisory",
            f"Predicted RUL is between {low_t:.0f} and {adv_t:.0f} cycles. Progressive degradation indicated.",
        )
    else:
        return (
            "Healthy",
            "status-nominal",
            "panel-nominal",
            f"Predicted RUL is above {adv_t:.0f} cycles. Telemetry within nominal operating horizon.",
        )


def render_engine_diagnostics_view(allow_note_entry: bool) -> None:
    """Shared Individual Engine Diagnostics view for both Technicians and Managers (all 100 engines)."""
    st.markdown("### Engine Diagnostics")
    st.caption(
        "Inspect predicted Remaining Useful Life (RUL), latest cycle telemetry across all 14 sensors, "
        "and recorded inspection history for any of the 100 simulated FD001 benchmark engines."
    )

    default_idx = max(0, min(99, int(st.session_state.get("selected_engine_id", 1)) - 1))
    col_select, col_info = st.columns([2, 3])
    with col_select:
        selected_unit = st.selectbox(
            "Select Engine Unit (1–100):",
            options=list(range(1, 101)),
            index=default_idx,
            format_func=lambda x: f"Engine #{x:03d}",
            key="diag_engine_selector",
        )
        st.session_state.selected_engine_id = int(selected_unit)

    unit_rows = fleet_test_df[fleet_test_df["unit_id"] == selected_unit].sort_values("cycle")
    observed_cycles = int(unit_rows["cycle"].max())
    min_cycle = int(unit_rows["cycle"].min())
    window_raw_df = unit_rows.iloc[-WINDOW_SIZE:][list(VERIFIED_SENSOR_NAMES)]

    scaled_input = ml_scaler.transform(window_raw_df).reshape(1, WINDOW_SIZE, EXPECTED_SENSOR_COUNT)
    pred_rul_raw = float(ml_model.predict(scaled_input, verbose=0)[0, 0])
    predicted_rul = max(0.0, pred_rul_raw)
    actual_benchmark_rul = float(true_ruls[selected_unit - 1])

    health_label, pill_cls, panel_cls, health_summary = map_health_status(
        predicted_rul, low_threshold, advisory_threshold
    )

    with col_info:
        st.markdown(
            f"""
            <div style="background: {theme['bg_card']}; padding: 12px 16px; border-radius: 8px; border: 1px solid {theme['border']}; font-size: 12.5px; color: {theme['text_secondary']};">
                <strong>Engine Unit:</strong> Simulated Unit #{selected_unit:03d} (C-MAPSS FD001)<br>
                <strong>Observed Sequence:</strong> Cycles {min_cycle}–{observed_cycles} (final 30-cycle diagnostic window)
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Engine ID</div>
                <div class="kpi-value" style="color: {theme['text_primary']};">#{selected_unit:03d}</div>
                <div class="kpi-subtext">FD001 Benchmark Unit</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Predicted RUL</div>
                <div class="kpi-value">{predicted_rul:.1f}</div>
                <div class="kpi-subtext">Estimated Cycles Remaining</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        status_color = (
            theme["low_fg"]
            if health_label == "Critical"
            else (theme["adv_fg"] if health_label == "Warning" else theme["nom_fg"])
        )
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Health Status</div>
                <div class="kpi-value" style="color: {status_color};">{health_label}</div>
                <div class="kpi-subtext">Threshold-Based Assessment</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Latest Observed Cycle</div>
                <div class="kpi-value" style="color: {theme['text_primary']};">{observed_cycles}</div>
                <div class="kpi-subtext">Projected End Cycle: {int(observed_cycles + predicted_rul)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="advisory-panel {panel_cls}">
            <span class="status-pill {pill_cls}">{health_label}</span>
            <span style="font-size: 13.5px; color: {theme['text_primary']}; margin-left: 10px;">
                {health_summary}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 14-Sensor Telemetry (Latest Observed Cycle)")
    latest_readings = window_raw_df.iloc[-1]
    sensor_table_rows = []
    for s_id in VERIFIED_SENSOR_NAMES:
        meta = SENSOR_METADATA.get(s_id, {"name": s_id, "unit": ""})
        val = float(latest_readings[s_id])
        sensor_table_rows.append(
            {
                "Sensor": s_id,
                "Subsystem / Measurement": meta["name"],
                "Latest Reading": f"{val:.2f} {meta['unit']}".strip(),
            }
        )
    st.dataframe(pd.DataFrame(sensor_table_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Engine Inspection History")
    unit_notes = [n for n in get_inspection_notes(limit=200) if int(n["unit_id"]) == selected_unit]
    if unit_notes:
        hist_df = pd.DataFrame(unit_notes)[
            ["created_at", "technician_username", "observed_cycle", "status_label", "notes"]
        ].rename(
            columns={
                "created_at": "Date / Time (UTC)",
                "technician_username": "Technician",
                "observed_cycle": "Cycle",
                "status_label": "Status",
                "notes": "Observation",
            }
        )
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.info(f"No inspection observations recorded yet for Engine #{selected_unit:03d}.")

    if allow_note_entry:
        with st.expander(f"Record Inspection Observation for Engine #{selected_unit:03d}"):
            with st.form("tech_note_form"):
                note_text = st.text_area(
                    "Observation Remarks",
                    placeholder="Enter inspection findings (5–1,000 characters)...",
                    max_chars=1000,
                )
                submitted_note = st.form_submit_button("Save Observation", type="primary")
                if submitted_note:
                    try:
                        add_inspection_note(
                            unit_id=selected_unit,
                            observed_cycle=observed_cycles,
                            technician_username=current_user["username"],
                            predicted_rul=round(predicted_rul, 1),
                            actual_rul=round(actual_benchmark_rul, 1),
                            status_label=health_label,
                            notes=note_text,
                        )
                        st.success(f"Observation saved for Engine #{selected_unit:03d} at Cycle {observed_cycles}.")
                        st.rerun()
                    except ValueError as note_err:
                        st.error(str(note_err))


# =============================================================================
# ROLE 1: FIELD TECHNICIAN PORTAL
# =============================================================================
if current_user["role"] == "Field Technician":
    tech_section = st.session_state.tech_nav

    if tech_section == "Engine Diagnostics":
        render_engine_diagnostics_view(allow_note_entry=True)

    elif tech_section == "Notifications":
        st.markdown("### Notifications & Fleet Alerts")
        st.caption("Alerts issued by Fleet Managers. Acknowledge notifications after review.")
        t_alerts = get_technician_alerts(current_user["username"])
        if not t_alerts:
            st.info("No alerts or announcements have been issued yet.")
        else:
            for al in t_alerts:
                prio_cls = (
                    "status-low"
                    if al["priority"] == "High"
                    else ("status-advisory" if al["priority"] == "Medium" else "status-nominal")
                )
                status_text = (
                    f"Acknowledged ({al['acknowledged_at']})"
                    if al["is_acknowledged"]
                    else "Unread — Pending Acknowledgement"
                )
                st.markdown(
                    f"""
                    <div class="advisory-panel" style="margin-bottom: 10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                            <div>
                                <span class="status-pill {prio_cls}">{al['priority']}</span>
                                <strong style="margin-left:10px; font-size:15px;">{al['title']}</strong>
                            </div>
                            <span style="font-size:12px; color:{theme['text_muted']};">{status_text}</span>
                        </div>
                        <p style="margin:8px 0 4px 0; font-size:13.5px;">{al['message']}</p>
                        <div style="font-size:11.5px; color:{theme['text_muted']};">
                            Issued by {al['created_by']} • {al['created_at']} UTC
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if not al["is_acknowledged"]:
                    if st.button("Acknowledge Alert", key=f"ack_btn_{al['id']}", type="primary"):
                        acknowledge_alert(al["id"], current_user["username"])
                        st.success("Alert acknowledged.")
                        st.rerun()

    elif tech_section == "Research SOP":
        st.markdown("### Standard Research Operating Procedure & Protocol")
        st.markdown(
            r"""
            #### 1. Dataset & Modeling Protocol
            * **Dataset:** NASA C-MAPSS FD001 benchmark (single operating condition, High-Pressure Compressor degradation mode).
            * **Input Pipeline:** 30-cycle temporal sliding window sequence across 14 selected non-constant sensory channels.
            * **Labeling:** Remaining Useful Life (RUL) with a piecewise linear ceiling cap at 125 cycles.
            * **Normalization:** `MinMaxScaler` fitted solely on training engines (80%) to prevent data contamination.

            #### 2. Health Status Classification
            * **Critical ($RUL \le T_{Low}$):** Unit is near its projected functional limit. Prioritize diagnostic review.
            * **Warning ($T_{Low} < RUL \le T_{Adv}$):** Progressive degradation observed in sensor trajectory.
            * **Healthy ($RUL > T_{Adv}$):** Stable sensory readings with extended estimated lifetime.
            """
        )

    elif tech_section == "Inspection Logbook":
        st.markdown("### Inspection Logbook")
        st.caption(
            "Record new inspection observations and review your personal inspection activity."
        )

        st.markdown("#### Record Inspection Observation")
        obs_unit_id = st.selectbox(
            "Simulated Engine ID:",
            options=list(range(1, 101)),
            index=0,
            format_func=lambda x: f"Engine #{x:03d}",
            key="logbook_unit_select",
        )
        obs_rows = fleet_test_df[fleet_test_df["unit_id"] == obs_unit_id].sort_values("cycle")
        obs_cycle = int(obs_rows["cycle"].max())
        obs_window = obs_rows.iloc[-WINDOW_SIZE:][list(VERIFIED_SENSOR_NAMES)]
        obs_scaled = ml_scaler.transform(obs_window).reshape(1, WINDOW_SIZE, EXPECTED_SENSOR_COUNT)
        obs_pred_rul = max(0.0, float(ml_model.predict(obs_scaled, verbose=0)[0, 0]))
        obs_actual_rul = float(true_ruls[obs_unit_id - 1])
        obs_status, _, _, _ = map_health_status(obs_pred_rul, low_threshold, advisory_threshold)

        with st.form("logbook_record_form"):
            meta_c1, meta_c2, meta_c3 = st.columns(3)
            with meta_c1:
                st.text_input("Current Observed Cycle", value=str(obs_cycle), disabled=True)
            with meta_c2:
                st.text_input("Predicted RUL", value=f"{obs_pred_rul:.1f} cycles ({obs_status})", disabled=True)
            with meta_c3:
                st.text_input("Technician", value=current_user["username"], disabled=True)

            obs_text = st.text_area(
                "Inspection Observation",
                placeholder="Enter observed degradation indicators or inspection remarks (5–1,000 characters)...",
                max_chars=1000,
                height=110,
            )
            save_obs_btn = st.form_submit_button("Save Observation", type="primary", use_container_width=True)

            if save_obs_btn:
                try:
                    add_inspection_note(
                        unit_id=int(obs_unit_id),
                        observed_cycle=obs_cycle,
                        technician_username=current_user["username"],
                        predicted_rul=round(obs_pred_rul, 1),
                        actual_rul=round(obs_actual_rul, 1),
                        status_label=obs_status,
                        notes=obs_text,
                    )
                    st.success(f"Observation saved for Engine #{obs_unit_id:03d} at Cycle {obs_cycle}.")
                    st.rerun()
                except Exception as save_err:
                    st.error(f"Could not save observation: {save_err}")

        st.markdown("---")
        st.markdown("#### My Inspection Activity")
        my_notes = [
            n
            for n in get_inspection_notes(limit=500)
            if n["technician_username"] == current_user["username"]
        ]
        if not my_notes:
            st.info("You have not recorded any inspection observations yet.")
        else:
            my_df = pd.DataFrame(my_notes)
            my_df["date_only"] = pd.to_datetime(my_df["created_at"], errors="coerce").dt.date

            tf1, tf2 = st.columns(2)
            with tf1:
                eng_opts = ["All Engines"] + sorted(my_df["unit_id"].dropna().astype(int).unique().tolist())
                sel_eng = st.selectbox(
                    "Filter by Engine ID:",
                    options=eng_opts,
                    format_func=lambda x: x if isinstance(x, str) else f"Engine #{x:03d}",
                    key="tech_log_unit_filter",
                )
            with tf2:
                valid_dates = my_df["date_only"].dropna()
                if not valid_dates.empty:
                    min_d, max_d = valid_dates.min(), valid_dates.max()
                    date_range = st.date_input(
                        "Filter by Date (UTC):",
                        value=(min_d, max_d),
                        min_value=min_d,
                        max_value=max_d,
                        key="tech_log_date_filter",
                    )
                else:
                    date_range = None

            filtered_my = my_df.copy()
            if sel_eng != "All Engines":
                filtered_my = filtered_my[filtered_my["unit_id"] == int(sel_eng)]
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                d_s, d_e = date_range
                filtered_my = filtered_my[
                    (filtered_my["date_only"] >= d_s) & (filtered_my["date_only"] <= d_e)
                ]

            view_my = filtered_my[
                ["unit_id", "observed_cycle", "predicted_rul", "status_label", "notes", "created_at"]
            ].rename(
                columns={
                    "unit_id": "Engine ID",
                    "observed_cycle": "Cycle",
                    "predicted_rul": "Predicted RUL",
                    "status_label": "Status",
                    "notes": "Observation",
                    "created_at": "Date / Time (UTC)",
                }
            )
            st.dataframe(view_my, use_container_width=True, hide_index=True)


# =============================================================================
# ROLE 2: FLEET MANAGER PORTAL
# =============================================================================
elif current_user["role"] == "Fleet Manager":
    @st.cache_data(show_spinner="Evaluating 100 Simulated Fleet Units...")
    def evaluate_fleet_predictions() -> pd.DataFrame:
        records = []
        for uid in range(1, 101):
            e_rows = fleet_test_df[fleet_test_df["unit_id"] == uid].sort_values("cycle")
            obs_c = int(e_rows["cycle"].max())
            w_raw = e_rows.iloc[-WINDOW_SIZE:][list(VERIFIED_SENSOR_NAMES)]
            w_scaled = ml_scaler.transform(w_raw).reshape(1, WINDOW_SIZE, EXPECTED_SENSOR_COUNT)
            p = max(0.0, float(ml_model.predict(w_scaled, verbose=0)[0, 0]))
            a = float(true_ruls[uid - 1])
            d = p - a
            phm = calculate_nasa_phm_score(d)
            records.append(
                {
                    "unit_id": uid,
                    "cycles": obs_c,
                    "predicted_rul": round(p, 1),
                    "actual_rul": round(a, 1),
                    "error": round(d, 1),
                    "phm_score": round(phm, 2),
                }
            )
        return pd.DataFrame(records)

    fleet_summary_df = evaluate_fleet_predictions()

    low_count = int((fleet_summary_df["predicted_rul"] <= low_threshold).sum())
    advisory_count = int(
        (
            (fleet_summary_df["predicted_rul"] > low_threshold)
            & (fleet_summary_df["predicted_rul"] <= advisory_threshold)
        ).sum()
    )
    nominal_count = int((fleet_summary_df["predicted_rul"] > advisory_threshold).sum())

    mgr_section = st.session_state.mgr_nav

    if mgr_section == "Fleet Overview":
        st.markdown("### Fleet Overview")
        st.caption(
            "Real-time operational summary across all 100 simulated FD001 engines, recent technician inspections, and active alerts."
        )

        all_notes = get_inspection_notes(limit=500)
        attention_count = low_count + advisory_count

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        cards = [
            ("Total Engines", "100", "FD001 Fleet", theme["text_primary"], theme["border"]),
            ("Healthy Engines", str(nominal_count), f"RUL > {advisory_threshold:.0f} cyc", theme["nom_fg"], theme["nom_border"]),
            ("Warning Engines", str(advisory_count), f"{low_threshold:.0f} < RUL ? {advisory_threshold:.0f}", theme["adv_fg"], theme["adv_border"]),
            ("Critical Engines", str(low_count), f"RUL ? {low_threshold:.0f} cyc", theme["low_fg"], theme["low_border"]),
            ("Recent Inspections", str(len(all_notes)), "Logged Observations", theme["accent"], theme["border"]),
            ("Requiring Attention", str(attention_count), "Critical + Warning", theme["adv_fg"], theme["adv_border"]),
        ]
        for col, (lbl, val, sub, color, border_top) in zip([c1, c2, c3, c4, c5, c6], cards):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card" style="border-top: 3px solid {border_top}; padding: 14px 10px;">
                        <div class="kpi-label">{lbl}</div>
                        <div class="kpi-value" style="font-size: 26px; color: {color};">{val}</div>
                        <div class="kpi-subtext">{sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

        # Build last-inspection lookup per engine
        last_insp_map: Dict[int, str] = {}
        for n in all_notes:
            uid = int(n["unit_id"])
            if uid not in last_insp_map:
                last_insp_map[uid] = f"{n['created_at']} ({n['technician_username']})"

        # Section 1: Engines Requiring Attention
        st.markdown("#### Engines Requiring Attention")
        attn_df = fleet_summary_df[fleet_summary_df["predicted_rul"] <= advisory_threshold].copy()
        attn_df = attn_df.sort_values("predicted_rul", ascending=True).reset_index(drop=True)

        if attn_df.empty:
            st.success("All 100 engines are currently in Healthy range.")
        else:
            attn_df["Health Status"] = attn_df["predicted_rul"].apply(
                lambda r: "Critical" if r <= low_threshold else "Warning"
            )
            attn_df["Last Inspection"] = attn_df["unit_id"].apply(
                lambda u: last_insp_map.get(int(u), "None recorded")
            )
            attn_view = attn_df[["unit_id", "predicted_rul", "Health Status", "Last Inspection"]].rename(
                columns={"unit_id": "Engine ID", "predicted_rul": "Predicted RUL (Cycles)"}
            )
            st.dataframe(attn_view, use_container_width=True, hide_index=True)

            act_c1, act_c2 = st.columns([3, 1.5])
            with act_c1:
                open_uid = st.selectbox(
                    "Open Engine in Diagnostics:",
                    options=attn_df["unit_id"].tolist(),
                    format_func=lambda x: f"Engine #{int(x):03d}",
                    key="overview_open_uid",
                )
            with act_c2:
                st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
                if st.button("Open Engine Details", type="primary", use_container_width=True):
                    st.session_state.selected_engine_id = int(open_uid)
                    st.session_state.mgr_nav = "Engine Diagnostics"
                    st.rerun()

        st.markdown("---")
        col_recent, col_alerts = st.columns(2)

        # Section 2: Recent Activity
        with col_recent:
            st.markdown("#### Recent Activity")
            if not all_notes:
                st.info("No technician inspections have been recorded yet.")
            else:
                recent_df = pd.DataFrame(all_notes[:8])[
                    ["unit_id", "technician_username", "created_at", "status_label", "notes"]
                ].rename(
                    columns={
                        "unit_id": "Engine",
                        "technician_username": "Technician",
                        "created_at": "Date / Time (UTC)",
                        "status_label": "Status",
                        "notes": "Observation",
                    }
                )
                st.dataframe(recent_df, use_container_width=True, hide_index=True)

        # Section 3: Alerts Overview
        with col_alerts:
            st.markdown("#### Alerts Overview")
            alert_summary = get_alerts_with_ack_summary(limit=8)
            if not alert_summary:
                st.info("No alerts have been broadcast yet.")
            else:
                al_df = pd.DataFrame(alert_summary)[
                    ["title", "priority", "acknowledged_count", "pending_count", "created_at"]
                ].rename(
                    columns={
                        "title": "Alert",
                        "priority": "Priority",
                        "acknowledged_count": "Acknowledged",
                        "pending_count": "Pending",
                        "created_at": "Sent (UTC)",
                    }
                )
                st.dataframe(al_df, use_container_width=True, hide_index=True)
            if st.button("Open Alert Center", use_container_width=True):
                st.session_state.mgr_nav = "Alert Center"
                st.rerun()

    elif mgr_section == "Engine Diagnostics":
        render_engine_diagnostics_view(allow_note_entry=False)

    elif mgr_section == "Alert Center":
        st.markdown("### Manager Alert Center")
        st.caption(
            "Broadcast persistent alerts to all Field Technicians and track delivery and acknowledgements."
        )

        with st.form("create_alert_form"):
            st.markdown("#### Create Alert / Announcement")
            al_c1, al_c2 = st.columns([3, 1.2])
            with al_c1:
                al_title = st.text_input("Alert Title", placeholder="e.g. Inspect Critical Units #031 & #042")
            with al_c2:
                al_priority = st.selectbox("Priority", ["High", "Medium", "General"])
            al_msg = st.text_area(
                "Message",
                placeholder="Enter instructions or alert details for all Technicians (5?1,000 characters)...",
                max_chars=1000,
                height=100,
            )
            send_al_btn = st.form_submit_button("Send Alert to All Technicians", type="primary", use_container_width=True)

            if send_al_btn:
                try:
                    create_alert(
                        title=al_title,
                        message=al_msg,
                        priority=al_priority,
                        acting_manager_username=current_user["username"],
                    )
                    st.success("Alert broadcast to all Field Technicians.")
                    st.rerun()
                except Exception as al_err:
                    st.error(f"Could not send alert: {al_err}")

        st.markdown("---")
        st.markdown("#### Sent Alerts & Technician Acknowledgements")
        alerts_summary = get_alerts_with_ack_summary(limit=100)
        if not alerts_summary:
            st.info("No alerts have been broadcast yet.")
        else:
            for al in alerts_summary:
                prio_cls = (
                    "status-low"
                    if al["priority"] == "High"
                    else ("status-advisory" if al["priority"] == "Medium" else "status-nominal")
                )
                acked_str = ", ".join(al["acknowledged_by"]) if al["acknowledged_by"] else "None yet"
                pending_str = ", ".join(al["pending_by"]) if al["pending_by"] else "None (All acknowledged)"
                st.markdown(
                    f"""
                    <div class="advisory-panel" style="margin-bottom: 12px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                            <div>
                                <span class="status-pill {prio_cls}">{al['priority']}</span>
                                <strong style="margin-left:10px; font-size:15px;">{al['title']}</strong>
                            </div>
                            <span style="font-size:12px; color:{theme['text_muted']};">
                                {al['acknowledged_count']} / {al['total_technicians']} Acknowledged ? {al['created_at']} UTC
                            </span>
                        </div>
                        <p style="margin:8px 0 8px 0; font-size:13.5px;">{al['message']}</p>
                        <div style="font-size:12px; color:{theme['text_secondary']};">
                            <strong>Acknowledged by:</strong> {acked_str} &nbsp;|&nbsp;
                            <strong>Pending:</strong> {pending_str}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    elif mgr_section == "Inspection Logbook":
        st.markdown("### Fleet Inspection Logbook")
        st.caption("Read-only inspection records across all Technicians.")

        all_notes = get_inspection_notes(limit=500)
        if not all_notes:
            st.info("No inspection observations have been recorded across the fleet yet.")
        else:
            raw_df = pd.DataFrame(all_notes)
            raw_df["date_only"] = pd.to_datetime(raw_df["created_at"], errors="coerce").dt.date

            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                unit_options = ["All Engines"] + sorted(raw_df["unit_id"].dropna().astype(int).unique().tolist())
                sel_unit_filter = st.selectbox(
                    "Filter by Engine ID:",
                    options=unit_options,
                    format_func=lambda x: x if isinstance(x, str) else f"Engine #{x:03d}",
                    key="mgr_log_unit_filter",
                )
            with f_col2:
                tech_options = ["All Technicians"] + sorted(raw_df["technician_username"].dropna().unique().tolist())
                sel_tech_filter = st.selectbox(
                    "Filter by Technician:",
                    options=tech_options,
                    key="mgr_log_tech_filter",
                )
            with f_col3:
                valid_dates = raw_df["date_only"].dropna()
                if not valid_dates.empty:
                    min_d, max_d = valid_dates.min(), valid_dates.max()
                    date_range = st.date_input(
                        "Filter by Date (UTC):",
                        value=(min_d, max_d),
                        min_value=min_d,
                        max_value=max_d,
                        key="mgr_log_date_filter",
                    )
                else:
                    date_range = None

            filtered_df = raw_df.copy()
            if sel_unit_filter != "All Engines":
                filtered_df = filtered_df[filtered_df["unit_id"] == int(sel_unit_filter)]
            if sel_tech_filter != "All Technicians":
                filtered_df = filtered_df[filtered_df["technician_username"] == sel_tech_filter]
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                d_start, d_end = date_range
                filtered_df = filtered_df[
                    (filtered_df["date_only"] >= d_start) & (filtered_df["date_only"] <= d_end)
                ]

            display_df = filtered_df[
                ["unit_id", "observed_cycle", "technician_username", "predicted_rul", "status_label", "notes", "created_at"]
            ].rename(
                columns={
                    "unit_id": "Engine ID",
                    "observed_cycle": "Cycle",
                    "technician_username": "Technician",
                    "predicted_rul": "Predicted RUL",
                    "status_label": "Status",
                    "notes": "Observation",
                    "created_at": "Date / Time (UTC)",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            csv_fleet_notes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Filtered Inspection Logbook (CSV)",
                data=csv_fleet_notes,
                file_name="fleet_inspection_logbook.csv",
                mime="text/csv",
            )

    elif mgr_section == "User Management":
        st.markdown("### User Management")
        st.caption(
            "Manage registered accounts, issue single-use Manager invitations, configure RUL thresholds, and review the audit trail."
        )

        um_tab_users, um_tab_invites, um_tab_audit = st.tabs(
            ["Users & Accounts", "Manager Invitations", "Audit Trail & Thresholds"]
        )

        with um_tab_users:
            all_users = list_all_users()
            if all_users:
                users_display = pd.DataFrame(all_users)[
                    ["id", "username", "full_name", "role", "created_at", "last_login"]
                ].rename(
                    columns={
                        "id": "ID",
                        "username": "Username",
                        "full_name": "Full Name",
                        "role": "Role",
                        "created_at": "Created (UTC)",
                        "last_login": "Last Login (UTC)",
                    }
                )
                st.dataframe(users_display, use_container_width=True, hide_index=True)

            st.markdown("---")
            col_create_acc, col_elevate, col_delete = st.columns(3)

            with col_create_acc:
                st.markdown("#### Create Account")
                with st.form("admin_create_account_form"):
                    na_role = st.selectbox("Account Role", ["Field Technician", "Fleet Manager"])
                    na_fullname = st.text_input("Full Name", placeholder="e.g. Lead Engineer")
                    na_username = st.text_input("Username", placeholder="Choose username")
                    na_password = st.text_input("Password", type="password", placeholder="Minimum 12 characters")
                    na_password_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                    render_password_policy_notice()
                    btn_create_acc = st.form_submit_button("Create Account", type="primary", use_container_width=True)

                    if btn_create_acc:
                        pw_errors = format_password_errors(na_password, na_password_confirm)
                        if not na_fullname.strip() or not na_username.strip() or not na_password:
                            st.error("All fields are required.")
                        elif pw_errors:
                            for err in pw_errors:
                                st.error(err)
                        else:
                            try:
                                if na_role == "Fleet Manager":
                                    create_fleet_manager_by_admin(
                                        username=na_username,
                                        password=na_password,
                                        full_name=na_fullname,
                                        acting_manager_username=current_user["username"],
                                    )
                                else:
                                    create_technician_by_admin(
                                        username=na_username,
                                        password=na_password,
                                        full_name=na_fullname,
                                        acting_manager_username=current_user["username"],
                                    )
                                st.success(f"{na_role} '{na_username.lower().strip()}' created.")
                                st.rerun()
                            except Exception as ca_err:
                                st.error(f"Creation rejected: {ca_err}")

            with col_elevate:
                st.markdown("#### Modify User Role")
                with st.form("role_elevation_form"):
                    target_user = st.selectbox(
                        "Target Username:",
                        options=[u["username"] for u in all_users],
                    )
                    target_role = st.selectbox(
                        "Assign Role:",
                        options=["Field Technician", "Fleet Manager"],
                    )
                    btn_elevate = st.form_submit_button("Update Role", use_container_width=True)

                    if btn_elevate:
                        try:
                            elevate_user_role(
                                target_username=target_user,
                                new_role=target_role,
                                acting_manager_username=current_user["username"],
                            )
                            st.success(f"Role for '{target_user}' updated to '{target_role}'.")
                            st.rerun()
                        except Exception as err:
                            st.error(f"Action rejected: {err}")

            with col_delete:
                st.markdown("#### Delete User Account")
                with st.form("user_deletion_form"):
                    delete_target = st.selectbox(
                        "Account to Delete:",
                        options=[u["username"] for u in all_users],
                        key="del_user_select",
                    )
                    confirm_del = st.checkbox("Confirm Account Deletion")
                    btn_delete = st.form_submit_button("Delete Account", use_container_width=True)
                    if btn_delete:
                        if not confirm_del:
                            st.warning("Please check the confirmation box.")
                        else:
                            try:
                                delete_user_account(
                                    target_username=delete_target,
                                    acting_manager_username=current_user["username"],
                                )
                                st.success(f"Account '{delete_target}' deleted.")
                                st.rerun()
                            except Exception as del_err:
                                st.error(f"Action rejected: {del_err}")

        with um_tab_invites:
            st.markdown("#### Manager Registration Invitations")
            st.caption(
                "Generate single-use invitation codes for Manager Sign Up. Codes are SHA-256 hashed in SQLite and shown only once."
            )

            with st.form("create_invite_form"):
                inv_c1, inv_c2 = st.columns([2.5, 1.5])
                with inv_c1:
                    inv_label = st.text_input("Invitation Label (Optional)", placeholder="e.g. Co-Manager Onboarding")
                with inv_c2:
                    inv_hours = st.number_input("Expires In (Hours)", min_value=1, max_value=720, value=72, step=12)
                btn_gen_inv = st.form_submit_button("Generate Single-Use Invitation Code", type="primary")
                if btn_gen_inv:
                    try:
                        new_code = create_manager_invite(
                            acting_manager_username=current_user["username"],
                            label=inv_label,
                            expires_hours=int(inv_hours),
                        )
                        st.session_state["last_generated_invite"] = new_code
                        st.rerun()
                    except Exception as inv_err:
                        st.error(f"Could not generate invite: {inv_err}")

            if st.session_state.get("last_generated_invite"):
                st.success(
                    "Invitation generated! Copy this code now ? it will not be shown again:"
                )
                st.code(st.session_state.pop("last_generated_invite"), language="text")

            invites = list_manager_invites()
            if invites:
                inv_df = pd.DataFrame(invites).rename(
                    columns={
                        "id": "ID",
                        "label": "Label",
                        "created_by": "Created By",
                        "created_at": "Created (UTC)",
                        "expires_at": "Expires (UTC)",
                        "used_by": "Used By",
                        "used_at": "Used At (UTC)",
                        "is_revoked": "Revoked",
                    }
                )
                st.dataframe(inv_df, use_container_width=True, hide_index=True)

                active_inv_ids = [
                    i["id"] for i in invites if i["used_by"] is None and not i["is_revoked"]
                ]
                if active_inv_ids:
                    with st.form("revoke_invite_form"):
                        rev_id = st.selectbox(
                            "Revoke Unused Invitation:",
                            options=active_inv_ids,
                            format_func=lambda x: f"Invitation #{x}",
                        )
                        if st.form_submit_button("Revoke Invitation"):
                            try:
                                revoke_manager_invite(int(rev_id), current_user["username"])
                                st.success(f"Invitation #{rev_id} revoked.")
                                st.rerun()
                            except Exception as rev_err:
                                st.error(f"Revoke failed: {rev_err}")
            else:
                st.info("No Manager invitations have been generated yet.")

        with um_tab_audit:
            st.markdown("#### Health Status Thresholds")
            with st.form("threshold_config_form"):
                new_low = st.slider(
                    "Critical Threshold (Cycles):",
                    min_value=5.0,
                    max_value=35.0,
                    value=float(low_threshold),
                    step=1.0,
                )
                new_advisory = st.slider(
                    "Warning Threshold (Cycles):",
                    min_value=30.0,
                    max_value=80.0,
                    value=float(advisory_threshold),
                    step=1.0,
                )
                if st.form_submit_button("Update Thresholds", type="primary"):
                    if new_low >= new_advisory:
                        st.error("Critical threshold must be strictly less than Warning threshold.")
                    else:
                        set_thresholds(new_low, new_advisory)
                        st.success(f"Thresholds updated: Critical ? {new_low:.0f} | Warning ? {new_advisory:.0f}")
                        st.rerun()

            st.markdown("---")
            st.markdown("#### Security Audit Trail")
            audit_rows = get_audit_trail(limit=200)
            if audit_rows:
                audit_df = pd.DataFrame(audit_rows).rename(
                    columns={
                        "id": "Event ID",
                        "actor_username": "Actor",
                        "action_type": "Action",
                        "target_username": "Target User",
                        "details": "Details",
                        "timestamp": "Timestamp (UTC)",
                    }
                )
                st.dataframe(audit_df, use_container_width=True, hide_index=True)
            else:
                st.info("No administrative audit events recorded yet.")

    elif mgr_section == "Model Evaluation":
        st.markdown("### Model Evaluation & Benchmark Verification (C-MAPSS FD001)")
        st.info(
            "Model Metrics Summary: **14.88 ? 0.18 RMSE**, **11.16 ? 0.18 MAE**, and **380.35 ? 13.25 NASA PHM Score** "
            "represent **mean ? sample standard deviation across three independent seed evaluations (Seeds 42, 43, 44)**. "
            "These are NOT ensemble results."
        )

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.metric("Test RMSE", "14.88 ? 0.18", help="Mean ? sample std dev across seeds 42, 43, 44")
        with b2:
            st.metric("Test MAE", "11.16 ? 0.18", help="Mean ? sample std dev across seeds 42, 43, 44")
        with b3:
            st.metric("NASA PHM Score", "380.35 ? 13.25", help="Mean ? sample std dev across seeds 42, 43, 44")
        with b4:
            st.metric("Pipeline Audit", "28 / 28 Passed", delta="Zero Leakage Verified", delta_color="normal")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Controlled Model Ablation Table (Official FD001 Test Set)")

        ablation_table = [
            {"Model Architecture": "14-Sensor LSTM (Active Core)", "Input Dimension": "30 ? 14 Sensors", "Test RMSE": "14.88 ? 0.18", "Test MAE": "11.16 ? 0.18", "NASA PHM Score": "380.35 ? 13.25", "Evaluation Type": "Mean over 3 Seeds (42, 43, 44)"},
            {"Model Architecture": "PCA LSTM (10 Components)", "Input Dimension": "30 ? 10 PCA", "Test RMSE": "15.48 ? 0.63", "Test MAE": "11.71 ? 0.21", "NASA PHM Score": "494.56 ? 159.96", "Evaluation Type": "Mean over 3 Seeds (42, 43, 44)"},
            {"Model Architecture": "PCA SimpleRNN", "Input Dimension": "30 ? 10 PCA", "Test RMSE": "19.13 ? 1.19", "Test MAE": "14.07 ? 1.07", "NASA PHM Score": "988.65 ? 227.45", "Evaluation Type": "Mean over 3 Seeds (42, 43, 44)"},
            {"Model Architecture": "Original 14-Sensor Ridge", "Input Dimension": "14 Sensors (Linear)", "Test RMSE": "21.61", "Test MAE": "17.33", "NASA PHM Score": "1087.16", "Evaluation Type": "Deterministic Single Fit"},
            {"Model Architecture": "PCA Ridge Baseline", "Input Dimension": "10 PCA (Linear)", "Test RMSE": "21.71", "Test MAE": "17.44", "NASA PHM Score": "1079.86", "Evaluation Type": "Deterministic Single Fit"},
        ]
        st.dataframe(pd.DataFrame(ablation_table), use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Predicted vs. Actual Benchmark Ground Truth (All 100 Test Units)")
        st.caption(
            "Actual Benchmark RUL comes from `RUL_FD001.txt` for offline academic evaluation only ? it is not a live operational measurement."
        )
        eval_df = fleet_summary_df.sort_values("unit_id", ascending=True).rename(
            columns={
                "unit_id": "Engine ID",
                "cycles": "Observed Cycles",
                "predicted_rul": "Predicted RUL",
                "actual_rul": "Actual Benchmark RUL",
                "error": "Error (Pred - Actual)",
                "phm_score": "NASA PHM Score",
            }
        )
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Compliance & Scientific Guardrails Audit")
        st.markdown(
            r"""
            * **GroupShuffleSplit Integrity:** Splitting conducted strictly by `unit_id`. Zero row-level chronological leakage.
            * **Zero Preprocessing Contamination:** `MinMaxScaler` fit solely on training engines (80%).
            * **Asymmetric Penalty Function:** Penalizes late predictions more severely ($d = \hat{y} - y$):
              - Early prediction penalty ($d < 0$): $\exp(-d/13) - 1$
              - Late prediction penalty ($d \ge 0$): $\exp(d/10) - 1$
            """
        )

else:
    st.error("Access Denied: Unrecognized user role. Please sign out and contact a Fleet Manager.")
    st.stop()
