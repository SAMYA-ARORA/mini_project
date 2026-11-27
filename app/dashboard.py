import base64
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from app.database import (
    add_inspection_note,
    authenticate_user,
    create_fleet_manager_by_admin,
    create_initial_manager_atomic,
    create_technician_account,
    delete_inspection_note_by_manager,
    delete_user_account,
    elevate_user_role,
    get_audit_trail,
    get_db_connection,
    get_inspection_notes,
    get_migration_status,
    get_thresholds,
    hash_password,
    init_db_schema,
    is_manager_bootstrap_eligible,
    list_all_users,
    preserve_legacy_files,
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
    initial_sidebar_state="collapsed",
)

if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "dark"
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "tech_nav" not in st.session_state:
    st.session_state.tech_nav = "Unit Diagnostic Workstation"
if "mgr_nav" not in st.session_state:
    st.session_state.mgr_nav = "Fleet Overview & Priority Queue"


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
        "bg_app": "#06090e",
        "bg_card": "rgba(11, 15, 23, 0.84)",
        "bg_auth_card": "rgba(10, 15, 26, 0.82)",
        "bg_surface": "#0f172a",
        "bg_input": "#111827",
        "bg_hover": "#1e293b",
        "text_primary": "#f0f6fc",
        "text_secondary": "#cbd5e1",
        "text_muted": "#94a3b8",
        "accent": "#00e5ff",
        "accent_alt": "#38bdf8",
        "accent_text": "#031525",
        "border": "rgba(56, 189, 248, 0.18)",
        "border_input": "rgba(56, 189, 248, 0.32)",
        "shadow": "0 8px 28px rgba(0, 0, 0, 0.48)",
        "low_bg": "rgba(255, 59, 48, 0.14)",
        "low_fg": "#ff6b6b",
        "low_border": "#ff3b30",
        "adv_bg": "rgba(255, 149, 0, 0.14)",
        "adv_fg": "#ffb84d",
        "adv_border": "#ff9500",
        "nom_bg": "rgba(0, 230, 118, 0.14)",
        "nom_fg": "#34d399",
        "nom_border": "#00e676",
        "banner_bg": "rgba(15, 23, 42, 0.72)",
        "login_scrim": "linear-gradient(135deg, rgba(4, 7, 13, 0.68) 0%, rgba(9, 17, 30, 0.56) 100%)",
        "app_scrim": "radial-gradient(circle at 50% 15%, rgba(15, 23, 42, 0.78) 0%, rgba(6, 9, 14, 0.96) 75%, #030508 100%)",
        "nav_bg": "rgba(11, 15, 23, 0.88)",
        "nav_active_bg": "rgba(0, 229, 255, 0.16)",
    },
    "light": {
        "bg_app": "#f4f7fb",
        "bg_card": "rgba(255, 255, 255, 0.96)",
        "bg_auth_card": "rgba(255, 255, 255, 0.92)",
        "bg_surface": "#ffffff",
        "bg_input": "#ffffff",
        "bg_hover": "#e2e8f0",
        "text_primary": "#0f172a",
        "text_secondary": "#334155",
        "text_muted": "#475569",
        "accent": "#0284c7",
        "accent_alt": "#0369a1",
        "accent_text": "#ffffff",
        "border": "#cbd5e1",
        "border_input": "#94a3b8",
        "shadow": "0 4px 18px rgba(15, 23, 42, 0.08)",
        "low_bg": "#fef2f2",
        "low_fg": "#b91c1c",
        "low_border": "#dc2626",
        "adv_bg": "#fffbeb",
        "adv_fg": "#b45309",
        "adv_border": "#d97706",
        "nom_bg": "#ecfdf5",
        "nom_fg": "#047857",
        "nom_border": "#059669",
        "banner_bg": "#e0f2fe",
        "login_scrim": "linear-gradient(135deg, rgba(241, 245, 249, 0.76) 0%, rgba(226, 232, 240, 0.66) 100%)",
        "app_scrim": "linear-gradient(180deg, #f8fafc 0%, #eff4fa 100%)",
        "nav_bg": "#ffffff",
        "nav_active_bg": "#e0f2fe",
    },
}


def apply_theme_css(is_authenticated: bool) -> Dict[str, str]:
    """Injects theme-calibrated CSS for Dark Aerospace or Light Laboratory mode."""
    t = THEME_TOKENS[st.session_state.ui_theme]
    bg_b64, bg_mime = load_background_asset()

    if not is_authenticated and bg_b64:
        app_bg_css = (
            f"background-image: {t['login_scrim']}, url('data:{bg_mime};base64,{bg_b64}');"
            "background-size: cover; background-position: center center; background-attachment: fixed;"
        )
    elif is_authenticated and bg_b64:
        if st.session_state.ui_theme == "dark":
            scrim = "linear-gradient(135deg, rgba(6, 9, 14, 0.90) 0%, rgba(6, 9, 14, 0.94) 100%)"
        else:
            scrim = "linear-gradient(135deg, rgba(244, 247, 251, 0.90) 0%, rgba(236, 243, 250, 0.94) 100%)"
        app_bg_css = (
            f"background-image: {scrim}, url('data:{bg_mime};base64,{bg_b64}');"
            "background-size: cover; background-position: center center; background-attachment: fixed;"
        )
    else:
        app_bg_css = f"background-image: {t['app_scrim']};"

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

        /* Horizontal Pill Navigation Bar (Authenticated Portals) */
        div[data-testid="stRadio"] > div[role="radiogroup"] {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: wrap !important;
            gap: 8px !important;
            background: {t['nav_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            padding: 6px 8px !important;
            margin-bottom: 18px !important;
            box-shadow: {t['shadow']} !important;
        }}
        div[data-testid="stRadio"] label[data-baseweb="radio"] {{
            background: transparent !important;
            padding: 8px 16px !important;
            border-radius: 8px !important;
            margin: 0 !important;
            cursor: pointer !important;
            border: 1px solid transparent !important;
        }}
        div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{
            display: none !important;
        }}
        div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
            background: {t['nav_active_bg']} !important;
            border-color: {t['accent']} !important;
        }}
        div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {{
            color: {t['accent']} !important;
            font-weight: 700 !important;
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

        # MODE B: STANDARD SIGN IN & TECHNICIAN REGISTRATION
        else:
            tab_signin, tab_register = st.tabs(["Sign In", "Technician Registration"])

            with tab_signin:
                with st.form("signin_form"):
                    u_name = st.text_input("Username", placeholder="Enter username")
                    u_pass = st.text_input("Password", type="password", placeholder="Enter password")
                    btn_login = st.form_submit_button("Authenticate", type="primary", use_container_width=True)

                    if btn_login:
                        user_record = authenticate_user(u_name, u_pass)
                        if user_record:
                            st.session_state.auth_user = user_record
                            st.rerun()
                        else:
                            st.error("Authentication failed: Invalid username or password.")

            with tab_register:
                st.caption(
                    "Public registration creates **Field Technician** accounts only. "
                    "Additional Fleet Manager accounts must be created or elevated by an existing Fleet Manager."
                )
                with st.form("reg_form"):
                    r_fullname = st.text_input("Full Name", placeholder="e.g. Field Engineer")
                    r_username = st.text_input("Username", placeholder="Choose username")
                    r_password = st.text_input("Password", type="password", placeholder="Minimum 12 characters")
                    r_password_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                    render_password_policy_notice()
                    btn_reg = st.form_submit_button(
                        "Register Field Technician Account", type="primary", use_container_width=True
                    )

                    if btn_reg:
                        pw_errors = format_password_errors(r_password, r_password_confirm)
                        if not r_username.strip() or not r_password or not r_fullname.strip():
                            st.error("All registration fields are required.")
                        elif pw_errors:
                            for err in pw_errors:
                                st.error(err)
                        else:
                            try:
                                pw_hash, salt_hex = hash_password(r_password)
                                create_technician_account(
                                    username=r_username,
                                    password_hash=pw_hash,
                                    salt_hex=salt_hex,
                                    full_name=r_fullname,
                                )
                                st.success("Technician account created successfully! Please sign in.")
                            except Exception as reg_err:
                                st.error(f"Registration error: {reg_err}")

    st.stop()


# -----------------------------------------------------------------------------
# AUTHENTICATED APPLICATION: UNIFIED COMMAND NAVBAR
# -----------------------------------------------------------------------------
current_user = st.session_state.auth_user
role_pill_cls = "status-nominal" if current_user["role"] == "Fleet Manager" else "status-advisory"

nav_left, nav_theme, nav_logout = st.columns([7.4, 1.4, 1.2])
with nav_left:
    st.markdown(
        f"""
        <div class="command-navbar">
            <div class="command-title-box">
                <h1>Turbofan RUL Decision-Support Platform</h1>
                <p>Simulated Run-to-Failure Analysis • NASA C-MAPSS FD001 Benchmark</p>
            </div>
            <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
                <span style="font-size: 13px; color: {theme['text_secondary']};">
                    Signed in as <strong>{current_user['full_name']}</strong>
                </span>
                <span class="status-pill {role_pill_cls}">{current_user['role']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with nav_theme:
    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    theme_btn_label = "☀️ Light Mode" if st.session_state.ui_theme == "dark" else "🌙 Dark Mode"
    if st.button(theme_btn_label, key="nav_theme_toggle", use_container_width=True):
        st.session_state.ui_theme = "light" if st.session_state.ui_theme == "dark" else "dark"
        st.rerun()
with nav_logout:
    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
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


# =============================================================================
# ROLE 1: FIELD TECHNICIAN PORTAL
# =============================================================================
if current_user["role"] == "Field Technician":
    tech_section = st.radio(
        "Technician Navigation",
        [
            "Unit Diagnostic Workstation",
            "Research SOP & Methodology",
            "Inspection Logbook",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="tech_nav",
    )

    if tech_section == "Unit Diagnostic Workstation":
        col_select, col_info = st.columns([2, 3])
        with col_select:
            selected_unit = st.selectbox(
                "Select Simulated Engine Unit:",
                options=list(range(1, 101)),
                index=0,
                format_func=lambda x: f"Simulated Unit #{x:03d}",
            )
        with col_info:
            st.markdown(
                f"""
                <div style="background: {theme['bg_card']}; padding: 12px 16px; border-radius: 8px; border: 1px solid {theme['border']}; font-size: 12px; color: {theme['text_secondary']};">
                    <strong>Active Architecture:</strong> Pinned 14-Sensor LSTM (Seed 42)<br>
                    <strong>Sequence Window:</strong> Final 30 sequential cycles of observed telemetry
                </div>
                """,
                unsafe_allow_html=True,
            )

        unit_rows = fleet_test_df[fleet_test_df["unit_id"] == selected_unit].sort_values("cycle")
        observed_cycles = int(unit_rows["cycle"].max())
        window_raw_df = unit_rows.iloc[-WINDOW_SIZE:][list(VERIFIED_SENSOR_NAMES)]

        scaled_input = ml_scaler.transform(window_raw_df).reshape(1, WINDOW_SIZE, EXPECTED_SENSOR_COUNT)
        pred_rul_raw = float(ml_model.predict(scaled_input, verbose=0)[0, 0])
        predicted_rul = max(0.0, pred_rul_raw)
        actual_benchmark_rul = float(true_ruls[selected_unit - 1])
        error = predicted_rul - actual_benchmark_rul
        nasa_phm_score = calculate_nasa_phm_score(error)

        cat_title, cat_pill, cat_panel, cat_advisory = classify_rul(
            predicted_rul, low_threshold, advisory_threshold
        )

        st.markdown("<br>", unsafe_allow_html=True)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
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
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Actual Benchmark RUL</div>
                    <div class="kpi-value" style="color: {theme['text_secondary']};">{actual_benchmark_rul:.0f}</div>
                    <div class="kpi-subtext">Official RUL_FD001 Label</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            v_color = (
                theme["nom_fg"]
                if abs(error) <= 5.0
                else (theme["adv_fg"] if abs(error) <= 15.0 else theme["low_fg"])
            )
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Prediction Error (d)</div>
                    <div class="kpi-value" style="color: {v_color};">{error:+.1f}</div>
                    <div class="kpi-subtext">{"Late (Conservative Risk)" if error > 0 else "Early (Safe Inspection)"}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Observed Cycles</div>
                    <div class="kpi-value" style="color: {theme['text_primary']};">{observed_cycles}</div>
                    <div class="kpi-subtext">Window: Last 30 Cycles</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="advisory-panel {cat_panel}">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                    <div>
                        <span class="status-pill {cat_pill}">{cat_title}</span>
                        <span style="font-size: 13px; font-weight: 600; color: {theme['text_primary']}; margin-left: 12px;">
                            Estimated Failure Cycle: {int(observed_cycles + predicted_rul)}
                        </span>
                    </div>
                    <div>
                        <span style="font-size: 11px; color: {theme['text_muted']}; text-transform: uppercase;">NASA PHM Penalty:</span>
                        <strong style="font-family: monospace; color: {theme['accent']}; font-size: 13px;">{nasa_phm_score:.2f}</strong>
                    </div>
                </div>
                <p style="margin: 10px 0 0 0; font-size: 13px; color: {theme['text_secondary']};">
                    {cat_advisory}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### 14-Channel Observed Telemetry Matrix (Final Observed Cycle)")
        st.caption("Displays raw sensor readings recorded at the final cycle of the selected engine sequence.")

        latest_readings = window_raw_df.iloc[-1]
        sensor_table_rows = []
        for s_id in VERIFIED_SENSOR_NAMES:
            meta = SENSOR_METADATA.get(s_id, {"name": s_id, "unit": ""})
            val = float(latest_readings[s_id])
            sensor_table_rows.append(
                {
                    "Sensor ID": s_id,
                    "Subsystem / Description": meta["name"],
                    "Observed Value (Raw)": f"{val:.2f} {meta['unit']}",
                }
            )
        st.dataframe(pd.DataFrame(sensor_table_rows), use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander(f"Record Observation Note for Simulated Unit #{selected_unit}"):
            with st.form("tech_note_form"):
                note_text = st.text_area(
                    "Technician Observation Remarks",
                    placeholder="Enter review remarks (5–1,000 characters)...",
                    max_chars=1000,
                )
                submitted_note = st.form_submit_button("Record Note to SQLite", type="primary")
                if submitted_note:
                    try:
                        add_inspection_note(
                            unit_id=selected_unit,
                            observed_cycle=observed_cycles,
                            technician_username=current_user["username"],
                            predicted_rul=round(predicted_rul, 1),
                            actual_rul=round(actual_benchmark_rul, 1),
                            status_label=cat_title,
                            notes=note_text,
                        )
                        st.success(f"Observation for Unit #{selected_unit} (Cycle {observed_cycles}) recorded successfully.")
                    except ValueError as note_err:
                        st.error(str(note_err))

    elif tech_section == "Research SOP & Methodology":
        st.markdown("### Standard Research Operating Procedure & Protocol")
        st.markdown(
            r"""
            #### 1. Dataset & Modeling Protocol
            * **Dataset:** NASA C-MAPSS FD001 benchmark (single operating condition, High-Pressure Compressor degradation mode).
            * **Input Pipeline:** 30-cycle temporal sliding window sequence across 14 selected non-constant sensory channels.
            * **Labeling:** Remaining Useful Life (RUL) with a piecewise linear ceiling cap at 125 cycles.
            * **Normalization:** `MinMaxScaler` fitted solely on training engines (80%) to prevent data contamination.

            #### 2. Project-Defined Research Classification
            * **Low RUL Range ($RUL \le T_{Low}$):** Unit is near its projected functional limit. Prioritize research review.
            * **Advisory Range ($T_{Low} < RUL \le T_{Adv}$):** Progressive degradation observed in sensor trajectory.
            * **Nominal Range ($RUL > T_{Adv}$):** Stable sensory readings with extended estimated lifetime.
            """
        )

    elif tech_section == "Inspection Logbook":
        st.markdown("### Technician Inspection Logbook")
        st.caption(
            "Record and review engineering inspection observations anchored to verified C-MAPSS FD001 test units."
        )

        st.markdown("#### Record Inspection Observation")
        obs_unit_id = st.selectbox(
            "Simulated Engine ID:",
            options=list(range(1, 101)),
            index=0,
            format_func=lambda x: f"Simulated Unit #{x:03d}",
            key="logbook_unit_select",
        )
        obs_rows = fleet_test_df[fleet_test_df["unit_id"] == obs_unit_id].sort_values("cycle")
        obs_cycle = int(obs_rows["cycle"].max())
        obs_window = obs_rows.iloc[-WINDOW_SIZE:][list(VERIFIED_SENSOR_NAMES)]
        obs_scaled = ml_scaler.transform(obs_window).reshape(1, WINDOW_SIZE, EXPECTED_SENSOR_COUNT)
        obs_pred_rul = max(0.0, float(ml_model.predict(obs_scaled, verbose=0)[0, 0]))
        obs_actual_rul = float(true_ruls[obs_unit_id - 1])
        obs_status, _, _, _ = classify_rul(obs_pred_rul, low_threshold, advisory_threshold)

        with st.form("logbook_record_form"):
            meta_c1, meta_c2, meta_c3 = st.columns(3)
            with meta_c1:
                st.text_input("Current Verified Cycle", value=str(obs_cycle), disabled=True)
            with meta_c2:
                st.text_input("Pinned Predicted RUL", value=f"{obs_pred_rul:.1f} cycles", disabled=True)
            with meta_c3:
                st.text_input("Author", value=current_user["username"], disabled=True)

            obs_text = st.text_area(
                "Inspection Observation",
                placeholder="Enter observed degradation indicators, sensor behavior, or research notes (5–1,000 characters)...",
                max_chars=1000,
                height=120,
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
                    st.success(
                        f"Observation saved for Simulated Unit #{obs_unit_id:03d} at Cycle {obs_cycle}."
                    )
                    st.rerun()
                except Exception as save_err:
                    st.error(f"Could not save observation: {save_err}")

        st.markdown("---")
        st.markdown("#### Saved Inspection Observations")
        notes = get_inspection_notes(limit=200)
        if notes:
            notes_df = pd.DataFrame(notes).rename(
                columns={
                    "id": "ID",
                    "unit_id": "Engine ID",
                    "observed_cycle": "Cycle",
                    "technician_username": "Author",
                    "predicted_rul": "Predicted RUL",
                    "actual_rul": "Actual RUL",
                    "status_label": "Range",
                    "notes": "Observation",
                    "created_at": "Timestamp (UTC)",
                }
            )
            st.dataframe(notes_df, use_container_width=True, hide_index=True)
            csv_data = notes_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Inspection Logbook (CSV)",
                data=csv_data,
                file_name="inspection_logbook.csv",
                mime="text/csv",
            )
        else:
            st.info("No inspection observations have been recorded yet. Use the form above to add the first entry.")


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

    mgr_section = st.radio(
        "Fleet Manager Navigation",
        [
            "Fleet Overview & Priority Queue",
            "Benchmark Evaluation",
            "Inspection Logbook",
            "Research Threshold Settings",
            "User Directory & Administration",
            "Security Audit Trail",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="mgr_nav",
    )

    if mgr_section == "Fleet Overview & Priority Queue":
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Total Simulated Units</div>
                    <div class="kpi-value" style="color: {theme['text_primary']};">100</div>
                    <div class="kpi-subtext">C-MAPSS FD001 Test Set</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f2:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 3px solid {theme['low_border']};">
                    <div class="kpi-label" style="color: {theme['low_fg']};">Low RUL Range</div>
                    <div class="kpi-value" style="color: {theme['low_fg']};">{low_count}</div>
                    <div class="kpi-subtext">RUL ≤ {low_threshold:.1f} Cycles</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f3:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 3px solid {theme['adv_border']};">
                    <div class="kpi-label" style="color: {theme['adv_fg']};">Advisory Range</div>
                    <div class="kpi-value" style="color: {theme['adv_fg']};">{advisory_count}</div>
                    <div class="kpi-subtext">{low_threshold:.1f} < RUL ≤ {advisory_threshold:.1f} Cycles</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f4:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 3px solid {theme['nom_border']};">
                    <div class="kpi-label" style="color: {theme['nom_fg']};">Nominal Range</div>
                    <div class="kpi-value" style="color: {theme['nom_fg']};">{nominal_count}</div>
                    <div class="kpi-subtext">RUL > {advisory_threshold:.1f} Cycles</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Simulated Engine Triage Queue (Ranked by Lowest Predicted RUL)")
        st.caption("All 100 test engines ranked dynamically by predicted remaining cycles.")

        def assign_category(row):
            if row["predicted_rul"] <= low_threshold:
                return "Low RUL Range"
            elif row["predicted_rul"] <= advisory_threshold:
                return "Advisory Range"
            else:
                return "Nominal Range"

        queue_df = fleet_summary_df.copy()
        queue_df["Research Category"] = queue_df.apply(assign_category, axis=1)
        queue_df = queue_df.sort_values("predicted_rul", ascending=True).reset_index(drop=True)
        queue_df.index = queue_df.index + 1
        queue_df.index.name = "Triage Rank"

        queue_filter = st.selectbox(
            "Filter Queue by Range:",
            ["All 100 Units", "Low RUL Range Only", "Advisory Range Only", "Nominal Range Only"],
        )
        if queue_filter == "Low RUL Range Only":
            queue_df = queue_df[queue_df["Research Category"] == "Low RUL Range"]
        elif queue_filter == "Advisory Range Only":
            queue_df = queue_df[queue_df["Research Category"] == "Advisory Range"]
        elif queue_filter == "Nominal Range Only":
            queue_df = queue_df[queue_df["Research Category"] == "Nominal Range"]

        st.dataframe(queue_df, use_container_width=True)

    elif mgr_section == "Benchmark Evaluation":
        st.markdown("### Pinned Model Benchmark Verification (C-MAPSS FD001)")
        st.info(
            "Model Metrics Summary: **14.88 ± 0.18 RMSE**, **11.16 ± 0.18 MAE**, and **380.35 ± 13.25 NASA PHM Score** "
            "represent **mean ± sample standard deviation across three independent seed evaluations (Seeds 42, 43, 44)**. "
            "These are NOT ensemble results."
        )

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.metric("Test RMSE", "14.88 ± 0.18", help="Mean ± sample std dev across seeds 42, 43, 44")
        with b2:
            st.metric("Test MAE", "11.16 ± 0.18", help="Mean ± sample std dev across seeds 42, 43, 44")
        with b3:
            st.metric("NASA PHM Score", "380.35 ± 13.25", help="Mean ± sample std dev across seeds 42, 43, 44")
        with b4:
            st.metric("Pipeline Audit", "28 / 28 Passed", delta="Zero Leakage Verified", delta_color="normal")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Controlled Model Ablation Table (Official FD001 Test Set)")

        ablation_table = [
            {"Model Architecture": "14-Sensor LSTM (Active Core)", "Input Dimension": "30 × 14 Sensors", "Test RMSE": "14.88 ± 0.18", "Test MAE": "11.16 ± 0.18", "NASA PHM Score": "380.35 ± 13.25", "Evaluation Type": "Mean over 3 Seeds (42, 43, 44)"},
            {"Model Architecture": "PCA LSTM (10 Components)", "Input Dimension": "30 × 10 PCA", "Test RMSE": "15.48 ± 0.63", "Test MAE": "11.71 ± 0.21", "NASA PHM Score": "494.56 ± 159.96", "Evaluation Type": "Mean over 3 Seeds (42, 43, 44)"},
            {"Model Architecture": "PCA SimpleRNN", "Input Dimension": "30 × 10 PCA", "Test RMSE": "19.13 ± 1.19", "Test MAE": "14.07 ± 1.07", "NASA PHM Score": "988.65 ± 227.45", "Evaluation Type": "Mean over 3 Seeds (42, 43, 44)"},
            {"Model Architecture": "Original 14-Sensor Ridge", "Input Dimension": "14 Sensors (Linear)", "Test RMSE": "21.61", "Test MAE": "17.33", "NASA PHM Score": "1087.16", "Evaluation Type": "Deterministic Single Fit"},
            {"Model Architecture": "PCA Ridge Baseline", "Input Dimension": "10 PCA (Linear)", "Test RMSE": "21.71", "Test MAE": "17.44", "NASA PHM Score": "1079.86", "Evaluation Type": "Deterministic Single Fit"},
        ]
        st.dataframe(pd.DataFrame(ablation_table), use_container_width=True, hide_index=True)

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

    elif mgr_section == "Inspection Logbook":
        st.markdown("### Fleet-Wide Inspection Logbook")
        st.caption(
            "Read-only audit view of inspection observations submitted across all technicians. "
            "Deletion is restricted to Fleet Managers and recorded in the Security Audit Trail."
        )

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
                    "Filter by Simulated Engine ID:",
                    options=unit_options,
                    format_func=lambda x: x if isinstance(x, str) else f"Simulated Unit #{x:03d}",
                    key="mgr_log_unit_filter",
                )
            with f_col2:
                tech_options = ["All Technicians"] + sorted(raw_df["technician_username"].dropna().unique().tolist())
                sel_tech_filter = st.selectbox(
                    "Filter by Author (Technician):",
                    options=tech_options,
                    key="mgr_log_tech_filter",
                )
            with f_col3:
                valid_dates = raw_df["date_only"].dropna()
                if not valid_dates.empty:
                    min_d, max_d = valid_dates.min(), valid_dates.max()
                    date_range = st.date_input(
                        "Filter by Date Range (UTC):",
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

            display_df = filtered_df.drop(columns=["date_only"]).rename(
                columns={
                    "id": "ID",
                    "unit_id": "Engine ID",
                    "observed_cycle": "Cycle",
                    "technician_username": "Author",
                    "predicted_rul": "Predicted RUL",
                    "actual_rul": "Actual RUL",
                    "status_label": "Range",
                    "notes": "Observation",
                    "created_at": "Timestamp (UTC)",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            csv_fleet_notes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Filtered Fleet Observations (CSV)",
                data=csv_fleet_notes,
                file_name="fleet_inspection_logbook.csv",
                mime="text/csv",
            )

            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Manager Administration: Delete Inspection Observation (Audited)"):
                st.caption(
                    "Restricted to authenticated Fleet Managers. Every deletion is atomically logged to the Security Audit Trail."
                )
                if display_df.empty:
                    st.info("No matching observations to delete.")
                else:
                    with st.form("mgr_delete_note_form"):
                        del_note_id = st.selectbox(
                            "Select Observation ID to Delete:",
                            options=display_df["ID"].tolist(),
                            format_func=lambda nid: f"Observation #{nid}",
                        )
                        confirm_note_del = st.checkbox("Confirm permanent deletion of this observation")
                        btn_del_note = st.form_submit_button("Delete Observation", use_container_width=True)
                        if btn_del_note:
                            if not confirm_note_del:
                                st.warning("Please confirm deletion before submitting.")
                            else:
                                try:
                                    delete_inspection_note_by_manager(
                                        note_id=int(del_note_id),
                                        acting_manager_username=current_user["username"],
                                    )
                                    st.success(f"Observation #{del_note_id} deleted and recorded in audit trail.")
                                    st.rerun()
                                except Exception as del_n_err:
                                    st.error(f"Deletion rejected: {del_n_err}")

    elif mgr_section == "Research Threshold Settings":
        st.markdown("### Research Threshold Configuration")
        st.caption("Adjust project-defined research thresholds. Enforces Low Threshold < Advisory Threshold.")

        with st.form("threshold_config_form"):
            new_low = st.slider(
                "Low RUL Range Threshold (Cycles):",
                min_value=5.0,
                max_value=35.0,
                value=float(low_threshold),
                step=1.0,
                help="Units with RUL below this limit are categorized into the Low RUL Range.",
            )
            new_advisory = st.slider(
                "Advisory Range Threshold (Cycles):",
                min_value=30.0,
                max_value=80.0,
                value=float(advisory_threshold),
                step=1.0,
                help="Units within this boundary are categorized into the Advisory Range.",
            )
            save_thresh_btn = st.form_submit_button("Update Project Thresholds", type="primary")

            if save_thresh_btn:
                if new_low >= new_advisory:
                    st.error("Validation Error: Low threshold must be strictly less than Advisory threshold.")
                else:
                    set_thresholds(new_low, new_advisory)
                    st.success(f"Thresholds updated: Low = {new_low} cycles | Advisory = {new_advisory} cycles.")
                    st.rerun()

    elif mgr_section == "User Directory & Administration":
        st.markdown("### User Directory & Role Administration")
        st.caption(
            "Manage user access levels. Enforces server-side manager verification, atomic audit logging, "
            "and protection against self-demotion, self-deletion, and loss of the last Fleet Manager."
        )

        all_users = list_all_users()
        if all_users:
            users_display = pd.DataFrame(all_users)[["id", "username", "full_name", "role", "created_at", "last_login"]]
            st.dataframe(users_display, use_container_width=True, hide_index=True)

        st.markdown("---")
        col_create_mgr, col_elevate, col_delete = st.columns(3)

        with col_create_mgr:
            st.markdown("#### Create New Fleet Manager")
            with st.form("admin_create_manager_form"):
                nm_fullname = st.text_input("Full Name", placeholder="e.g. Lead Researcher")
                nm_username = st.text_input("Username", placeholder="Choose manager username")
                nm_password = st.text_input("Password", type="password", placeholder="Minimum 12 characters")
                nm_password_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                render_password_policy_notice()
                btn_create_mgr = st.form_submit_button(
                    "Create Fleet Manager Account", type="primary", use_container_width=True
                )

                if btn_create_mgr:
                    pw_errors = format_password_errors(nm_password, nm_password_confirm)
                    if not nm_fullname.strip() or not nm_username.strip() or not nm_password:
                        st.error("All fields are required.")
                    elif pw_errors:
                        for err in pw_errors:
                            st.error(err)
                    else:
                        try:
                            create_fleet_manager_by_admin(
                                username=nm_username,
                                password=nm_password,
                                full_name=nm_fullname,
                                acting_manager_username=current_user["username"],
                            )
                            st.success(f"Fleet Manager '{nm_username.lower().strip()}' created successfully.")
                            st.rerun()
                        except Exception as cm_err:
                            st.error(f"Creation Rejected: {cm_err}")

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
                        st.error(f"Action Rejected: {err}")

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
                            st.success(f"Account '{delete_target}' has been deleted.")
                            st.rerun()
                        except Exception as del_err:
                            st.error(f"Action Rejected: {del_err}")

        st.markdown("---")
        st.markdown("#### Migration Status & Account Recovery")
        migration_code = get_migration_status()
        st.info(f"Recorded Migration Status in Database: **{migration_code}**")

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT total_records, imported_count, skipped_count, details_json FROM migration_log ORDER BY id DESC LIMIT 1"
        )
        log_row = cursor.fetchone()
        conn.close()

        if log_row:
            st.markdown(
                f"- **Total JSON Records:** {log_row['total_records']}  \n"
                f"- **Imported Accounts:** {log_row['imported_count']}  \n"
                f"- **Skipped Accounts:** {log_row['skipped_count']}"
            )
            try:
                details = json.loads(log_row["details_json"])
                skipped_items = details.get("skipped", [])
                if skipped_items:
                    st.markdown("##### Skipped Accounts Details (Passwords Redacted)")
                    st.dataframe(pd.DataFrame(skipped_items), use_container_width=True)

                    st.markdown("##### Manual Account Recovery")
                    st.caption("To recover a skipped account, the Fleet Manager must assign a fresh strong password.")
                    with st.form("recovery_form"):
                        rec_user = st.text_input("Username to Recover", placeholder="Enter skipped username")
                        rec_name = st.text_input("Full Name", placeholder="Enter full name")
                        rec_role = st.selectbox("Assign Role", ["Field Technician", "Fleet Manager"])
                        rec_pass = st.text_input("Set New Password", type="password", placeholder="Minimum 12 characters")
                        rec_pass_confirm = st.text_input("Confirm New Password", type="password", placeholder="Re-enter password")
                        render_password_policy_notice()
                        btn_rec = st.form_submit_button("Import Recovered Account", type="primary")

                        if btn_rec:
                            pw_errors = format_password_errors(rec_pass, rec_pass_confirm)
                            if not rec_user.strip() or not rec_pass:
                                st.error("Username and password are required.")
                            elif pw_errors:
                                for err in pw_errors:
                                    st.error(err)
                            else:
                                try:
                                    if rec_role == "Fleet Manager":
                                        create_fleet_manager_by_admin(
                                            username=rec_user,
                                            password=rec_pass,
                                            full_name=rec_name or rec_user,
                                            acting_manager_username=current_user["username"],
                                        )
                                    else:
                                        p_h, s_h = hash_password(rec_pass)
                                        create_technician_account(rec_user, p_h, s_h, rec_name or rec_user)
                                    st.success(f"Account '{rec_user}' successfully recovered into database.")
                                    st.rerun()
                                except Exception as rec_err:
                                    st.error(f"Recovery failed: {rec_err}")
                else:
                    st.success("All legacy accounts were imported cleanly with zero skips.")
            except Exception:
                pass

    elif mgr_section == "Security Audit Trail":
        st.markdown("### Security Audit Trail")
        st.caption(
            "Immutable administrative event log (role elevations, Fleet Manager creations, account deletions, "
            "and inspection observation deletions). Password hashes, salts, and secrets are never recorded."
        )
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
            st.info("No administrative audit events have been recorded yet.")

else:
    st.error("Access Denied: Unrecognized user role. Please sign out and contact a Fleet Manager.")
    st.stop()
