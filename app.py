import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="FraudShield AI | Fraud Detection Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "fraud_model.pkl"
ENCODERS_PATH = "label_encoders.pkl"

FEATURE_ORDER = [
    "policy_state", "policy_deductable", "policy_annual_premium",
    "insured_age", "insured_sex", "insured_education_level",
    "incident_type", "collision_type", "incident_severity",
    "authorities_contacted", "incident_state", "incident_hour_of_the_day",
    "number_of_vehicles_involved", "bodily_injuries", "witnesses",
    "police_report_available", "claim_amount", "total_claim_amount",
]

_ICON_PATHS = {
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/>'
                '<path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/>',
    "shield_check": '<path d="M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-4z"/><path d="M9 12l2 2 4-4"/>',
    "file_text": '<path d="M6 2h8l6 6v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2z"/><path d="M14 2v6h6"/>'
                 '<path d="M8 13h8M8 17h8M8 9h4"/>',
    "alert_triangle": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
                      '<path d="M12 9v4M12 17h.01"/>',
    "receipt": '<path d="M4 2h16v20l-3-2-3 2-3-2-3 2-3-2-1 2z"/><path d="M8 7h8M8 11h8M8 15h5"/>',
    "shield_search": '<path d="M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-4z"/>'
                     '<circle cx="10.3" cy="11.3" r="2.2"/><path d="M12 13L14.2 15.2"/>',
    "clipboard_check": '<rect x="5" y="4" width="14" height="17" rx="2"/>'
                       '<path d="M9 3h6a1 1 0 0 1 1 1v2H8V4a1 1 0 0 1 1-1z"/><path d="M9 13l2 2 4-4"/>',
    "layout": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M9 21V9"/>',
    "alert_octagon": '<path d="M7.86 2h8.28L22 7.86v8.28L16.14 22H7.86L2 16.14V7.86L7.86 2z"/>'
                     '<path d="M12 8v5M12 16h.01"/>',
    "check_circle": '<circle cx="12" cy="12" r="10"/><path d="M8 12l3 3 5-6"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
    "sparkles": '<path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5L12 3z"/>'
               '<path d="M19 15l.7 2.1L22 18l-2.3.9L19 15z"/>',
    "sun": '<circle cx="12" cy="12" r="4.2"/><path d="M12 2v2.4M12 19.6V22M4.2 4.2l1.7 1.7M18.1 18.1l1.7 1.7M2 12h2.4M19.6 12H22M4.2 19.8l1.7-1.7M18.1 5.9l1.7-1.7"/>',
    "moon": '<path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5z"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7v5l3.5 2"/>',
    "trending_up": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 6h6v6"/>',
    "trash": '<path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>'
             '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3"/>'
              '<path d="M1 14h6M9 8h6M17 16h6"/>',
    "inbox": '<path d="M22 12h-6l-2 3h-4l-2-3H2"/>'
             '<path d="M5.45 5.11L2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
}


def icon_svg(name, size=18, color="currentColor", stroke_width=2):
    """Renders an inline SVG icon. `color` is applied via a style attribute
    (rather than the stroke attribute) so CSS var() values such as
    'var(--accent)' resolve correctly and stay in sync with the active
    light/dark theme."""
    inner = _ICON_PATHS.get(name, "")
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round" style="display:block;stroke:{color};">{inner}</svg>'
    )


# --------------------------------------------------------------------------
# NAVIGATION CONFIG
# --------------------------------------------------------------------------
NAV_ITEMS = [
    {"key": "dashboard", "label": "Dashboard", "icon": "layout", "material": "dashboard"},
    {"key": "history", "label": "Claims History", "icon": "database", "material": "history"},
    {"key": "analytics", "label": "Analytics", "icon": "target", "material": "insights"},
    {"key": "settings", "label": "Settings", "icon": "settings", "material": "settings"},
]


def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');
        @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap');

        span[data-testid="stIconMaterial"] {
            font-family: 'Material Symbols Rounded' !important;
            font-weight: normal !important;
            font-style: normal !important;
            -webkit-font-feature-settings: 'liga';
            font-feature-settings: 'liga';
        }

        html, body, [class*="css"], .stApp, * {
            font-family: 'Poppins', sans-serif !important;
        }

        /* ==========================================================
           THEME VARIABLES
           Light theme is the default (:root). A prefers-color-scheme
           media query supplies the dark values automatically. The
           .fs-force-light / .fs-force-dark classes (toggled by the
           sun/moon button, see render_theme_toggle_controller) sit
           *after* the media query in source order, so an explicit
           user choice always wins over the system default.
           ========================================================== */
        :root {
            --bg-app: #F5F7FA;
            --text-primary: #1E293B;
            --text-title: #1E3A5F;
            --text-muted: #64748B;
            --text-faint: #94A3B8;

            --bg-card: #FFFFFF;
            --border-card: #E7EBF1;
            --card-shadow: rgba(30, 58, 95, 0.06);
            --card-shadow-hover: rgba(30, 58, 95, 0.10);
            --bg-card-alt: #EEF2F7;
            --border-card-alt: #E2E7EF;

            --bg-navbar: #FFFFFF;
            --border-navbar: #E7EBF1;
            --navbar-shadow: rgba(30, 58, 95, 0.07);

            --panel-header-bg: #E4E9F1;
            --panel-header-border: #D9E0EA;

            --accent-1: #1E3A5F;
            --accent-2: #2E5484;
            --accent-1-hover: #234875;
            --accent-2-hover: #2E5A8F;
            --accent-solid: #1E3A5F;
            --accent-text: #1E3A5F;
            --accent-shadow: rgba(30, 58, 95, 0.28);
            --accent-shadow-hover: rgba(30, 58, 95, 0.38);
            --accent-focus-shadow: rgba(30, 58, 95, 0.15);

            --input-bg: #FBFCFE;
            --input-border: #DCE3EC;
            --label-color: #45516A;

            --slider-track: #E2E6EC;

            --result-high-bg: #FDECEC;
            --result-high-border: #F6C6C6;
            --result-low-bg: #E9F8EF;
            --result-low-border: #BEE8CE;
            --result-title-high: #C0392B;
            --result-title-low: #1E8449;
            --result-desc: #5A6472;

            --progress-track: #EAECEF;

            --reason-high-bg: #FDECEC;
            --reason-high-color: #7A2E24;
            --reason-dot-high: #E74C3C;
            --reason-low-bg: #EAF9F0;
            --reason-low-color: #235C3E;
            --reason-dot-low: #2ECC71;

            --reco-high-bg: #FEF6E7;
            --reco-high-border: #F5DFAE;
            --reco-high-color: #7A5B1E;
            --reco-low-bg: #EAF6EE;
            --reco-low-border: #C6E9D2;
            --reco-low-color: #235C3E;

            --sidebar-bg: #F7F9FC;
            --sidebar-border: #E7EBF1;
            --brand-subtitle: #8A96A8;
            --nav-label-color: #A7B1C0;
            --nav-color: #4B5768;
            --nav-hover-bg: #EEF2F8;
            --nav-hover-color: #1E3A5F;
            --nav-icon-color: #8A96A8;
            --nav-active-bg: #E7EEF9;
            --nav-active-color: #1E3A5F;
            --nav-active-border: #D6E1F2;

            --badge-bg: #E7EEF9;
            --badge-border: #D6E1F2;
            --badge-color: #1E3A5F;
            --footer-ai-color: #8A96A8;
            --footer-color: #9AA5B5;
            --footer-border: #E4E9F0;

            --table-header-bg: #EEF2F7;
            --table-border: #E7EBF1;
            --table-row-hover: #F5F8FC;

            --bar-track: #E2E6EC;
            --empty-icon-color: #C3CBD8;

            --toggle-bg: #FFFFFF;
            --toggle-shadow: rgba(15, 23, 42, 0.18);
        }

        @media (prefers-color-scheme: dark) {
            :root {
                --bg-app: #0B1220;
                --text-primary: #E7ECF5;
                --text-title: #EDF1F8;
                --text-muted: #8A96AC;
                --text-faint: #6B7488;

                --bg-card: #131A2B;
                --border-card: #232C40;
                --card-shadow: rgba(0, 0, 0, 0.30);
                --card-shadow-hover: rgba(0, 0, 0, 0.45);
                --bg-card-alt: #161F33;
                --border-card-alt: #263049;

                --bg-navbar: #131A2B;
                --border-navbar: #232C40;
                --navbar-shadow: rgba(0, 0, 0, 0.35);

                --panel-header-bg: #1B2438;
                --panel-header-border: #263049;

                --accent-1: #2C5AA0;
                --accent-2: #4677B8;
                --accent-1-hover: #3B6FB0;
                --accent-2-hover: #4C86D6;
                --accent-solid: #2C5AA0;
                --accent-text: #6FA8F5;
                --accent-shadow: rgba(44, 90, 160, 0.35);
                --accent-shadow-hover: rgba(44, 90, 160, 0.45);
                --accent-focus-shadow: rgba(76, 134, 214, 0.25);

                --input-bg: #0F1626;
                --input-border: #2A3550;
                --label-color: #A9B4C7;

                --slider-track: #232C40;

                --result-high-bg: #2B1620;
                --result-high-border: #5C2733;
                --result-low-bg: #102A1F;
                --result-low-border: #1E5138;
                --result-title-high: #FF6B6B;
                --result-title-low: #4ADE80;
                --result-desc: #A9B4C7;

                --progress-track: #1B2333;

                --reason-high-bg: #2B1620;
                --reason-high-color: #FCA5A5;
                --reason-dot-high: #F87171;
                --reason-low-bg: #102A1F;
                --reason-low-color: #86EFAC;
                --reason-dot-low: #34D399;

                --reco-high-bg: #2E2410;
                --reco-high-border: #4A3A17;
                --reco-high-color: #F3C969;
                --reco-low-bg: #102A1F;
                --reco-low-border: #1E5138;
                --reco-low-color: #86EFAC;

                --sidebar-bg: #0E1524;
                --sidebar-border: #202A40;
                --brand-subtitle: #6B7488;
                --nav-label-color: #5B6478;
                --nav-color: #AEB8CB;
                --nav-hover-bg: #18213A;
                --nav-hover-color: #EDF1F8;
                --nav-icon-color: #8A96AC;
                --nav-active-bg: #182642;
                --nav-active-color: #6FA8F5;
                --nav-active-border: #2C3C5C;

                --badge-bg: #182642;
                --badge-border: #2C3C5C;
                --badge-color: #6FA8F5;
                --footer-ai-color: #6B7488;
                --footer-color: #5B6478;
                --footer-border: #202A40;

                --table-header-bg: #1B2438;
                --table-border: #263049;
                --table-row-hover: #182036;

                --bar-track: #1F2A40;
                --empty-icon-color: #37455F;

                --toggle-bg: #131A2B;
                --toggle-shadow: rgba(0, 0, 0, 0.5);
            }
        }

        /* Explicit user override — takes precedence over the media query
           because it's declared later in the stylesheet at equal
           specificity (:root vs :root, both plain selectors). */
        :root.fs-force-light {
            --bg-app: #F5F7FA; --text-primary: #1E293B; --text-title: #1E3A5F;
            --text-muted: #64748B; --text-faint: #94A3B8; --bg-card: #FFFFFF;
            --border-card: #E7EBF1; --card-shadow: rgba(30, 58, 95, 0.06);
            --card-shadow-hover: rgba(30, 58, 95, 0.10); --bg-card-alt: #EEF2F7;
            --border-card-alt: #E2E7EF; --bg-navbar: #FFFFFF; --border-navbar: #E7EBF1;
            --navbar-shadow: rgba(30, 58, 95, 0.07); --panel-header-bg: #E4E9F1;
            --panel-header-border: #D9E0EA; --accent-1: #1E3A5F; --accent-2: #2E5484;
            --accent-1-hover: #234875; --accent-2-hover: #2E5A8F; --accent-solid: #1E3A5F;
            --accent-text: #1E3A5F; --accent-shadow: rgba(30, 58, 95, 0.28);
            --accent-shadow-hover: rgba(30, 58, 95, 0.38); --accent-focus-shadow: rgba(30, 58, 95, 0.15);
            --input-bg: #FBFCFE; --input-border: #DCE3EC; --label-color: #45516A;
            --slider-track: #E2E6EC; --result-high-bg: #FDECEC; --result-high-border: #F6C6C6;
            --result-low-bg: #E9F8EF; --result-low-border: #BEE8CE; --result-title-high: #C0392B;
            --result-title-low: #1E8449; --result-desc: #5A6472; --progress-track: #EAECEF;
            --reason-high-bg: #FDECEC; --reason-high-color: #7A2E24; --reason-dot-high: #E74C3C;
            --reason-low-bg: #EAF9F0; --reason-low-color: #235C3E; --reason-dot-low: #2ECC71;
            --reco-high-bg: #FEF6E7; --reco-high-border: #F5DFAE; --reco-high-color: #7A5B1E;
            --reco-low-bg: #EAF6EE; --reco-low-border: #C6E9D2; --reco-low-color: #235C3E;
            --sidebar-bg: #F7F9FC; --sidebar-border: #E7EBF1; --brand-subtitle: #8A96A8;
            --nav-label-color: #A7B1C0; --nav-color: #4B5768; --nav-hover-bg: #EEF2F8;
            --nav-hover-color: #1E3A5F; --nav-icon-color: #8A96A8; --nav-active-bg: #E7EEF9;
            --nav-active-color: #1E3A5F; --nav-active-border: #D6E1F2; --badge-bg: #E7EEF9;
            --badge-border: #D6E1F2; --badge-color: #1E3A5F; --footer-ai-color: #8A96A8;
            --footer-color: #9AA5B5; --footer-border: #E4E9F0; --table-header-bg: #EEF2F7;
            --table-border: #E7EBF1; --table-row-hover: #F5F8FC; --bar-track: #E2E6EC;
            --empty-icon-color: #C3CBD8; --toggle-bg: #FFFFFF; --toggle-shadow: rgba(15, 23, 42, 0.18);
        }
        :root.fs-force-dark {
            --bg-app: #0B1220; --text-primary: #E7ECF5; --text-title: #EDF1F8;
            --text-muted: #8A96AC; --text-faint: #6B7488; --bg-card: #131A2B;
            --border-card: #232C40; --card-shadow: rgba(0, 0, 0, 0.30);
            --card-shadow-hover: rgba(0, 0, 0, 0.45); --bg-card-alt: #161F33;
            --border-card-alt: #263049; --bg-navbar: #131A2B; --border-navbar: #232C40;
            --navbar-shadow: rgba(0, 0, 0, 0.35); --panel-header-bg: #1B2438;
            --panel-header-border: #263049; --accent-1: #2C5AA0; --accent-2: #4677B8;
            --accent-1-hover: #3B6FB0; --accent-2-hover: #4C86D6; --accent-solid: #2C5AA0;
            --accent-text: #6FA8F5; --accent-shadow: rgba(44, 90, 160, 0.35);
            --accent-shadow-hover: rgba(44, 90, 160, 0.45); --accent-focus-shadow: rgba(76, 134, 214, 0.25);
            --input-bg: #0F1626; --input-border: #2A3550; --label-color: #A9B4C7;
            --slider-track: #232C40; --result-high-bg: #2B1620; --result-high-border: #5C2733;
            --result-low-bg: #102A1F; --result-low-border: #1E5138; --result-title-high: #FF6B6B;
            --result-title-low: #4ADE80; --result-desc: #A9B4C7; --progress-track: #1B2333;
            --reason-high-bg: #2B1620; --reason-high-color: #FCA5A5; --reason-dot-high: #F87171;
            --reason-low-bg: #102A1F; --reason-low-color: #86EFAC; --reason-dot-low: #34D399;
            --reco-high-bg: #2E2410; --reco-high-border: #4A3A17; --reco-high-color: #F3C969;
            --reco-low-bg: #102A1F; --reco-low-border: #1E5138; --reco-low-color: #86EFAC;
            --sidebar-bg: #0E1524; --sidebar-border: #202A40; --brand-subtitle: #6B7488;
            --nav-label-color: #5B6478; --nav-color: #AEB8CB; --nav-hover-bg: #18213A;
            --nav-hover-color: #EDF1F8; --nav-icon-color: #8A96AC; --nav-active-bg: #182642;
            --nav-active-color: #6FA8F5; --nav-active-border: #2C3C5C; --badge-bg: #182642;
            --badge-border: #2C3C5C; --badge-color: #6FA8F5; --footer-ai-color: #6B7488;
            --footer-color: #5B6478; --footer-border: #202A40; --table-header-bg: #1B2438;
            --table-border: #263049; --table-row-hover: #182036; --bar-track: #1F2A40;
            --empty-icon-color: #37455F; --toggle-bg: #131A2B; --toggle-shadow: rgba(0, 0, 0, 0.5);
        }

        .stApp {
            background-color: var(--bg-app);
            color: var(--text-primary);
        }
        p, span, div, label, h1, h2, h3, h4, h5, h6 {
            color: var(--text-primary);
        }

        html, body, .stApp, .main, section.main, [data-testid="stAppViewContainer"],
        [data-testid="stMain"], .block-container {
            scrollbar-width: none !important;
            -ms-overflow-style: none !important;
        }
        html::-webkit-scrollbar, body::-webkit-scrollbar, .stApp::-webkit-scrollbar,
        .main::-webkit-scrollbar, section.main::-webkit-scrollbar,
        [data-testid="stAppViewContainer"]::-webkit-scrollbar,
        [data-testid="stMain"]::-webkit-scrollbar, .block-container::-webkit-scrollbar {
            width: 0px;
            height: 0px;
            display: none;
        }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {background: transparent;}
        div[data-testid="stToolbar"] {visibility: hidden;}
        div[data-testid="stDecoration"] {visibility: hidden;}

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1300px;
        }

        .fs-navbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            background: var(--bg-navbar);
            border: 1px solid var(--border-navbar);
            border-radius: 16px;
            box-shadow: 0 4px 18px var(--navbar-shadow);
            padding: 14px 24px;
            margin-bottom: 28px;
        }
        .fs-navbar-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .fs-navbar-icon {
            width: 44px;
            height: 44px;
            min-width: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, var(--accent-1) 0%, var(--accent-2) 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            box-shadow: 0 6px 14px var(--accent-shadow);
        }
        .fs-navbar-title {
            font-size: 21px;
            font-weight: 700;
            color: var(--text-title);
            margin: 0;
            line-height: 1.2;
        }
        .fs-navbar-subtitle {
            font-size: 10px;
            font-weight: 400;
            color: var(--text-muted);
            margin: 2px 0 0 0;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 18px !important;
            border: 1px solid var(--border-card) !important;
            box-shadow: 0 4px 18px var(--card-shadow) !important;
            background-color: var(--bg-card) !important;
            padding: 6px 6px !important;
            transition: box-shadow 0.25s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 8px 24px var(--card-shadow-hover) !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"].st-key-policy-card,
        div[data-testid="stVerticalBlockBorderWrapper"].st-key-incident-card,
        div[data-testid="stVerticalBlockBorderWrapper"].st-key-claim-card {
            background-color: var(--bg-card-alt) !important;
            border: 1px solid var(--border-card-alt) !important;
        }

        .card-pad {
            padding: 18px 22px 22px 22px;
        }

        .panel-header {
            display: flex;
            align-items: center;
            gap: 12px;
            background: var(--panel-header-bg);
            margin: -6px -6px 20px -6px;
            padding: 16px 22px;
            border-radius: 16px 16px 0 0;
            border-bottom: 1px solid var(--panel-header-border);
        }
        .panel-header-icon {
            width: 38px;
            height: 38px;
            min-width: 38px;
            border-radius: 10px;
            background: var(--accent-solid);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .panel-header-title {
            font-size: 17px;
            font-weight: 700;
            color: var(--text-title);
            margin: 0;
            line-height: 1.2;
        }
        .panel-header-sub {
            font-size: 12.5px;
            color: var(--text-muted);
            margin: 2px 0 0 0;
        }

        .section-title {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 17px;
            font-weight: 700;
            color: var(--text-title);
            margin-bottom: 4px;
        }
        .section-sub {
            font-size: 12.5px;
            color: var(--text-faint);
            margin: 0 0 18px 14px;
        }

        .kpi-label {
            font-size: 12.5px;
            color: var(--text-muted);
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-bottom: 2px;
        }
        .kpi-value {
            font-size: 22px;
            font-weight: 700;
            color: var(--text-title);
            margin: 0;
        }
        .kpi-sub {
            font-size: 12px;
            color: var(--text-faint);
            margin-top: 2px;
        }
        .kpi-icon {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            margin-bottom: 10px;
        }

        div[data-baseweb="select"] > div,
        .stNumberInput input,
        .stTextInput input {
            border-radius: 10px !important;
            border: 1px solid var(--input-border) !important;
            background-color: var(--input-bg) !important;
            color: var(--text-primary) !important;
            min-height: 42px !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-baseweb="select"] > div:focus-within,
        .stNumberInput input:focus,
        .stTextInput input:focus {
            border-color: var(--accent-solid) !important;
            box-shadow: 0 0 0 3px var(--accent-focus-shadow) !important;
        }
        div[data-baseweb="select"] span, div[data-baseweb="select"] div {
            color: var(--text-primary) !important;
        }
        div[data-baseweb="popover"] li {
            background-color: var(--bg-card) !important;
            color: var(--text-primary) !important;
        }
        div[data-baseweb="popover"] li:hover {
            background-color: var(--nav-hover-bg) !important;
        }
        label {
            font-size: 13px !important;
            font-weight: 500 !important;
            color: var(--label-color) !important;
            margin-bottom: 6px !important;
        }
        div[data-testid="stWidgetLabel"] {
            margin-bottom: 4px !important;
        }
        div[data-testid="stWidgetLabel"] p {
            color: var(--label-color) !important;
        }
        .stSlider {
            padding-top: 10px;
        }

        div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {
            background-color: var(--accent-solid) !important;
        }
        div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div:first-child {
            background: var(--slider-track) !important;
        }
        div[data-testid="stSlider"] div[role="slider"] {
            background-color: var(--accent-solid) !important;
            border: 2px solid var(--accent-solid) !important;
            box-shadow: 0 0 0 4px var(--accent-focus-shadow) !important;
        }
        div[data-testid="stSlider"] div[role="slider"]:focus,
        div[data-testid="stSlider"] div[role="slider"]:hover {
            box-shadow: 0 0 0 6px var(--accent-focus-shadow) !important;
        }
        div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
        div[data-testid="stSlider"] div[data-testid="stTickBarMax"] {
            color: var(--text-faint) !important;
        }
        div[data-testid="stSlider"] [data-baseweb="tooltip"],
        div[data-testid="stSlider"] [data-baseweb="tooltip"] div {
            background-color: var(--accent-solid) !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stThumbValue"] {
            color: var(--accent-text) !important;
            font-weight: 600 !important;
        }

        /* Toggle switches (used on the Settings page) */
        div[data-testid="stToggle"] label div[data-testid="stWidgetLabel"] p {
            color: var(--text-primary) !important;
            font-weight: 500 !important;
        }
        div[data-testid="stToggle"] div[role="switch"][aria-checked="true"] {
            background-color: var(--accent-solid) !important;
        }

        /* ==========================================================
           BUTTONS
           Streamlit's native BaseButton renders the label text inside
           its own inner <div>/<p> (stMarkdownContainer) which carries
           an inline, theme-based color set BY STREAMLIT ITSELF. Inline
           styles beat plain CSS rules regardless of selector, so every
           color-related property below needs !important or the label
           text silently falls back to Streamlit's own theme color
           (this was why buttons looked "stuck" on the dark palette
           even in light mode).
           ========================================================== */

        /* Primary CTA buttons (e.g. Predict Fraud, Clear All Session Data) */
        div.stButton > button {
            background: linear-gradient(135deg, var(--accent-1) 0%, var(--accent-1-hover) 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px;
            padding: 14px 0;
            font-size: 16px;
            font-weight: 600;
            letter-spacing: 0.3px;
            width: 100%;
            box-shadow: 0 6px 18px var(--accent-shadow);
            transition: all 0.2s ease-in-out;
        }
        div.stButton > button p,
        div.stButton > button div,
        div.stButton > button span {
            color: #FFFFFF !important;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px var(--accent-shadow-hover);
            background: linear-gradient(135deg, var(--accent-1-hover) 0%, var(--accent-2-hover) 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
        }
        div.stButton > button:active,
        div.stButton > button:focus,
        div.stButton > button:focus:not(:active) {
            transform: translateY(0px);
            color: #FFFFFF !important;
            box-shadow: 0 6px 18px var(--accent-shadow) !important;
        }

        /* Secondary / outline buttons (e.g. Clear History) */
        div.stButton.fs-btn-secondary > button,
        div[data-testid="stButton"].fs-secondary > button,
        div.st-key-clear_history_wrap > div[data-testid="stButton"] > button {
            background: transparent !important;
            color: var(--result-title-high) !important;
            border: 1px solid var(--result-high-border) !important;
            box-shadow: none !important;
        }
        div.stButton.fs-btn-secondary > button p,
        div[data-testid="stButton"].fs-secondary > button p,
        div.st-key-clear_history_wrap > div[data-testid="stButton"] > button p,
        div.st-key-clear_history_wrap > div[data-testid="stButton"] > button div,
        div.st-key-clear_history_wrap > div[data-testid="stButton"] > button span {
            color: var(--result-title-high) !important;
        }
        div.st-key-clear_history_wrap > div[data-testid="stButton"] > button:hover {
            background: var(--result-high-bg) !important;
            border-color: var(--result-title-high) !important;
        }

        .result-card {
            border-radius: 16px;
            padding: 22px 24px;
            display: flex;
            gap: 16px;
            align-items: flex-start;
            margin-bottom: 18px;
        }
        .result-card.high {
            background: var(--result-high-bg);
            border: 1px solid var(--result-high-border);
        }
        .result-card.low {
            background: var(--result-low-bg);
            border: 1px solid var(--result-low-border);
        }
        .result-icon {
            width: 40px;
            height: 40px;
            min-width: 40px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
        }
        .result-title.high { color: var(--result-title-high); font-size: 19px; font-weight: 700; margin: 0; }
        .result-title.low { color: var(--result-title-low); font-size: 19px; font-weight: 700; margin: 0; }
        .result-desc { color: var(--result-desc); font-size: 13.5px; margin-top: 4px; }

        .conf-label {
            font-size: 13px;
            font-weight: 600;
            color: var(--label-color);
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .conf-value.high { color: var(--result-title-high); font-size: 26px; font-weight: 700; }
        .conf-value.low { color: var(--result-title-low); font-size: 26px; font-weight: 700; }

        .progress-track {
            width: 100%;
            height: 10px;
            border-radius: 8px;
            background: var(--progress-track);
            overflow: hidden;
            margin-top: 6px;
        }
        .progress-fill.high {
            height: 100%;
            border-radius: 8px;
            background: linear-gradient(90deg, #F87171, #C0392B);
        }
        .progress-fill.low {
            height: 100%;
            border-radius: 8px;
            background: linear-gradient(90deg, #34D399, #1E8449);
        }

        .reason-item {
            padding: 10px 14px;
            border-radius: 10px;
            font-size: 13.5px;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .reason-item.high { background: var(--reason-high-bg); color: var(--reason-high-color); }
        .reason-item.low { background: var(--reason-low-bg); color: var(--reason-low-color); }
        .reason-dot.high { color: var(--reason-dot-high); display:flex; }
        .reason-dot.low { color: var(--reason-dot-low); display:flex; }

        .reco-box {
            border-radius: 10px;
            padding: 14px 16px;
            font-size: 13.5px;
            display: flex;
            gap: 10px;
            align-items: flex-start;
        }
        .reco-box.high { background: var(--reco-high-bg); color: var(--reco-high-color); border: 1px solid var(--reco-high-border); }
        .reco-box.low { background: var(--reco-low-bg); color: var(--reco-low-color); border: 1px solid var(--reco-low-border); }

        /* Data table used on the Claims History page */
        .fs-table-wrap {
            overflow-x: auto;
            border-radius: 12px;
            border: 1px solid var(--table-border);
        }
        table.fs-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }
        table.fs-table th {
            background: var(--table-header-bg);
            color: var(--text-muted);
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.4px;
            font-weight: 600;
            text-align: left;
            padding: 10px 14px;
            white-space: nowrap;
            border-bottom: 1px solid var(--table-border);
        }
        table.fs-table td {
            padding: 10px 14px;
            border-bottom: 1px solid var(--table-border);
            color: var(--text-primary);
            white-space: nowrap;
        }
        table.fs-table tr:last-child td { border-bottom: none; }
        table.fs-table tbody tr:hover td { background: var(--table-row-hover); }
        .fs-pill {
            display: inline-flex;
            align-items: center;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 600;
        }
        .fs-pill.high { background: var(--reason-high-bg); color: var(--reason-dot-high); }
        .fs-pill.low { background: var(--reason-low-bg); color: var(--reason-dot-low); }

        /* Horizontal bar rows used on the Analytics page */
        .fs-bar-row {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 14px;
        }
        .fs-bar-row-label {
            width: 150px;
            min-width: 110px;
            font-size: 13px;
            font-weight: 500;
            color: var(--text-primary);
            flex-shrink: 0;
        }
        .fs-bar-track {
            flex: 1;
            height: 12px;
            border-radius: 8px;
            background: var(--bar-track);
            overflow: hidden;
        }
        .fs-bar-fill {
            height: 100%;
            border-radius: 8px;
        }
        .fs-bar-value {
            width: 46px;
            text-align: right;
            font-size: 12.5px;
            font-weight: 600;
            color: var(--text-muted);
            flex-shrink: 0;
        }

        .fs-empty-state {
            text-align: center;
            padding: 56px 20px;
        }
        .fs-empty-state p.fs-empty-title {
            color: var(--text-title);
            font-size: 15.5px;
            font-weight: 600;
            margin: 14px 0 4px 0;
        }
        .fs-empty-state p.fs-empty-sub {
            color: var(--text-faint);
            font-size: 13px;
            margin: 0;
        }

        /* ==========================================================
           SIDEBAR — premium redesign (ChatGPT / Notion / Linear style)
           Desktop: sidebar is a normal, always-visible column, no toggle.
           The sidebar is now a full-height flex column so the footer
           row (version badge + "smart prediction system") can be
           pinned to the very bottom via margin-top:auto, instead of
           trailing right under the last nav button.
           Mobile:  sidebar becomes a slide-in drawer controlled ENTIRELY
                    by our own custom hamburger button + backdrop (JS
                    below), not Streamlit's native collapse control —
                    that native control is hidden completely everywhere.
           ========================================================== */

        section[data-testid="stSidebar"] {
            width: 272px !important;
            min-width: 272px !important;
            max-width: 272px !important;
            background: var(--sidebar-bg) !important;
            border-right: 1px solid var(--sidebar-border);
        }
        div[data-testid="stSidebarResizer"] { display: none !important; }

        div[data-testid="stSidebarHeader"] button,
        div[data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        div[data-testid="stSidebarHeader"] {
            padding: 6px 10px 0 10px !important;
            min-height: 0 !important;
            height: auto !important;
        }

        @media (min-width: 769px) {
            section[data-testid="stSidebar"] {
                position: sticky !important;
                top: 0 !important;
                transform: none !important;
                visibility: visible !important;
                height: 100vh !important;
                box-shadow: none !important;
                display: flex !important;
                flex-direction: column !important;
            }
        }

        /* Make the sidebar's scrollable content area stretch to fill
           the sidebar height. Streamlit nests the real element list one
           level deeper than .block-container (inside a single
           stVerticalBlock child), so the flex chain has to be built
           all the way down to THAT level — flexing .block-container
           alone does nothing, since it only has one child. */
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
            display: flex !important;
            flex-direction: column !important;
            height: 100% !important;
            flex: 1 1 auto !important;
            min-height: 0 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div.block-container {
            display: flex !important;
            flex-direction: column !important;
            flex: 1 1 auto !important;
            min-height: 0 !important;
            height: 100% !important;
            overflow-y: auto !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div.block-container > div[data-testid="stVerticalBlock"] {
            display: flex !important;
            flex-direction: column !important;
            flex: 1 1 auto !important;
            min-height: 0 !important;
            height: 100% !important;
            gap: 2px !important;
        }
        /* The direct child of that top-level list which wraps the
           footer markdown gets pushed all the way to the bottom. */
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div.block-container > div[data-testid="stVerticalBlock"] > div:has(.fs-sb-footer-row) {
            margin-top: auto !important;
        }

        @media (max-width: 768px) {
            section[data-testid="stSidebar"] {
                position: fixed !important;
                top: 0 !important;
                left: 0 !important;
                height: 100vh !important;
                width: min(80vw, 300px) !important;
                min-width: 220px !important;
                max-width: 300px !important;
                transform: translateX(-105%) !important;
                transition: transform 0.28s ease !important;
                z-index: 1000000 !important;
                box-shadow: 0 0 28px rgba(0, 0, 0, 0.45) !important;
            }
            section[data-testid="stSidebar"].fs-open {
                transform: translateX(0) !important;
            }
        }

        #fs-sidebar-backdrop {
            position: fixed;
            inset: 0;
            background: rgba(0, 0, 0, 0.55);
            z-index: 999998;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.25s ease;
        }
        #fs-sidebar-backdrop.fs-show {
            opacity: 1;
            pointer-events: auto;
        }

        #fs-hamburger-btn, #fs-theme-btn {
            position: fixed;
            top: 14px;
            width: 42px;
            height: 42px;
            border-radius: 10px;
            border: none;
            align-items: center;
            justify-content: center;
            z-index: 1000001;
            cursor: pointer;
            padding: 0;
        }
        #fs-hamburger-btn {
            left: 14px;
            background: var(--accent-solid);
            display: none;
            box-shadow: 0 4px 12px var(--accent-shadow);
        }
        #fs-theme-btn {
            right: 14px;
            background: var(--bg-card);
            border: 1px solid var(--border-card);
            display: flex;
            box-shadow: 0 4px 12px var(--toggle-shadow);
        }
        #fs-theme-btn svg { display: block; }
        #fs-hamburger-btn span {
            position: relative;
            width: 18px;
            height: 2px;
            background: #FFFFFF;
            border-radius: 2px;
            transition: background 0.15s ease;
        }
        #fs-hamburger-btn span::before,
        #fs-hamburger-btn span::after {
            content: "";
            position: absolute;
            left: 0;
            width: 18px;
            height: 2px;
            background: #FFFFFF;
            border-radius: 2px;
            transition: transform 0.2s ease, top 0.2s ease;
        }
        #fs-hamburger-btn span::before { top: -6px; }
        #fs-hamburger-btn span::after { top: 6px; }
        #fs-hamburger-btn.fs-open span { background: transparent; }
        #fs-hamburger-btn.fs-open span::before { top: 0; transform: rotate(45deg); }
        #fs-hamburger-btn.fs-open span::after { top: 0; transform: rotate(-45deg); }

        @media (max-width: 768px) {
            #fs-hamburger-btn { display: flex !important; }
        }
        @media (min-width: 769px) {
            #fs-hamburger-btn { display: none !important; }
            #fs-sidebar-backdrop { display: none !important; }
        }

        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] *,
        div[data-testid="stSidebarUserContent"],
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div.block-container {
            scrollbar-width: none !important;
            -ms-overflow-style: none !important;
        }
        section[data-testid="stSidebar"]::-webkit-scrollbar,
        section[data-testid="stSidebar"] *::-webkit-scrollbar {
            width: 0px !important;
            height: 0px !important;
            display: none !important;
        }

        section[data-testid="stSidebar"] .block-container,
        div[data-testid="stSidebarUserContent"] {
            padding: 8px 14px !important;
            box-sizing: border-box !important;
        }

        .fs-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 12px 14px 12px;
            border-bottom: 1px solid var(--sidebar-border);
            margin-bottom: 10px;
            flex: 0 0 auto;
        }
        .fs-brand-icon {
            flex: 0 0 auto;
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: linear-gradient(135deg, var(--accent-1) 0%, var(--accent-2) 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 12px var(--accent-shadow);
        }
        .fs-brand-text {
            display: flex;
            flex-direction: column;
            justify-content: center;
            min-width: 0;
        }
        .fs-brand-title {
            font-size: 15px;
            font-weight: 700;
            color: var(--text-title);
            line-height: 1.25;
            margin: 0;
            white-space: nowrap;
        }
        .fs-brand-subtitle {
            font-size: 9px !important;
            font-weight: 400;
            color: var(--brand-subtitle);
            line-height: 1.3;
            margin: 1px 0 0 0;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Nav section label and nav buttons now share the same 12px
           left inset, so "Menu" and every icon/label below it line up
           on one consistent left edge instead of drifting by 2px. */
        .fs-nav-section-label {
            font-size: 10.5px;
            font-weight: 600;
            color: var(--nav-label-color);
            text-transform: uppercase;
            letter-spacing: 0.6px;
            padding: 6px 12px 8px 12px;
            margin: 0;
        }

        /* Nav list container: kill Streamlit's default inter-block gap
           (each nav item lives in its own st.container, which used to
           inherit the page's ~1rem block gap — that's what made the
           spacing feel oversized) and remove the wrapper's own margins. */
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] > div[data-testid="stElementContainer"],
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] > div.element-container {
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] {
            margin: 0 0 2px 0 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
            background: transparent !important;
            color: var(--nav-color) !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
            border-radius: 8px !important;
            padding: 8px 12px !important;
            font-size: 13.5px !important;
            font-weight: 500 !important;
            letter-spacing: normal !important;
            line-height: 1.3 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            text-align: left !important;
            gap: 10px;
            min-height: 0 !important;
            transition: background 0.12s ease, color 0.12s ease !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button > div {
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            gap: 10px !important;
            width: 100% !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button p {
            color: var(--nav-color) !important;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
            background: var(--nav-hover-bg) !important;
            color: var(--nav-hover-color) !important;
            transform: none !important;
            box-shadow: none !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover p {
            color: var(--nav-hover-color) !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button:active {
            transform: none !important;
        }
        /* Icon now matches the label color exactly (was a separate,
           more washed-out muted tone that looked mismatched/off). */
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button span[data-testid="stIconMaterial"] {
            color: var(--nav-color) !important;
            font-size: 19px !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover span[data-testid="stIconMaterial"] {
            color: var(--nav-hover-color) !important;
        }

        .fs-sb-footer-row {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 8px;
            margin-top: 14px;
            padding-top: 14px;
            padding-bottom: 10px;
            border-top: 1px solid var(--sidebar-border);
        }
        .fs-version-badge {
            display: inline-flex;
            align-items: center;
            font-size: 11px;
            font-weight: 600;
            color: var(--badge-color);
            background: var(--badge-bg);
            border: 1px solid var(--badge-border);
            border-radius: 999px;
            padding: 3px 10px;
            white-space: nowrap;
        }
        .fs-sb-footer-ai {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 11.5px;
            font-weight: 500;
            color: var(--footer-ai-color);
            white-space: nowrap;
        }
        .fs-sb-footer-ai svg { color: var(--accent-text); }

        .fs-footer {
            text-align: center;
            color: var(--footer-color);
            font-size: 12.5px;
            margin-top: 36px;
            padding-top: 18px;
            border-top: 1px solid var(--footer-border);
        }

        /* ==========================================================
           RESPONSIVE LAYER — tablet & mobile
           ========================================================== */
        @media (max-width: 900px) {
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                row-gap: 14px !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                width: 100% !important;
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }
            .card-pad {
                padding: 16px 18px 20px 18px;
            }
        }

        @media (max-width: 640px) {
            .block-container {
                padding-top: 1rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-bottom: 2rem;
            }

            .fs-navbar {
                display: flex;
                align-items: center;
                gap: 12px;
                width: 100%;
                box-sizing: border-box;
                padding: 12px 16px;
                border-radius: 14px;
                margin-left: 0;
                margin-right: 0;
            }
            .fs-navbar-icon {
                width: 38px;
                height: 38px;
                min-width: 38px;
                border-radius: 10px;
            }
            .fs-navbar-title {
                font-size: 16px;
            }
            .fs-navbar-subtitle {
                font-size: 10.5px;
            }

            .card-pad {
                padding: 15px 16px 18px 16px;
            }
            .panel-header {
                padding: 14px 16px;
                gap: 10px;
            }
            .panel-header-icon {
                width: 34px;
                height: 34px;
                min-width: 34px;
            }
            .panel-header-title {
                font-size: 15.5px;
            }
            .panel-header-sub {
                font-size: 11.5px;
            }

            .kpi-value {
                font-size: 19px;
            }
            .kpi-icon {
                width: 38px;
                height: 38px;
                margin-bottom: 8px;
            }

            .conf-value.high, .conf-value.low {
                font-size: 22px;
            }
            .result-card {
                padding: 18px 18px;
                gap: 12px;
            }
            .result-title.high, .result-title.low {
                font-size: 17px;
            }

            div.stButton > button {
                padding: 12px 0;
                font-size: 15px;
            }

            .fs-bar-row-label {
                width: 96px;
                font-size: 12px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_drawer_controller():
    """Fully custom mobile sidebar drawer. Creates its own hamburger
    button + dim backdrop directly on the parent document (so they
    survive Streamlit's reruns) and toggles the sidebar's open/closed
    state itself via a CSS class — completely independent of
    Streamlit's native collapse control, which is hidden everywhere."""
    components.html(
        """
        <script>
        (function() {
            var doc = window.parent.document;

            function ensureElements() {
                var btn = doc.getElementById('fs-hamburger-btn');
                if (!btn) {
                    btn = doc.createElement('button');
                    btn.id = 'fs-hamburger-btn';
                    btn.type = 'button';
                    btn.setAttribute('aria-label', 'Toggle sidebar menu');
                    var inner = doc.createElement('span');
                    btn.appendChild(inner);
                    doc.body.appendChild(btn);
                }

                var backdrop = doc.getElementById('fs-sidebar-backdrop');
                if (!backdrop) {
                    backdrop = doc.createElement('div');
                    backdrop.id = 'fs-sidebar-backdrop';
                    doc.body.appendChild(backdrop);
                }

                return { btn: btn, backdrop: backdrop };
            }

            function setOpen(open) {
                var sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                var els = ensureElements();
                if (!sidebar) return;
                if (open) {
                    sidebar.classList.add('fs-open');
                    els.backdrop.classList.add('fs-show');
                    els.btn.classList.add('fs-open');
                } else {
                    sidebar.classList.remove('fs-open');
                    els.backdrop.classList.remove('fs-show');
                    els.btn.classList.remove('fs-open');
                }
            }

            function closeOnNavClick() {
                var sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                if (!sidebar) return;
                var buttons = sidebar.querySelectorAll('div[data-testid="stButton"] button');
                buttons.forEach(function (b) {
                    if (!b.dataset.fsNavBound) {
                        b.dataset.fsNavBound = '1';
                        b.addEventListener('click', function () {
                            if (window.parent.innerWidth <= 768) {
                                setTimeout(function () { setOpen(false); }, 120);
                            }
                        });
                    }
                });
            }

            function init() {
                var els = ensureElements();

                if (!els.btn.dataset.fsBound) {
                    els.btn.dataset.fsBound = '1';
                    els.btn.addEventListener('click', function (e) {
                        e.preventDefault();
                        e.stopPropagation();
                        var sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                        var isOpen = sidebar && sidebar.classList.contains('fs-open');
                        setOpen(!isOpen);
                    });
                }
                if (!els.backdrop.dataset.fsBound) {
                    els.backdrop.dataset.fsBound = '1';
                    els.backdrop.addEventListener('click', function () {
                        setOpen(false);
                    });
                }

                closeOnNavClick();

                function handleResize() {
                    if (window.parent.innerWidth > 768) {
                        setOpen(false);
                    }
                }
                if (!doc.body.dataset.fsResizeBound) {
                    doc.body.dataset.fsResizeBound = '1';
                    window.parent.addEventListener('resize', handleResize);
                }
            }

            init();
            setInterval(init, 800);
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_theme_toggle_controller():
    """Creates a floating sun/moon button (top-right, on the parent
    document) that lets the user force light or dark mode, overriding
    the automatic prefers-color-scheme detection. The choice is
    remembered in localStorage. With no stored choice, the app follows
    the OS/browser theme automatically — that's the default, 'self
    adaptive' behavior."""
    components.html(
        """
        <script>
        (function() {
            var doc = window.parent.document;
            var SUN = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="stroke:#F4B740;"><circle cx="12" cy="12" r="4.2"/><path d="M12 2v2.4M12 19.6V22M4.2 4.2l1.7 1.7M18.1 18.1l1.7 1.7M2 12h2.4M19.6 12H22M4.2 19.8l1.7-1.7M18.1 5.9l1.7-1.7"/></svg>';
            var MOON = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="stroke:#5B7CC9;"><path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5z"/></svg>';

            function ensureBtn() {
                var btn = doc.getElementById('fs-theme-btn');
                if (!btn) {
                    btn = doc.createElement('button');
                    btn.id = 'fs-theme-btn';
                    btn.type = 'button';
                    btn.setAttribute('aria-label', 'Toggle light / dark theme');
                    doc.body.appendChild(btn);
                }
                return btn;
            }

            function systemPrefersDark() {
                try {
                    return window.parent.matchMedia('(prefers-color-scheme: dark)').matches;
                } catch (e) { return false; }
            }

            function resolvedDark(root) {
                if (root.classList.contains('fs-force-dark')) return true;
                if (root.classList.contains('fs-force-light')) return false;
                return systemPrefersDark();
            }

            function updateIcon(btn, root) {
                btn.innerHTML = resolvedDark(root) ? SUN : MOON;
            }

            function applyStoredPreference(root) {
                var stored = null;
                try { stored = window.parent.localStorage.getItem('fs_theme_pref'); } catch (e) {}
                root.classList.remove('fs-force-light', 'fs-force-dark');
                if (stored === 'light') root.classList.add('fs-force-light');
                if (stored === 'dark') root.classList.add('fs-force-dark');
            }

            function init() {
                var root = doc.documentElement;
                applyStoredPreference(root);
                var btn = ensureBtn();
                updateIcon(btn, root);

                if (!btn.dataset.fsBound) {
                    btn.dataset.fsBound = '1';
                    btn.addEventListener('click', function (e) {
                        e.preventDefault();
                        e.stopPropagation();
                        var goingDark = !resolvedDark(root);
                        root.classList.remove('fs-force-light', 'fs-force-dark');
                        root.classList.add(goingDark ? 'fs-force-dark' : 'fs-force-light');
                        try { window.parent.localStorage.setItem('fs_theme_pref', goingDark ? 'dark' : 'light'); } catch (e2) {}
                        updateIcon(btn, root);
                    });
                }

                try {
                    var mq = window.parent.matchMedia('(prefers-color-scheme: dark)');
                    if (!mq.dataset) {
                        mq.addEventListener('change', function () { updateIcon(btn, root); });
                    }
                } catch (e) {}
            }

            init();
            setInterval(init, 800);
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_footer_pin_controller():
    """Belt-and-braces fix for the sidebar footer position. The CSS-only
    approach has to guess Streamlit's internal DOM nesting (block-container
    > stVerticalBlock > element wrappers), which can be one level off
    depending on the Streamlit version and silently fail to push the
    footer down. This walks up from the actual .fs-sb-footer-row element
    itself, forces every ancestor between it and <section data-testid
    stSidebar> into a height-filling flex column, and finally gives the
    footer's own wrapper `margin-top: auto` — so it always lands flush
    at the bottom of the sidebar no matter how Streamlit nests things."""
    components.html(
        """
        <script>
        (function() {
            var doc = window.parent.document;

            function pinFooter() {
                var sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                if (!sidebar) return;
                var footer = sidebar.querySelector('.fs-sb-footer-row');
                if (!footer) return;

                var chain = [];
                var node = footer.parentElement;
                while (node && node !== sidebar) {
                    chain.push(node);
                    node = node.parentElement;
                }
                if (!chain.length) return;

                chain.forEach(function (el) {
                    el.style.display = 'flex';
                    el.style.flexDirection = 'column';
                    el.style.minHeight = '0';
                    el.style.flex = '1 1 auto';
                });

                // The element directly wrapping the footer row is the
                // one that actually gets pushed to the bottom.
                var footerWrap = chain[0];
                footerWrap.style.flex = '0 0 auto';
                footerWrap.style.marginTop = 'auto';
            }

            pinFooter();
            setInterval(pinFooter, 600);
        })();
        </script>
        """,
        height=0,
        width=0,
    )



def render_navbar():
    st.markdown(
        f"""
        <div class="fs-navbar">
            <div class="fs-navbar-left">
                <div class="fs-navbar-icon">{icon_svg("shield_check", size=22, color="#FFFFFF")}</div>
                <div>
                    <p class="fs-navbar-title">FraudShield AI</p>
                    <p class="fs-navbar-subtitle">Insurance Fraud Detection Dashboard using Machine Learning</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(icon_name, icon_bg, label, value, sub):
    st.markdown(
        f"""
        <div class="card-pad">
            <div class="kpi-icon" style="background:{icon_bg};">{icon_svg(icon_name, size=20, color="#FFFFFF")}</div>
            <div class="kpi-label">{label}</div>
            <p class="kpi-value">{value}</p>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(model_loaded):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            kpi_card("cpu", "#3B82F6", "Model", "Random Forest", "Algorithm")
    with c2:
        with st.container(border=True):
            kpi_card("target", "#10B981", "Accuracy", "96%", "Cross Validation Score")
    with c3:
        with st.container(border=True):
            kpi_card("database", "#8B5CF6", "Features", "18 Features", "Input Features")
    with c4:
        status_txt = "Ready" if model_loaded else "Demo Mode"
        status_bg = "#F59E0B" if model_loaded else "#64748B"
        with st.container(border=True):
            kpi_card("shield_check", status_bg, "Status", status_txt, "Model Status")


def panel_header(icon_name, title, subtitle):
    st.markdown(
        f"""
        <div class="panel-header">
            <div class="panel-header-icon">{icon_svg(icon_name, size=19, color="#FFFFFF")}</div>
            <div>
                <div class="panel-header-title">{title}</div>
                <div class="panel-header-sub">{subtitle}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_policy_card():
    with st.container(border=True, key="policy-card"):
        panel_header("file_text", "Policy Information", "Details about the insurance policy")
        with st.container():
            st.markdown('<div class="card-pad" style="padding-top:0;">', unsafe_allow_html=True)

            policy_state = st.selectbox(
                "Policy State",
                ["California", "New York", "Ohio", "Indiana", "Illinois", "Texas", "Pennsylvania"],
            )

            c1, c2 = st.columns(2)
            with c1:
                policy_deductable = st.number_input("Policy Deductible ($)", min_value=0, value=500, step=50)
            with c2:
                policy_annual_premium = st.number_input("Annual Premium ($)", min_value=0, value=1000, step=50)

            c3, c4 = st.columns(2)
            with c3:
                insured_age = st.number_input("Insured Age", min_value=16, max_value=100, value=35, step=1)
            with c4:
                insured_sex = st.selectbox("Gender", ["Male", "Female"])

            insured_education_level = st.selectbox(
                "Education Level",
                ["High School", "Associate", "College", "Bachelor", "Master", "PhD", "JD", "MD"],
                index=3,
            )

            st.markdown("</div>", unsafe_allow_html=True)

    return {
        "policy_state": policy_state,
        "policy_deductable": policy_deductable,
        "policy_annual_premium": policy_annual_premium,
        "insured_age": insured_age,
        "insured_sex": insured_sex,
        "insured_education_level": insured_education_level,
    }


def render_incident_card():
    with st.container(border=True, key="incident-card"):
        panel_header("alert_triangle", "Incident Information", "Details about the accident / claim event")
        with st.container():
            st.markdown('<div class="card-pad" style="padding-top:0;">', unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                incident_type = st.selectbox(
                    "Incident Type",
                    ["Single Vehicle Collision", "Multi-vehicle Collision", "Vehicle Theft", "Parked Car"],
                )
            with c2:
                collision_type = st.selectbox(
                    "Collision Type",
                    ["Rear-end Collision", "Front Collision", "Side Collision", "None"],
                )

            c3, c4 = st.columns(2)
            with c3:
                incident_severity = st.selectbox(
                    "Incident Severity",
                    ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"],
                    index=1,
                )
            with c4:
                authorities_contacted = st.selectbox(
                    "Authorities Contacted",
                    ["Police", "Fire", "Ambulance", "Other", "None"],
                )

            c5, c6 = st.columns(2)
            with c5:
                incident_state = st.selectbox(
                    "Incident State",
                    ["California", "New York", "Ohio", "Indiana", "Illinois", "Texas", "Pennsylvania"],
                )
            with c6:
                incident_hour_of_the_day = st.slider("Incident Hour", 0, 23, 12)

            c7, c8 = st.columns(2)
            with c7:
                number_of_vehicles_involved = st.slider("Vehicles Involved", 1, 4, 2)
            with c8:
                bodily_injuries = st.slider("Bodily Injuries", 0, 4, 1)

            c9, c10 = st.columns(2)
            with c9:
                witnesses = st.slider("Witnesses", 0, 5, 2)
            with c10:
                police_report_available = st.selectbox("Police Report Available", ["Yes", "No"])

            st.markdown("</div>", unsafe_allow_html=True)

    return {
        "incident_type": incident_type,
        "collision_type": collision_type,
        "incident_severity": incident_severity,
        "authorities_contacted": authorities_contacted,
        "incident_state": incident_state,
        "incident_hour_of_the_day": incident_hour_of_the_day,
        "number_of_vehicles_involved": number_of_vehicles_involved,
        "bodily_injuries": bodily_injuries,
        "witnesses": witnesses,
        "police_report_available": police_report_available,
    }


def render_claim_card():
    with st.container(border=True, key="claim-card"):
        panel_header("receipt", "Claim Information", "Financial details of the claim")
        with st.container():
            st.markdown('<div class="card-pad" style="padding-top:0;">', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                claim_amount = st.number_input("Claim Amount ($)", min_value=0, value=10000, step=500)
            with c2:
                total_claim_amount = st.number_input("Total Claim Amount ($)", min_value=0, value=12000, step=500)
            st.markdown("</div>", unsafe_allow_html=True)

    return {"claim_amount": claim_amount, "total_claim_amount": total_claim_amount}


@st.cache_resource
def load_artifacts():
    model, encoders = None, None
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
        except Exception:
            model = None
    if os.path.exists(ENCODERS_PATH):
        try:
            encoders = joblib.load(ENCODERS_PATH)
        except Exception:
            encoders = None
    return model, encoders


def rule_based_score(inputs):
    score = 0.15
    reasons = []

    if inputs["claim_amount"] > 15000:
        score += 0.15
        reasons.append("High claim amount")

    if inputs["total_claim_amount"] > 20000:
        score += 0.15
        reasons.append("High total claim amount")

    if inputs["witnesses"] == 0:
        score += 0.12
        reasons.append("No witnesses")

    if inputs["police_report_available"] == "No":
        score += 0.12
        reasons.append("Police report is unavailable")

    if inputs["incident_severity"] in ("Major Damage", "Total Loss"):
        score += 0.15
        reasons.append("Major damage reported")

    if inputs["number_of_vehicles_involved"] >= 3:
        score += 0.08
        reasons.append("Multiple vehicles involved")

    if inputs["bodily_injuries"] == 0 and inputs["incident_severity"] in ("Major Damage", "Total Loss"):
        score += 0.06
        reasons.append("Severe damage with no reported injuries")

    if inputs["authorities_contacted"] == "None":
        score += 0.07
        reasons.append("Authorities were not contacted")

    score = float(np.clip(score, 0.02, 0.98))

    if not reasons:
        reasons = ["No significant risk indicators found", "Claim details are within normal range"]

    return score, reasons


def model_based_score(inputs, model, encoders):
    row = {}
    for col in FEATURE_ORDER:
        val = inputs[col]
        if encoders is not None and col in encoders:
            le = encoders[col]
            try:
                val = le.transform([str(val)])[0]
            except Exception:
                val = 0
        row[col] = val

    X = pd.DataFrame([row], columns=FEATURE_ORDER)
    proba = model.predict_proba(X)[0]
    fraud_index = 1 if len(proba) > 1 else 0
    score = float(proba[fraud_index])

    _, reasons = rule_based_score(inputs)
    return score, reasons


def predict_fraud(inputs, model, encoders, force_rule_based=False):
    if not force_rule_based and model is not None:
        try:
            return model_based_score(inputs, model, encoders)
        except Exception:
            return rule_based_score(inputs)
    return rule_based_score(inputs)


def render_result(score, reasons, threshold=0.5):
    is_high = score >= threshold
    tone = "high" if is_high else "low"
    pct = round(score * 100, 2)

    title = "High Fraud Risk" if is_high else "Low Fraud Risk"
    desc = (
        "This claim has high indicators of being fraudulent."
        if is_high
        else "This claim shows low indicators of being fraudulent."
    )
    icon_bg = "#E74C3C" if is_high else "#2ECC71"
    icon_name = "alert_octagon" if is_high else "check_circle"

    with st.container(border=True):
        st.markdown('<div class="card-pad">', unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="result-card {tone}">
                <div class="result-icon" style="background:{icon_bg};">{icon_svg(icon_name, size=20, color="#FFFFFF")}</div>
                <div>
                    <p class="result-title {tone}">{title}</p>
                    <p class="result-desc">{desc}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="conf-label">Confidence Score</div>
            <div class="conf-value {tone}">{pct}%</div>
            <div class="progress-track">
                <div class="progress-fill {tone}" style="width:{pct}%;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        reasons_html = "".join(
            f"""<div class="reason-item {tone}"><span class="reason-dot {tone}">{icon_svg("alert_triangle" if tone == "high" else "check_circle", size=15)}</span>{r}</div>"""
            for r in reasons
        )
        st.markdown(
            f"""
            <div style="margin-top:22px;">
                <div class="conf-label">Possible Reasons</div>
                {reasons_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        reco_text = (
            "This claim should be manually reviewed before approval."
            if is_high
            else "This claim appears low risk and can proceed through standard processing."
        )
        st.markdown(
            f"""
            <div style="margin-top:18px;">
                <div class="conf-label">Recommendation</div>
                <div class="reco-box {tone}">
                    <span style="display:flex;">{icon_svg("clipboard_check", size=16, color="currentColor")}</span>
                    <span>{reco_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)


def render_result_placeholder():
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-pad" style="text-align:center; padding-top:60px; padding-bottom:60px;">
                <div class="section-title" style="justify-content:center;">{icon_svg("shield_search", size=20, color="var(--accent-text)")}Prediction Result</div>
                <p style="color:var(--text-faint); font-size:13.5px; margin-top:14px;">
                    Fill in the claim details and click<br><b>Predict Fraud</b> to see the risk assessment here.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_empty_state(icon_name, title, subtitle):
    st.markdown(
        f"""
        <div class="fs-empty-state">
            <div style="display:flex; justify-content:center;">
                {icon_svg(icon_name, size=42, color="var(--empty-icon-color)")}
            </div>
            <p class="fs-empty-title">{title}</p>
            <p class="fs-empty-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ensure_state_defaults():
    st.session_state.setdefault("fs_page", "Dashboard")
    st.session_state.setdefault("fs_history", [])
    st.session_state.setdefault("fs_threshold", 0.5)
    st.session_state.setdefault("fs_force_rule_based", False)


def render_sidebar():
    current_label = st.session_state["fs_page"]
    current_key = next((n["key"] for n in NAV_ITEMS if n["label"] == current_label), "dashboard")

    st.markdown(
        f"""
        <style>
        div.st-key-navbtn_{current_key} > div[data-testid="stButton"] > button {{
            background: var(--nav-active-bg) !important;
            color: var(--nav-active-color) !important;
            font-weight: 600 !important;
            border-color: var(--nav-active-border) !important;
        }}
        div.st-key-navbtn_{current_key} > div[data-testid="stButton"] > button p {{
            color: var(--nav-active-color) !important;
            font-weight: 600 !important;
        }}
        div.st-key-navbtn_{current_key} > div[data-testid="stButton"] > button span[data-testid="stIconMaterial"] {{
            color: var(--nav-active-color) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        brand_html = (
            '<div class="fs-brand">'
            f'<div class="fs-brand-icon">{icon_svg("shield_check", size=19, color="#FFFFFF")}</div>'
            '<div class="fs-brand-text">'
            '<p class="fs-brand-title">FraudShield AI</p>'
            '<p class="fs-brand-subtitle">Insurance Fraud Detection</p>'
            '</div>'
            '</div>'
        )
        st.markdown(brand_html, unsafe_allow_html=True)
        st.markdown('<p class="fs-nav-section-label">Menu</p>', unsafe_allow_html=True)

        for item in NAV_ITEMS:
            with st.container(key=f"navbtn_{item['key']}"):
                clicked = st.button(
                    item["label"],
                    key=f"btn_{item['key']}",
                    icon=f":material/{item['material']}:",
                    use_container_width=True,
                )
            if clicked:
                st.session_state["fs_page"] = item["label"]
                st.rerun()

        footer_html = (
            '<div class="fs-sb-footer-row">'
            '<span class="fs-version-badge">v1.0</span>'
            f'<span class="fs-sb-footer-ai">{icon_svg("sparkles", size=13)}smart prediction system</span>'
            '</div>'
        )
        st.markdown(footer_html, unsafe_allow_html=True)


def log_history(inputs, score, threshold):
    verdict = "High Risk" if score >= threshold else "Low Risk"
    record = {
        "id": f"CLM-{len(st.session_state['fs_history']) + 1:04d}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "policy_state": inputs["policy_state"],
        "incident_type": inputs["incident_type"],
        "incident_severity": inputs["incident_severity"],
        "claim_amount": inputs["claim_amount"],
        "total_claim_amount": inputs["total_claim_amount"],
        "score": round(score * 100, 2),
        "verdict": verdict,
    }
    st.session_state["fs_history"].insert(0, record)


def render_dashboard_page():
    model, encoders = load_artifacts()
    render_kpis(model_loaded=model is not None)

    st.write("")

    left_col, right_col = st.columns([1, 1], gap="medium")
    with left_col:
        policy_inputs = render_policy_card()
    with right_col:
        incident_inputs = render_incident_card()

    st.write("")
    claim_inputs = render_claim_card()

    st.write("")
    predict_clicked = st.button("Predict Fraud", use_container_width=True)

    st.write("")

    threshold = st.session_state["fs_threshold"]

    if predict_clicked:
        all_inputs = {**policy_inputs, **incident_inputs, **claim_inputs}
        score, reasons = predict_fraud(
            all_inputs, model, encoders,
            force_rule_based=st.session_state["fs_force_rule_based"],
        )
        st.session_state["fs_result"] = (score, reasons)
        log_history(all_inputs, score, threshold)

    if "fs_result" in st.session_state:
        score, reasons = st.session_state["fs_result"]
        render_result(score, reasons, threshold=threshold)
    else:
        render_result_placeholder()


def render_history_page():
    with st.container(border=True):
        panel_header("database", "Claims History", "Every prediction you've run this session")
        st.markdown('<div class="card-pad" style="padding-top:0;">', unsafe_allow_html=True)

        history = st.session_state["fs_history"]

        if not history:
            render_empty_state(
                "inbox", "No claims yet",
                "Predictions you run on the Dashboard will show up here automatically.",
            )
        else:
            df = pd.DataFrame(history)
            total = len(df)
            high = int((df["verdict"] == "High Risk").sum())
            low = total - high
            avg_score = round(df["score"].mean(), 1)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                with st.container(border=True):
                    kpi_card("database", "#3B82F6", "Total Claims", str(total), "This session")
            with c2:
                with st.container(border=True):
                    kpi_card("alert_octagon", "#E74C3C", "High Risk", str(high), "Flagged for review")
            with c3:
                with st.container(border=True):
                    kpi_card("check_circle", "#2ECC71", "Low Risk", str(low), "Standard processing")
            with c4:
                with st.container(border=True):
                    kpi_card("target", "#8B5CF6", "Avg. Score", f"{avg_score}%", "Across all claims")

            st.write("")

            rows_html = ""
            for r in history:
                pill_tone = "high" if r["verdict"] == "High Risk" else "low"
                rows_html += (
                    "<tr>"
                    f"<td>{r['id']}</td>"
                    f"<td>{r['timestamp']}</td>"
                    f"<td>{r['policy_state']}</td>"
                    f"<td>{r['incident_type']}</td>"
                    f"<td>{r['incident_severity']}</td>"
                    f"<td>${r['claim_amount']:,}</td>"
                    f"<td>${r['total_claim_amount']:,}</td>"
                    f"<td>{r['score']}%</td>"
                    f"<td><span class='fs-pill {pill_tone}'>{r['verdict']}</span></td>"
                    "</tr>"
                )

            table_html = f"""
            <div class="fs-table-wrap">
                <table class="fs-table">
                    <thead>
                        <tr>
                            <th>Claim ID</th><th>Date</th><th>State</th><th>Incident Type</th>
                            <th>Severity</th><th>Claim Amt</th><th>Total Amt</th>
                            <th>Score</th><th>Verdict</th>
                        </tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                </table>
            </div>
            """
            st.markdown(table_html, unsafe_allow_html=True)

            st.write("")
            with st.container(key="clear_history_wrap"):
                if st.button("Clear History", key="clear_history_btn"):
                    st.session_state["fs_history"] = []
                    if "fs_result" in st.session_state:
                        del st.session_state["fs_result"]
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


def _bar_row(label, value, total, color):
    pct = (value / total * 100) if total else 0
    st.markdown(
        f"""
        <div class="fs-bar-row">
            <div class="fs-bar-row-label">{label}</div>
            <div class="fs-bar-track">
                <div class="fs-bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
            </div>
            <div class="fs-bar-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analytics_page():
    with st.container(border=True):
        panel_header("target", "Analytics", "Fraud trends across the claims you've analyzed")
        st.markdown('<div class="card-pad" style="padding-top:0;">', unsafe_allow_html=True)

        history = st.session_state["fs_history"]

        if not history:
            render_empty_state(
                "trending_up", "No analytics yet",
                "Run a few predictions on the Dashboard to see risk trends here.",
            )
        else:
            df = pd.DataFrame(history)
            total = len(df)
            high = int((df["verdict"] == "High Risk").sum())
            low = total - high
            avg_score = round(df["score"].mean(), 1)
            max_score = round(df["score"].max(), 1)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                with st.container(border=True):
                    kpi_card("database", "#3B82F6", "Total Analyzed", str(total), "Claims this session")
            with c2:
                with st.container(border=True):
                    kpi_card("target", "#8B5CF6", "Avg. Risk Score", f"{avg_score}%", "Across all claims")
            with c3:
                with st.container(border=True):
                    kpi_card("alert_octagon", "#E74C3C", "Peak Risk Score", f"{max_score}%", "Highest recorded")
            with c4:
                pct_high = round((high / total) * 100, 1) if total else 0
                with st.container(border=True):
                    kpi_card("shield_check", "#F59E0B", "Flag Rate", f"{pct_high}%", "Marked high risk")

            st.write("")

            st.markdown('<div class="section-title">Risk Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Share of claims by predicted verdict</div>', unsafe_allow_html=True)
            _bar_row("High Risk", high, total, "linear-gradient(90deg, #F87171, #C0392B)")
            _bar_row("Low Risk", low, total, "linear-gradient(90deg, #34D399, #1E8449)")

            st.write("")

            st.markdown('<div class="section-title">By Incident Severity</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Claim volume grouped by reported severity</div>', unsafe_allow_html=True)
            severity_order = ["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
            severity_counts = df["incident_severity"].value_counts()
            max_sev = int(severity_counts.max()) if len(severity_counts) else 1
            for sev in severity_order:
                count = int(severity_counts.get(sev, 0))
                if count == 0 and sev not in severity_counts.index:
                    continue
                _bar_row(sev, count, max_sev, "var(--accent-solid)")

            st.write("")

            st.markdown('<div class="section-title">By Policy State</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Where the analyzed claims originated</div>', unsafe_allow_html=True)
            state_counts = df["policy_state"].value_counts()
            max_state = int(state_counts.max()) if len(state_counts) else 1
            for state, count in state_counts.items():
                _bar_row(state, int(count), max_state, "var(--accent-solid)")

        st.markdown("</div>", unsafe_allow_html=True)


def render_settings_page():
    with st.container(border=True):
        panel_header("settings", "Settings", "Configure model behavior and application preferences")
        st.markdown('<div class="card-pad" style="padding-top:0;">', unsafe_allow_html=True)

        model, _ = load_artifacts()

        st.markdown('<div class="section-title">Prediction</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Controls how new claims on the Dashboard are scored</div>', unsafe_allow_html=True)

        threshold = st.slider(
            "Fraud risk threshold",
            min_value=0.1, max_value=0.9, value=st.session_state["fs_threshold"], step=0.05,
            help="Scores at or above this value are classified as High Fraud Risk.",
        )
        st.session_state["fs_threshold"] = threshold

        force_rule = st.toggle(
            "Always use the rule-based fallback scorer",
            value=st.session_state["fs_force_rule_based"],
            help="When on, the trained ML model is skipped even if it's available, and every "
                 "prediction uses the transparent rule-based heuristic instead.",
        )
        st.session_state["fs_force_rule_based"] = force_rule

        model_state = "loaded" if model is not None else "not found — using rule-based fallback"
        st.markdown(
            f"""
            <div class="reco-box low" style="margin-top:4px;">
                <span style="display:flex;">{icon_svg("cpu", size=16, color="currentColor")}</span>
                <span>Trained model file is <b>{model_state}</b>.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.markdown('<div class="section-title">Appearance</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Theme follows your system automatically</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="reco-box low">
                <span style="display:flex;">{icon_svg("sun", size=16, color="currentColor")}</span>
                <span>FraudShield AI matches your device's light/dark setting automatically.
                Use the sun/moon button in the top-right corner any time to override it manually.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.markdown('<div class="section-title">Data</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Manage the claims logged during this session</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="reco-box high" style="margin-bottom:12px;">
                <span style="display:flex;">{icon_svg("sliders", size=16, color="currentColor")}</span>
                <span>You currently have <b>{len(st.session_state['fs_history'])}</b> claim(s) logged in Claims History.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Clear All Session Data", key="clear_all_btn"):
            st.session_state["fs_history"] = []
            st.session_state.pop("fs_result", None)
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


def main():
    ensure_state_defaults()
    inject_css()
    render_sidebar_drawer_controller()
    render_theme_toggle_controller()
    render_footer_pin_controller()
    render_sidebar()
    render_navbar()

    page = st.session_state["fs_page"]

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Claims History":
        render_history_page()
    elif page == "Analytics":
        render_analytics_page()
    elif page == "Settings":
        render_settings_page()
    else:
        render_dashboard_page()

    st.markdown(
        """
        <div class="fs-footer">
            FraudShield AI &bull; Insurance Fraud Detection System &bull
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()