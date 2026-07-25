import os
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
}


def icon_svg(name, size=18, color="currentColor", stroke_width=2):
    inner = _ICON_PATHS.get(name, "")
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round" style="display:block;">{inner}</svg>'
    )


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

        .stApp {
            background-color: #F5F7FA;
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
            background: #FFFFFF;
            border: 1px solid #E7EBF1;
            border-radius: 16px;
            box-shadow: 0 4px 18px rgba(30, 58, 95, 0.07);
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
            background: linear-gradient(135deg, #1E3A5F 0%, #2E5484 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            box-shadow: 0 6px 14px rgba(30, 58, 95, 0.25);
        }
        .fs-navbar-title {
            font-size: 21px;
            font-weight: 700;
            color: #1E3A5F;
            margin: 0;
            line-height: 1.2;
        }
        .fs-navbar-subtitle {
            font-size: 10px;
            font-weight: 400;
            color: #64748B;
            margin: 2px 0 0 0;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 18px !important;
            border: 1px solid #E7EBF1 !important;
            box-shadow: 0 4px 18px rgba(30, 58, 95, 0.06) !important;
            background-color: #FFFFFF !important;
            padding: 6px 6px !important;
            transition: box-shadow 0.25s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 8px 24px rgba(30, 58, 95, 0.10) !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"].st-key-policy-card,
        div[data-testid="stVerticalBlockBorderWrapper"].st-key-incident-card,
        div[data-testid="stVerticalBlockBorderWrapper"].st-key-claim-card {
            background-color: #EEF2F7 !important;
            border: 1px solid #E2E7EF !important;
        }

        .card-pad {
            padding: 18px 22px 22px 22px;
        }

        .panel-header {
            display: flex;
            align-items: center;
            gap: 12px;
            background: #E4E9F1;
            margin: -6px -6px 20px -6px;
            padding: 16px 22px;
            border-radius: 16px 16px 0 0;
            border-bottom: 1px solid #D9E0EA;
        }
        .panel-header-icon {
            width: 38px;
            height: 38px;
            min-width: 38px;
            border-radius: 10px;
            background: #1E3A5F;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .panel-header-title {
            font-size: 17px;
            font-weight: 700;
            color: #1E3A5F;
            margin: 0;
            line-height: 1.2;
        }
        .panel-header-sub {
            font-size: 12.5px;
            color: #7C8798;
            margin: 2px 0 0 0;
        }

        .section-title {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 17px;
            font-weight: 700;
            color: #1E3A5F;
            margin-bottom: 4px;
        }
        .section-sub {
            font-size: 12.5px;
            color: #94A3B8;
            margin: 0 0 18px 14px;
        }

        .kpi-label {
            font-size: 12.5px;
            color: #8A96A8;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-bottom: 2px;
        }
        .kpi-value {
            font-size: 22px;
            font-weight: 700;
            color: #1E293B;
            margin: 0;
        }
        .kpi-sub {
            font-size: 12px;
            color: #A0AAB8;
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
            border: 1px solid #DCE3EC !important;
            background-color: #FBFCFE !important;
            min-height: 42px !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-baseweb="select"] > div:focus-within,
        .stNumberInput input:focus,
        .stTextInput input:focus {
            border-color: #1E3A5F !important;
            box-shadow: 0 0 0 3px rgba(30, 58, 95, 0.15) !important;
        }
        label {
            font-size: 13px !important;
            font-weight: 500 !important;
            color: #45516A !important;
            margin-bottom: 6px !important;
        }
        div[data-testid="stWidgetLabel"] {
            margin-bottom: 4px !important;
        }
        .stSlider {
            padding-top: 10px;
        }

        div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {
            background-color: #1E3A5F !important;
        }
        div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div:first-child {
            background: #E2E6EC !important;
        }
        div[data-testid="stSlider"] div[role="slider"] {
            background-color: #1E3A5F !important;
            border: 2px solid #1E3A5F !important;
            box-shadow: 0 0 0 4px rgba(30, 58, 95, 0.15) !important;
        }
        div[data-testid="stSlider"] div[role="slider"]:focus,
        div[data-testid="stSlider"] div[role="slider"]:hover {
            box-shadow: 0 0 0 6px rgba(30, 58, 95, 0.18) !important;
        }
        div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
        div[data-testid="stSlider"] div[data-testid="stTickBarMax"] {
            color: #8A96A8 !important;
        }
        div[data-testid="stSlider"] [data-baseweb="tooltip"],
        div[data-testid="stSlider"] [data-baseweb="tooltip"] div {
            background-color: #1E3A5F !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stThumbValue"] {
            color: #1E3A5F !important;
            font-weight: 600 !important;
        }

        div.stButton > button {
            background: linear-gradient(135deg, #1E3A5F 0%, #234875 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 12px;
            padding: 14px 0;
            font-size: 16px;
            font-weight: 600;
            letter-spacing: 0.3px;
            width: 100%;
            box-shadow: 0 6px 18px rgba(30, 58, 95, 0.28);
            transition: all 0.2s ease-in-out;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(30, 58, 95, 0.38);
            background: linear-gradient(135deg, #234875 0%, #2E5A8F 100%);
            color: #FFFFFF;
            border: none;
        }
        div.stButton > button:active {
            transform: translateY(0px);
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
            background: #FDECEC;
            border: 1px solid #F6C6C6;
        }
        .result-card.low {
            background: #E9F8EF;
            border: 1px solid #BEE8CE;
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
        .result-title.high { color: #C0392B; font-size: 19px; font-weight: 700; margin: 0; }
        .result-title.low { color: #1E8449; font-size: 19px; font-weight: 700; margin: 0; }
        .result-desc { color: #5A6472; font-size: 13.5px; margin-top: 4px; }

        .conf-label {
            font-size: 13px;
            font-weight: 600;
            color: #45516A;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .conf-value.high { color: #C0392B; font-size: 26px; font-weight: 700; }
        .conf-value.low { color: #1E8449; font-size: 26px; font-weight: 700; }

        .progress-track {
            width: 100%;
            height: 10px;
            border-radius: 8px;
            background: #EAECEF;
            overflow: hidden;
            margin-top: 6px;
        }
        .progress-fill.high {
            height: 100%;
            border-radius: 8px;
            background: linear-gradient(90deg, #E74C3C, #C0392B);
        }
        .progress-fill.low {
            height: 100%;
            border-radius: 8px;
            background: linear-gradient(90deg, #2ECC71, #1E8449);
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
        .reason-item.high { background: #FDECEC; color: #7A2E24; }
        .reason-item.low { background: #EAF9F0; color: #235C3E; }
        .reason-dot.high { color: #E74C3C; display:flex; }
        .reason-dot.low { color: #2ECC71; display:flex; }

        .reco-box {
            border-radius: 10px;
            padding: 14px 16px;
            font-size: 13.5px;
            display: flex;
            gap: 10px;
            align-items: flex-start;
        }
        .reco-box.high { background: #FEF6E7; color: #7A5B1E; border: 1px solid #F5DFAE; }
        .reco-box.low { background: #EAF6EE; color: #235C3E; border: 1px solid #C6E9D2; }

        /* ==========================================================
           SIDEBAR — premium redesign (ChatGPT / Notion / Linear style)
           Desktop: sidebar is a normal, always-visible column, no toggle.
           Mobile:  sidebar becomes a slide-in drawer controlled ENTIRELY
                    by our own custom hamburger button + backdrop (JS
                    below), not Streamlit's native collapse control —
                    that native control is hidden completely everywhere.
           ========================================================== */

        section[data-testid="stSidebar"] {
            width: 272px !important;
            min-width: 272px !important;
            max-width: 272px !important;
            background: #F7F9FC !important;
            border-right: 1px solid #E7EBF1;
        }
        div[data-testid="stSidebarResizer"] { display: none !important; }

        /* Native Streamlit toggle controls: not used at all, hide always. */
        div[data-testid="stSidebarHeader"] button,
        div[data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        div[data-testid="stSidebarHeader"] {
            padding: 6px 10px 0 10px !important;
            min-height: 0 !important;
            height: auto !important;
        }

        /* Desktop (>= 769px): sidebar always visible, in normal flow. */
        @media (min-width: 769px) {
            section[data-testid="stSidebar"] {
                position: relative !important;
                transform: none !important;
                visibility: visible !important;
                height: auto !important;
                box-shadow: none !important;
            }
        }

        /* Mobile/tablet (<= 768px): sidebar becomes an off-canvas drawer,
           closed by default, slid in via the .fs-open class that our
           custom JS toggles. */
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
                box-shadow: 0 0 28px rgba(15, 23, 42, 0.30) !important;
            }
            section[data-testid="stSidebar"].fs-open {
                transform: translateX(0) !important;
            }
        }

        /* Dim backdrop shown behind the drawer while it's open (mobile only) */
        #fs-sidebar-backdrop {
            position: fixed;
            inset: 0;
            background: rgba(15, 23, 42, 0.45);
            z-index: 999998;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.25s ease;
        }
        #fs-sidebar-backdrop.fs-show {
            opacity: 1;
            pointer-events: auto;
        }

        /* Custom hamburger button — only element the user interacts with
           to open/close the sidebar on mobile. Morphs into an X when open. */
        #fs-hamburger-btn {
            position: fixed;
            top: 14px;
            left: 14px;
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background: #1E3A5F;
            border: none;
            display: none;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 12px rgba(30, 58, 95, 0.32);
            z-index: 1000001;
            cursor: pointer;
            padding: 0;
        }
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

        section[data-testid="stSidebar"]::-webkit-scrollbar,
        section[data-testid="stSidebar"] *::-webkit-scrollbar {
            width: 0px;
            display: none;
        }

        section[data-testid="stSidebar"] .block-container,
        div[data-testid="stSidebarUserContent"] {
            padding: 8px 14px !important;
            box-sizing: border-box !important;
        }

        /* Sidebar is a fixed-width column pinned to the viewport's left
           edge, so the footer is pinned straight to the viewport with
           position:fixed instead of depending on any ancestor's height. */
        .fs-sb {
            display: flex;
            flex-direction: column;
            padding-bottom: 84px;
            box-sizing: border-box;
        }
        .fs-sb-footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 272px;
            box-sizing: border-box;
            background: #F7F9FC;
            border-top: 1px solid #E7EBF1;
            padding: 14px 20px 18px 20px !important;
            z-index: 999;
        }
        @media (max-width: 768px) {
            .fs-sb-footer {
                width: min(80vw, 300px);
            }
        }

        .fs-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 6px 14px 6px;
            border-bottom: 1px solid #E7EBF1;
            margin-bottom: 14px;
            flex: 0 0 auto;
        }
        .fs-brand-icon {
            flex: 0 0 auto;
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: linear-gradient(135deg, #1E3A5F 0%, #2E5484 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 12px rgba(30, 58, 95, 0.28);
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
            color: #1E3A5F;
            line-height: 1.25;
            margin: 0;
            white-space: nowrap;
        }
        .fs-brand-subtitle {
            font-size: 9px !important;
            font-weight: 400;
            color: #8A96A8;
            line-height: 1.3;
            margin: 1px 0 0 0;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .fs-nav {
            display: flex;
            flex-direction: column;
            gap: 3px;
            margin-bottom: 16px;
            flex: 0 0 auto;
        }
        .fs-nav-section-label {
            font-size: 10.5px;
            font-weight: 600;
            color: #A7B1C0;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            padding: 6px 10px 8px 10px;
            margin: 0;
        }
        .fs-nav-item {
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 9px 12px;
            border-radius: 10px;
            color: #4B5768;
            font-size: 13.5px;
            font-weight: 500;
            text-decoration: none;
            cursor: pointer;
            border: 1px solid transparent;
            transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
        }
        .fs-nav-item .fs-nav-icon {
            display: flex;
            align-items: center;
            justify-content: center;
            flex: 0 0 auto;
            color: #8A96A8;
            transition: color 0.15s ease;
        }
        .fs-nav-item:hover {
            background: #EEF2F8;
            color: #1E3A5F;
        }
        .fs-nav-item:hover .fs-nav-icon {
            color: #1E3A5F;
        }
        .fs-nav-item.active {
            background: #E7EEF9;
            color: #1E3A5F;
            font-weight: 600;
            border-color: #D6E1F2;
        }
        .fs-nav-item.active .fs-nav-icon {
            color: #1E3A5F;
        }

        .fs-sb-footer-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 8px;
        }
        .fs-version-badge {
            display: inline-flex;
            align-items: center;
            font-size: 11px;
            font-weight: 600;
            color: #1E3A5F;
            background: #E7EEF9;
            border: 1px solid #D6E1F2;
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
            color: #8A96A8;
            white-space: nowrap;
        }
        .fs-sb-footer-ai svg { color: #2E5484; }

        @media (max-height: 700px) {
            .fs-brand { padding-bottom: 12px; margin-bottom: 8px; }
            .fs-nav-item { padding: 7px 12px; }
            .fs-sb-footer { padding-top: 10px; }
        }

        .fs-footer {
            text-align: center;
            color: #9AA5B5;
            font-size: 12.5px;
            margin-top: 36px;
            padding-top: 18px;
            border-top: 1px solid #E4E9F0;
        }

        /* ==========================================================
           RESPONSIVE LAYER — tablet & mobile
           ========================================================== */

        /* Force Streamlit's column rows to stack vertically on narrow
           viewports, regardless of Streamlit's own default breakpoint,
           so KPI cards / policy-incident / claim-amount rows never
           get squeezed side-by-side on small screens. */
        @media (max-width: 768px) {
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                row-gap: 14px !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                width: 100% !important;
                min-width: 100% !important;
                flex: 1 1 100% !important;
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
                padding: 12px 16px;
                border-radius: 14px;
                gap: 12px;
            }
            .fs-navbar-icon {
                width: 38px;
                height: 38px;
                min-width: 38px;
                border-radius: 10px;
            }
            .fs-navbar-title {
                font-size: 17px;
            }
            .fs-navbar-subtitle {
                font-size: 11.5px;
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
        }

        /* Slightly narrower gutters on the incident card's paired
           sliders/selects when tablet-width, before full mobile stack. */
        @media (max-width: 900px) {
            .card-pad {
                padding: 16px 18px 20px 18px;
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
    Streamlit's native collapse control, which is hidden everywhere.
    This avoids relying on Streamlit's own click handling, which is
    what made the native toggle unreliable."""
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

                // Auto-close the drawer if the viewport grows into
                // desktop size while it happens to be open.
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
            // Streamlit reruns can recreate the sidebar <section> node;
            // re-check periodically so our listeners/classes stay attached.
            setInterval(init, 800);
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
        status_bg = "#F59E0B" if model_loaded else "#94A3B8"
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


def predict_fraud(inputs, model, encoders):
    if model is not None:
        try:
            return model_based_score(inputs, model, encoders)
        except Exception:
            return rule_based_score(inputs)
    return rule_based_score(inputs)


def render_result(score, reasons):
    is_high = score >= 0.5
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
        reco_color = "#7A5B1E" if is_high else "#235C3E"
        st.markdown(
            f"""
            <div style="margin-top:18px;">
                <div class="conf-label">Recommendation</div>
                <div class="reco-box {tone}">
                    <span style="display:flex;">{icon_svg("clipboard_check", size=16, color=reco_color)}</span>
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
                <div class="section-title" style="justify-content:center;">{icon_svg("shield_search", size=20, color="#1E3A5F")}Prediction Result</div>
                <p style="color:#A0AAB8; font-size:13.5px; margin-top:14px;">
                    Fill in the claim details and click<br><b>Predict Fraud</b> to see the risk assessment here.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar():
    nav_items = [
        ("layout", "Dashboard", True),
        ("database", "Claims History", False),
        ("target", "Analytics", False),
        ("settings", "Settings", False),
    ]

    nav_html = "".join(
        f'<div class="fs-nav-item{" active" if is_active else ""}">'
        f'<span class="fs-nav-icon">{icon_svg(icon, size=17)}</span>'
        f'<span>{label}</span>'
        f'</div>'
        for icon, label, is_active in nav_items
    )

    sidebar_html = (
        '<div class="fs-sb">'
        '<div class="fs-brand">'
        f'<div class="fs-brand-icon">{icon_svg("shield_check", size=19, color="#FFFFFF")}</div>'
        '<div class="fs-brand-text">'
        '<p class="fs-brand-title">FraudShield AI</p>'
        '<p class="fs-brand-subtitle">Insurance Fraud Detection</p>'
        '</div>'
        '</div>'
        f'<div class="fs-nav">{nav_html}</div>'
        '<div class="fs-sb-footer">'
        '<div class="fs-sb-footer-row">'
        '<span class="fs-version-badge">v1.0</span>'
        f'<span class="fs-sb-footer-ai">{icon_svg("sparkles", size=13)}smart prediction system</span>'
        '</div>'
        '</div>'
        '</div>'
    )

    with st.sidebar:
        st.markdown(sidebar_html, unsafe_allow_html=True)


def main():
    inject_css()
    render_sidebar_drawer_controller()
    render_sidebar()
    render_navbar()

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

    if predict_clicked:
        all_inputs = {**policy_inputs, **incident_inputs, **claim_inputs}
        score, reasons = predict_fraud(all_inputs, model, encoders)
        st.session_state["fs_result"] = (score, reasons)

    if "fs_result" in st.session_state:
        score, reasons = st.session_state["fs_result"]
        render_result(score, reasons)
    else:
        render_result_placeholder()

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