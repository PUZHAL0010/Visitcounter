"""Full-screen Dark Navy AI Surveillance theme for KatoVision Streamlit UI."""
import streamlit as st

PALETTE = {
    "bg": "#0B1220",
    "sidebar": "#111827",
    "panel": "#172033",
    "primary": "#2563EB",
    "light_blue": "#60A5FA",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "white": "#F8FAFC",
    "secondary": "#94A3B8",
    "border": "#263449",
}


def apply_theme(high_contrast: bool = False, reduced_motion: bool = False) -> None:
    p = dict(PALETTE)
    if high_contrast:
        p.update({
            "bg": "#000000",
            "sidebar": "#0A0A0A",
            "panel": "#111111",
            "primary": "#0284C7",
            "light_blue": "#38BDF8",
            "white": "#FFFFFF",
            "secondary": "#E2E8F0",
            "border": "#FFFFFF",
        })
    motion_css = "* { transition: none !important; animation: none !important; }" if reduced_motion else ""
    st.markdown(
        f"""
        <style>
        {motion_css}
        .stApp {{
            background-color: {p["bg"]};
            color: {p["white"]};
        }}
        *:focus-visible {{
            outline: 3px solid {p["light_blue"]} !important;
            outline-offset: 2px !important;
        }}
        .block-container {{
            padding-top: 2.8rem;
            padding-bottom: 1.2rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
            max-width: 100%;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {p["sidebar"]};
            border-right: 1px solid {p["border"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: {p["white"]} !important;
        }}
        h1, h2, h3, h4, p, label, span {{
            color: {p["white"]};
        }}
        div[data-testid="stMetric"] {{
            background-color: {p["panel"]};
            border: 1px solid {p["border"]};
            border-top: 3px solid {p["primary"]};
            border-radius: 8px;
            padding: 10px 12px;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {p["secondary"]} !important;
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        div[data-testid="stMetricValue"] {{
            color: {p["white"]} !important;
            font-size: 1.35rem !important;
            font-weight: 700 !important;
        }}
        .stButton > button {{
            background-color: {p["primary"]};
            color: {p["white"]} !important;
            border: 1px solid {p["light_blue"]};
            border-radius: 6px;
            font-weight: 600;
        }}
        .stButton > button:disabled {{
            background-color: {p["panel"]};
            color: {p["secondary"]} !important;
            border-color: {p["border"]};
        }}
        .kato-header {{
            background-color: {p["panel"]};
            border: 1px solid {p["border"]};
            border-left: 4px solid {p["primary"]};
            border-radius: 8px;
            padding: 12px 18px;
            margin-bottom: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .kato-badge-ok {{
            background-color: rgba(34, 197, 94, 0.16);
            color: {p["success"]};
            border: 1px solid {p["success"]};
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .kato-badge-warn {{
            background-color: rgba(245, 158, 11, 0.16);
            color: {p["warning"]};
            border: 1px solid {p["warning"]};
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .kato-panel {{
            background-color: {p["panel"]};
            border: 1px solid {p["border"]};
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
