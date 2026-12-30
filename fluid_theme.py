import os
import base64
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _get_bg_data_uri():
    for fname in ("hud_bg.png", "hud_bg.jpg", "hud_bg.jpeg", "hud_bg.webp"):
        fpath = os.path.join(BASE_DIR, fname)
        if os.path.exists(fpath):
            ext = os.path.splitext(fname)[1].lstrip(".").lower()
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
            with open(fpath, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/{mime};base64,{b64}"
    return ""

def apply_fluid_theme():
    bg_uri = _get_bg_data_uri()
    bg_layer = (
        f'linear-gradient(rgba(4, 8, 18, 0.52), rgba(4, 8, 18, 0.72)), url("{bg_uri}")'
        if bg_uri
        else "radial-gradient(circle at 50% 42%, rgba(56, 189, 248, 0.14) 0%, transparent 60%)"
    )

    st.markdown(f"""<style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: #040812 !important;
        background-image: {bg_layer} !important;
        background-size: cover !important;
        background-position: center 35% !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
        color: #f1f5f9 !important;
    }}
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none !important; }}
    header[data-testid="stHeader"] {{ background: transparent !important; }}
    .block-container {{ max-width: 860px !important; padding-top: 1.5rem !important; padding-bottom: 6.5rem !important; }}
    [data-testid="stChatMessage"] {{
        background: rgba(6, 12, 26, 0.78) !important;
        backdrop-filter: blur(14px) !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.6) !important;
        border-radius: 14px !important;
        padding: 14px 18px !important;
        margin-bottom: 12px !important;
        transition: border-color 0.2s ease, transform 0.2s ease !important;
    }}
    [data-testid="stChatMessage"]:hover {{
        border-color: rgba(250, 204, 21, 0.65) !important;
        transform: translateY(-1px) !important;
    }}
    [data-testid="stBottom"], [data-testid="stBottom"] > div {{ background: transparent !important; }}
    [data-testid="stBottom"] > div {{ max-width: 860px !important; margin: 0 auto !important; }}
    [data-testid="stChatInput"] {{
        background: rgba(6, 12, 26, 0.88) !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(56, 189, 248, 0.38) !important;
        border-radius: 14px !important;
    }}
    [data-testid="stChatInput"]:focus-within {{
        border-color: #facc15 !important;
        box-shadow: 0 0 0 2px rgba(250, 204, 21, 0.24) !important;
    }}
    
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        display: flex !important;
        flex-direction: column !important;
        min-height: calc(100vh - 6rem) !important; padding-bottom: 24px !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div:first-child {{
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {{
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] > div:last-child {{
        margin-top: auto !important;
        padding-top: 10px !important; padding-bottom: 18px !important;
        border-top: 1px solid rgba(56, 189, 248, 0.22) !important;
    }}
    section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div:first-child {{
        background: linear-gradient(180deg, rgba(5, 10, 22, 0.86) 0%, rgba(3, 6, 15, 0.94) 100%) !important;
        backdrop-filter: blur(18px) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.26) !important;
        box-shadow: 6px 0 28px rgba(0, 0, 0, 0.55) !important;
        min-width: 0px !important;
        max-width: 315px !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] {{
        background: linear-gradient(135deg, rgba(14, 116, 144, 0.42) 0%, rgba(15, 23, 42, 0.92) 100%) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(34, 211, 238, 0.55) !important;
        box-shadow: 0 4px 16px rgba(0, 212, 255, 0.16), inset 0 0 12px rgba(56, 189, 248, 0.1) !important;
        border-radius: 11px !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 10px 14px !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"] {{
        background: rgba(15, 23, 42, 0.35) !important;
        color: #cbd5e1 !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 8px 12px !important;
        transition: all 0.18s ease !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"]:hover {{
        background: rgba(56, 189, 248, 0.12) !important;
        border-color: rgba(250, 204, 21, 0.45) !important;
        color: #ffffff !important;
    }}

    @media (max-width: 768px) {{
        .block-container {{ padding: 0.75rem 0.75rem 6rem 0.75rem !important; }}
        div[data-testid="stHorizontalBlock"]:first-of-type {{
            flex-wrap: wrap !important;
            gap: 6px !important;
        }}
        div[data-testid="stHorizontalBlock"]:first-of-type > div {{
            min-width: 46% !important;
            flex: 1 1 46% !important;
        }}
        div[data-testid="stHorizontalBlock"]:first-of-type button,
        div[data-testid="stHorizontalBlock"]:first-of-type a[data-testid="stBaseLinkButton-secondary"] {{
            min-height: 42px !important;
            padding: 8px 10px !important;
            font-size: 13.5px !important;
        }}
    }}

    @media (min-width: 769px) {{ section[data-testid="stSidebar"] {{ min-width: 295px !important; max-width: 315px !important; }} }}
    @media (max-width: 768px) {{ section[data-testid="stSidebar"] {{ width: 82vw !important; max-width: 300px !important; }} }}
    
    @media (max-width: 768px) {{
        section[data-testid="stSidebar"][aria-expanded="false"] {{ display: none !important; width: 0px !important; min-width: 0px !important; pointer-events: none !important; }}
        section[data-testid="stSidebar"][aria-expanded="true"] {{ width: 82vw !important; max-width: 300px !important; z-index: 99999 !important; }}
        [data-testid="stAppViewContainer"] {{ overflow-x: hidden !important; width: 100vw !important; }}
        div[data-testid="stHorizontalBlock"]:first-of-type {{ flex-wrap: wrap !important; justify-content: center !important; gap: 6px !important; }}
        div[data-testid="stHorizontalBlock"]:first-of-type > div {{ flex: 1 1 45% !important; min-width: 45% !important; max-width: 48% !important; }}
    }}
    
    :root {{
        --myai-bg: #040812;
        --myai-glass: rgba(8, 15, 32, 0.86);
        --myai-cyan: #22d3ee;
        --myai-amber: #f59e0b;
        --myai-text: #f8fafc;
        --myai-radius: 13px;
        --myai-ease: cubic-bezier(0.22, 1, 0.36, 1);
    }}
    [data-testid="stChatMessage"] {{
        content-visibility: auto;
        contain-intrinsic-size: 1px 140px;
    }}
    button, a[data-testid="stBaseLinkButton-secondary"] {{
        transition: transform 0.14s var(--myai-ease), box-shadow 0.18s ease, border-color 0.18s ease !important;
    }}
    button:active, a[data-testid="stBaseLinkButton-secondary"]:active {{
        transform: scale(0.96) !important;
        box-shadow: 0 0 18px rgba(34, 211, 238, 0.45) !important;
    }}
    </style>""", unsafe_allow_html=True)