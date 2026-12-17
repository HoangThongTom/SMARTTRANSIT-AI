"""
SmartTransit AI — Design system cho Streamlit dashboard.
Tông màu, CSS, thẻ HTML và style biểu đồ Plotly dùng chung cho các trang.
"""

import html as html_lib

import streamlit as st

# ─────────────────────────────────────────────────────────────
# DESIGN TOKENS
# ─────────────────────────────────────────────────────────────
BG = "#060b18"
SURFACE = "#0c1526"
SURFACE_2 = "#101d33"
BORDER = "rgba(125, 180, 255, 0.14)"
TEXT = "#e8f0ff"
MUTED = "#8ba3c7"
CYAN = "#22d3ee"
BLUE = "#3b82f6"

LEVEL_LABELS = {0: "Thông thoáng", 1: "Chậm", 2: "Kẹt nhẹ", 3: "Kẹt nặng"}
LEVEL_COLORS = {0: "#2dd4a7", 1: "#fbbf24", 2: "#fb923c", 3: "#fb5b6b"}
LEVEL_SOFT = {
    0: "rgba(45, 212, 167, 0.14)",
    1: "rgba(251, 191, 36, 0.14)",
    2: "rgba(251, 146, 60, 0.14)",
    3: "rgba(251, 91, 107, 0.14)",
}

WEATHER_LABELS = {
    "clear": "Nắng",
    "rain": "Mưa nhẹ",
    "heavy_rain": "Mưa lớn",
    "fog": "Sương mù",
}
WEATHER_ICONS = {"clear": "☀️", "rain": "🌧️", "heavy_rain": "⛈️", "fog": "🌫️"}

DOW_NAMES = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
DOW_SHORT = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]

FONT_SANS = "'Be Vietnam Pro', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Consolas', monospace"


# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Be Vietnam Pro', 'Segoe UI', sans-serif;
}

.stApp {
    font-family: 'Be Vietnam Pro', 'Segoe UI', sans-serif !important;
    background:
        radial-gradient(1100px 520px at 8% -12%, rgba(37, 99, 235, 0.22), transparent 62%),
        radial-gradient(900px 480px at 96% -6%, rgba(34, 211, 238, 0.13), transparent 58%),
        radial-gradient(700px 420px at 50% 110%, rgba(14, 165, 233, 0.07), transparent 60%),
        #060b18;
    color: #e8f0ff;
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    visibility: hidden;
    height: 0;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * {
    font-family: 'Be Vietnam Pro', 'Segoe UI', sans-serif;
}

.block-container {
    padding: 1.5rem 2rem 3rem 2rem;
    max-width: 1560px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081226 0%, #060e1d 100%);
    border-right: 1px solid rgba(125, 180, 255, 0.10);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #c7d7f0; }

.brand { display: flex; align-items: center; gap: 0.75rem; padding: 0.1rem 0.15rem 0.6rem; }
.brand-mark {
    width: 42px; height: 42px; border-radius: 12px; flex: 0 0 42px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #2563eb 0%, #22d3ee 100%);
    color: #ffffff;
    box-shadow: 0 10px 24px -8px rgba(34, 211, 238, 0.65);
}
.brand-title { font-size: 1.02rem; font-weight: 800; color: #f4f9ff; letter-spacing: 0.02em; line-height: 1.2; }
.brand-title span { color: #22d3ee; }
.brand-sub { font-size: 0.68rem; color: #7f98bd; letter-spacing: 0.08em; text-transform: uppercase; }

.side-label {
    font-size: 0.64rem; font-weight: 700; letter-spacing: 0.16em;
    text-transform: uppercase; color: #6f88ad; margin: 1.1rem 0.15rem 0.45rem;
}

.status-chip {
    display: flex; align-items: center; gap: 0.5rem;
    padding: 0.5rem 0.7rem; border-radius: 10px;
    font-size: 0.78rem; font-weight: 600;
    background: rgba(10, 20, 38, 0.7);
    border: 1px solid rgba(125, 180, 255, 0.12);
    color: #c7d7f0;
}
.status-chip i {
    width: 8px; height: 8px; border-radius: 50%; display: inline-block;
}
.status-chip.ok i { background: #2dd4a7; box-shadow: 0 0 10px #2dd4a7; }
.status-chip.bad i { background: #fb5b6b; box-shadow: 0 0 10px #fb5b6b; }
.status-chip.bad { color: #ffb4bc; }

/* Sidebar navigation (Streamlit radio) */
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.15rem; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    display: flex; align-items: center; gap: 0.5rem;
    width: 100%; margin: 0 0 0.22rem 0;
    padding: 0.58rem 0.75rem;
    border-radius: 10px;
    border: 1px solid transparent;
    background: transparent;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(56, 189, 248, 0.08);
    border-color: rgba(56, 189, 248, 0.16);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.42), rgba(34, 211, 238, 0.14));
    border-color: rgba(56, 189, 248, 0.42);
    box-shadow: inset 3px 0 0 #22d3ee, 0 8px 22px -14px rgba(0, 0, 0, 0.8);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-size: 0.88rem; font-weight: 600; color: #b9cbe6; margin: 0;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #ffffff;
}

/* Sidebar legend */
.legend-box {
    display: flex; flex-direction: column; gap: 0.4rem;
    padding: 0.7rem 0.75rem; border-radius: 12px;
    background: rgba(10, 20, 38, 0.55);
    border: 1px solid rgba(125, 180, 255, 0.10);
}
.legend-row { display: flex; align-items: center; gap: 0.5rem; font-size: 0.76rem; color: #b9cbe6; }
.legend-row i { width: 9px; height: 9px; border-radius: 3px; display: inline-block; }
.legend-row span { margin-left: auto; color: #7f98bd; font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; }

.side-foot {
    margin-top: 1rem; padding-top: 0.75rem;
    border-top: 1px solid rgba(125, 180, 255, 0.10);
    font-size: 0.68rem; color: #62799d; line-height: 1.5;
}

/* ── Page header ── */
.page-head {
    display: flex; justify-content: space-between; align-items: flex-end;
    gap: 1rem; flex-wrap: wrap; margin-bottom: 1.2rem;
}
.eyebrow {
    font-size: 0.66rem; font-weight: 700; letter-spacing: 0.2em;
    text-transform: uppercase; color: #22d3ee; margin-bottom: 0.3rem;
}
.page-head .page-title {
    font-size: 1.78rem; font-weight: 800; letter-spacing: -0.02em;
    color: #f4f9ff; margin: 0; line-height: 1.2;
}
.page-head p { margin: 0.35rem 0 0; color: #8ba3c7; font-size: 0.88rem; max-width: 760px; }
.chip-row { display: flex; gap: 0.45rem; flex-wrap: wrap; align-items: center; }
.chip {
    display: inline-flex; align-items: center; gap: 0.45rem;
    padding: 0.32rem 0.65rem; border-radius: 999px;
    font-size: 0.72rem; font-weight: 600; color: #c7d7f0;
    background: rgba(12, 21, 38, 0.72);
    border: 1px solid rgba(125, 180, 255, 0.16);
    white-space: nowrap;
}
.chip i { width: 7px; height: 7px; border-radius: 50%; background: #22d3ee; box-shadow: 0 0 8px #22d3ee; display: inline-block; }
.chip.ok i { background: #2dd4a7; box-shadow: 0 0 8px #2dd4a7; }

/* ── KPI cards ── */
.kpi {
    position: relative; overflow: hidden;
    background: linear-gradient(180deg, rgba(17, 31, 54, 0.86), rgba(9, 17, 32, 0.78));
    border: 1px solid rgba(125, 180, 255, 0.13);
    border-radius: 16px; padding: 0.95rem 1.05rem 0.9rem 1.15rem;
    box-shadow: 0 22px 45px -34px rgba(0, 0, 0, 0.95);
    height: 100%;
}
.kpi::after {
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
    background: var(--accent, #22d3ee);
    box-shadow: 0 0 18px var(--accent, #22d3ee);
}
.kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; }
.kpi-label {
    font-size: 0.66rem; font-weight: 700; letter-spacing: 0.13em;
    text-transform: uppercase; color: #8ba3c7;
}
.kpi-icon {
    width: 30px; height: 30px; border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    color: var(--accent, #22d3ee);
    background: var(--accent-soft, rgba(34, 211, 238, 0.12));
    border: 1px solid rgba(125, 180, 255, 0.12);
}
.kpi-value {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 1.72rem; font-weight: 600; color: #f4f9ff;
    line-height: 1.15; margin-top: 0.4rem; letter-spacing: -0.02em;
}
.kpi-value .unit { font-size: 0.82rem; font-weight: 500; color: #8ba3c7; margin-left: 0.3rem; font-family: 'Be Vietnam Pro', sans-serif; }
.kpi-sub { font-size: 0.74rem; color: #8ba3c7; margin-top: 0.28rem; }

/* ── Glass panels (st.container(border=True)) ── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(16, 29, 51, 0.74), rgba(9, 18, 34, 0.66)) !important;
    border: 1px solid rgba(125, 180, 255, 0.14) !important;
    border-radius: 16px !important;
    padding: 0.2rem 0.25rem;
    box-shadow: 0 30px 60px -44px rgba(0, 0, 0, 0.95);
    backdrop-filter: blur(10px);
}
[data-testid="stVerticalBlockBorderWrapper"] > div { gap: 0.5rem; }

[data-testid="stForm"] {
    background: linear-gradient(180deg, rgba(16, 29, 51, 0.74), rgba(9, 18, 34, 0.66));
    border: 1px solid rgba(125, 180, 255, 0.14);
    border-radius: 16px;
    padding: 1.2rem 1.3rem;
    box-shadow: 0 30px 60px -44px rgba(0, 0, 0, 0.95);
    backdrop-filter: blur(10px);
}

.panel-title {
    display: flex; justify-content: space-between; align-items: center;
    gap: 0.75rem; margin: 0.15rem 0 0.35rem;
}
.panel-title .panel-h {
    font-size: 0.95rem; font-weight: 700; color: #e8f0ff; margin: 0;
    letter-spacing: 0; text-transform: none;
}
.panel-title .panel-meta {
    font-size: 0.68rem; color: #8ba3c7; letter-spacing: 0.05em;
    text-transform: uppercase; font-weight: 600;
}

/* ── Pills / status ── */
.pill {
    display: inline-flex; align-items: center; gap: 0.38rem;
    padding: 0.2rem 0.58rem; border-radius: 999px;
    font-size: 0.7rem; font-weight: 700; border: 1px solid;
    white-space: nowrap; letter-spacing: 0.01em;
}
.pill i { width: 6px; height: 6px; border-radius: 50%; background: currentColor; box-shadow: 0 0 8px currentColor; display: inline-block; }
.pill.l0 { color: #2dd4a7; background: rgba(45, 212, 167, 0.10); border-color: rgba(45, 212, 167, 0.34); }
.pill.l1 { color: #fbbf24; background: rgba(251, 191, 36, 0.10); border-color: rgba(251, 191, 36, 0.34); }
.pill.l2 { color: #fb923c; background: rgba(251, 146, 60, 0.10); border-color: rgba(251, 146, 60, 0.34); }
.pill.l3 { color: #fb5b6b; background: rgba(251, 91, 107, 0.12); border-color: rgba(251, 91, 107, 0.38); }

/* ── Road list ── */
.road-list {
    display: flex; flex-direction: column; gap: 0.4rem;
    max-height: 552px; overflow-y: auto; padding-right: 0.25rem;
}
.road-row {
    display: flex; justify-content: space-between; align-items: center;
    gap: 0.55rem; padding: 0.55rem 0.7rem; border-radius: 10px;
    background: rgba(9, 18, 34, 0.62);
    border: 1px solid rgba(125, 180, 255, 0.08);
}
.road-name { font-weight: 600; font-size: 0.84rem; color: #e8f0ff; display: block; line-height: 1.3; }
.road-meta {
    font-size: 0.69rem; color: #8ba3c7;
    font-family: 'JetBrains Mono', monospace; margin-top: 0.12rem; display: block;
}

/* ── Rank list (hotspots) ── */
.rank-list { display: flex; flex-direction: column; gap: 0.42rem; }
.rank-row {
    display: grid; grid-template-columns: 34px 1fr auto 76px;
    align-items: center; gap: 0.75rem;
    padding: 0.6rem 0.75rem; border-radius: 11px;
    background: rgba(9, 18, 34, 0.62);
    border: 1px solid rgba(125, 180, 255, 0.08);
}
.rank-row.head {
    background: transparent; border: none; padding: 0 0.75rem 0.1rem;
    font-size: 0.64rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #6f88ad;
}
.rank-num {
    width: 28px; height: 28px; border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; font-weight: 600;
    color: var(--c, #22d3ee);
    background: var(--soft, rgba(34, 211, 238, 0.1));
    border: 1px solid rgba(125, 180, 255, 0.14);
}
.rank-speed {
    text-align: right; font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem; font-weight: 600; color: #e8f0ff;
}
.rank-speed span { font-size: 0.64rem; color: #8ba3c7; margin-left: 0.2rem; font-family: 'Be Vietnam Pro', sans-serif; }

/* ── Info list / model stats ── */
.stat-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; }
.stat-box {
    background: rgba(9, 18, 34, 0.62);
    border: 1px solid rgba(125, 180, 255, 0.09);
    border-radius: 12px; padding: 0.7rem 0.8rem;
}
.stat-box .s-label {
    font-size: 0.64rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #8ba3c7;
}
.stat-box .s-value {
    font-family: 'JetBrains Mono', monospace; font-size: 1.25rem;
    font-weight: 600; color: #f4f9ff; margin-top: 0.2rem; line-height: 1.2;
}
.stat-box .s-sub { font-size: 0.7rem; color: #8ba3c7; margin-top: 0.15rem; }

.info-list { display: flex; flex-direction: column; gap: 0.55rem; }
.info-row {
    display: flex; justify-content: space-between; gap: 1rem;
    padding: 0.52rem 0.7rem; border-radius: 10px;
    background: rgba(9, 18, 34, 0.55);
    border: 1px solid rgba(125, 180, 255, 0.07);
    font-size: 0.8rem;
}
.info-row span { color: #8ba3c7; }
.info-row strong { color: #e8f0ff; font-weight: 600; text-align: right; }

/* ── Result hero (prediction / vision) ── */
.result-hero {
    display: flex; justify-content: space-between; align-items: center;
    gap: 1rem; flex-wrap: wrap;
    padding: 1.1rem 1.3rem; border-radius: 16px; margin: 0.35rem 0 0.85rem;
    background: linear-gradient(135deg, var(--soft, rgba(34, 211, 238, 0.14)), rgba(9, 18, 34, 0.75) 70%);
    border: 1px solid rgba(125, 180, 255, 0.16);
    border-left: 4px solid var(--c, #22d3ee);
    box-shadow: 0 26px 55px -40px rgba(0, 0, 0, 0.95);
}
.result-label {
    font-size: 1.55rem; font-weight: 800; letter-spacing: -0.01em;
    color: var(--c, #e8f0ff); line-height: 1.2; margin-top: 0.15rem;
}
.result-reco { font-size: 0.84rem; color: #c7d7f0; margin-top: 0.3rem; max-width: 680px; }
.result-metrics { display: flex; gap: 0.6rem; flex-wrap: wrap; }
.rm {
    min-width: 128px; padding: 0.6rem 0.8rem; border-radius: 12px;
    background: rgba(9, 18, 34, 0.7);
    border: 1px solid rgba(125, 180, 255, 0.12);
}
.rm span {
    display: block; font-size: 0.63rem; font-weight: 700;
    letter-spacing: 0.1em; text-transform: uppercase; color: #8ba3c7;
}
.rm strong {
    display: block; font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem; color: #f4f9ff; margin-top: 0.2rem;
}

/* ── Streamlit widgets ── */
[data-baseweb="select"] > div {
    background: rgba(10, 20, 38, 0.82) !important;
    border-color: rgba(125, 180, 255, 0.18) !important;
    border-radius: 10px !important;
    color: #e8f0ff !important;
}
[data-baseweb="select"] svg { fill: #8ba3c7; }
[data-baseweb="popover"] [data-baseweb="menu"],
[data-baseweb="popover"] ul {
    background: #0c1526 !important;
    border: 1px solid rgba(125, 180, 255, 0.16) !important;
}
[data-baseweb="popover"] li { color: #c7d7f0 !important; }
[data-baseweb="popover"] li:hover { background: rgba(56, 189, 248, 0.12) !important; }

[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background: rgba(10, 20, 38, 0.82) !important;
    color: #e8f0ff !important;
    border-color: rgba(125, 180, 255, 0.18) !important;
}

.stButton > button, [data-testid="stFormSubmitButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #2563eb 0%, #06b6d4 100%);
    color: #ffffff;
    border: 1px solid rgba(125, 211, 252, 0.45);
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1rem;
    letter-spacing: 0.01em;
    box-shadow: 0 12px 26px -12px rgba(14, 165, 233, 0.75);
    transition: transform 0.12s ease, filter 0.12s ease;
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.08);
    border-color: rgba(125, 211, 252, 0.85);
    color: #ffffff;
}
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active {
    transform: translateY(1px);
}
[data-testid="stSidebar"] .stButton > button {
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.28);
    color: #cfe9ff;
    box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(56, 189, 248, 0.18);
    border-color: rgba(56, 189, 248, 0.5);
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: rgba(10, 20, 38, 0.7) !important;
    border: 1px dashed rgba(56, 189, 248, 0.35) !important;
    border-radius: 14px !important;
    padding: 0.9rem 1rem !important;
}
[data-testid="stFileUploader"] section button {
    background: rgba(56, 189, 248, 0.12) !important;
    border: 1px solid rgba(56, 189, 248, 0.32) !important;
    color: #cfe9ff !important;
    box-shadow: none !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: rgba(125, 180, 255, 0.16); }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stSpinner"] { color: #22d3ee; }

/* Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(125, 180, 255, 0.18); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: rgba(125, 180, 255, 0.32); }

@media (max-width: 900px) {
    .block-container { padding: 1.1rem 1rem 2rem 1rem; }
    .page-head .page-title { font-size: 1.4rem; }
    .stat-grid { grid-template-columns: 1fr; }
    .rank-row { grid-template-columns: 30px 1fr auto; }
    .rank-speed { display: none; }
}
"""


# ─────────────────────────────────────────────────────────────
# ICONS (inline SVG, lucide-style)
# ─────────────────────────────────────────────────────────────
_ICON_PATHS = {
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "map": '<polygon points="1 6 1 22 8 13 16 22 23 6 8 2 1 6"/><line x1="8" y1="2" x2="8" y2="13"/><line x1="16" y1="13" x2="16" y2="22"/>',
    "chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/>',
    "pin": '<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/>',
    "camera": '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "car": '<path d="M5 17h14v-5l-2-5H7l-2 5v5z"/><circle cx="7.5" cy="17.5" r="1.5"/><circle cx="16.5" cy="17.5" r="1.5"/>',
    "route": '<circle cx="6" cy="19" r="3"/><path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15"/><circle cx="18" cy="5" r="3"/>',
}


def icon(name: str, size: int = 16) -> str:
    path = _ICON_PATHS.get(name, _ICON_PATHS["activity"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{path}</svg>'
    )


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def esc(value) -> str:
    return html_lib.escape(str(value if value is not None else ""))


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    value = (hex_color or "#22d3ee").lstrip("#")
    if len(value) != 6:
        return f"rgba(34, 211, 238, {alpha})"
    r, g, b = int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str, chips=None) -> None:
    chips_html = "".join(chips or [])
    st.markdown(
        f"""
<div class="page-head">
  <div>
    <div class="eyebrow">{eyebrow}</div>
    <div class="page-title">{title}</div>
    <p>{subtitle}</p>
  </div>
  <div class="chip-row">{chips_html}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def chip(text: str, dot: bool = True, tone: str = "") -> str:
    dot_html = "<i></i>" if dot else ""
    return f'<span class="chip {tone}">{dot_html}{text}</span>'


def pill(level: int, label: str = None) -> str:
    lvl = level if level in LEVEL_COLORS else 0
    text = label if label else LEVEL_LABELS.get(lvl, "")
    return f'<span class="pill l{lvl}"><i></i>{esc(text)}</span>'


def kpi_card(label: str, value: str, sub: str = "", color: str = CYAN,
             icon_name: str = "activity", unit: str = "") -> str:
    soft = hex_to_rgba(color, 0.13)
    unit_html = f'<span class="unit">{esc(unit)}</span>' if unit else ""
    return f"""
<div class="kpi" style="--accent:{color}; --accent-soft:{soft}">
  <div class="kpi-top">
    <span class="kpi-label">{label}</span>
    <span class="kpi-icon">{icon(icon_name, 15)}</span>
  </div>
  <div class="kpi-value">{value}{unit_html}</div>
  <div class="kpi-sub">{sub}</div>
</div>
"""


def panel_title(title: str, meta: str = "") -> None:
    st.markdown(
        f'<div class="panel-title"><span class="panel-h">{title}</span><span class="panel-meta">{meta}</span></div>',
        unsafe_allow_html=True,
    )


def glass_panel():
    """Container kiểu kính mờ (dùng cho chart / widget Streamlit bên trong)."""
    return st.container(border=True)


# ─────────────────────────────────────────────────────────────
# PLOTLY STYLING
# ─────────────────────────────────────────────────────────────
def style_figure(fig, title: str = None, height: int = 320, legend: bool = False):
    axis_base = dict(
        gridcolor="rgba(125, 180, 255, 0.10)",
        linecolor="rgba(125, 180, 255, 0.16)",
        zerolinecolor="rgba(125, 180, 255, 0.12)",
        tickfont=dict(color=MUTED, size=11),
        title_font=dict(color=MUTED, size=12),
    )
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Be Vietnam Pro, Segoe UI, sans-serif", color=TEXT, size=12),
        height=height,
        margin=dict(l=12, r=14, t=46 if title else 16, b=12),
        hoverlabel=dict(
            bgcolor=SURFACE_2,
            bordercolor="rgba(56, 189, 248, 0.35)",
            font=dict(color=TEXT, family="Be Vietnam Pro, Segoe UI, sans-serif", size=12),
        ),
        showlegend=legend,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c7d7f0", size=11),
            orientation="h",
            yanchor="bottom", y=-0.28, xanchor="left", x=0,
        ),
        xaxis=dict(axis_base),
        yaxis=dict(axis_base),
    )
    if title:
        layout["title"] = dict(
            text=title, x=0, xanchor="left",
            font=dict(size=14, color=TEXT, family="Be Vietnam Pro, sans-serif"),
        )
    fig.update_layout(**layout)
    return fig


def render_chart(fig) -> None:
    """Hiển thị Plotly, tự chọn tham số width theo phiên bản Streamlit."""
    config = {"displayModeBar": False}
    try:
        major, minor = (int(p) for p in st.__version__.split(".")[:2])
        modern = (major, minor) >= (1, 50)
    except Exception:
        modern = False
    if modern:
        st.plotly_chart(fig, width="stretch", config=config)
    else:
        st.plotly_chart(fig, use_container_width=True, config=config)
