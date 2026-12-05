"""Visual layer for the Streamlit UI: one stylesheet plus small HTML components.

Every value interpolated into HTML goes through `esc` (claim text and document
text are untrusted)."""

from __future__ import annotations

import html

import streamlit as st

INK, INK_2, MUTED = "#0F172A", "#334155", "#64748B"
BRAND, BRAND_DARK = "#1D4ED8", "#0B1F3A"
# Status palette (fixed roles; always shown with an icon + label, never colour alone).
STATUS = {"approve": "#0AAC23", "deny": "#DC3C3D", "escalate": "#FBB315"}
STATUS_TEXT = {"approve": "#006C10", "deny": "#B42324", "escalate": "#8A5A00"}
SEQ_BLUE = ["#EAF3FE", "#CCE3FD", "#9DC8F7", "#6AABF1", "#338CED", "#2370CD", "#1757AC", "#0E3D7E"]
SERIES_BLUE = "#2370CD"

CSS = """
:root { --ink:#0F172A; --ink2:#334155; --muted:#64748B; --line:#E2E8F0; --brand:#1D4ED8; --navy:#0B1F3A; }
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", -apple-system, system-ui, sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1380px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
h3 { font-size: 1.08rem !important; font-weight: 650 !important; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B1F3A 0%, #10294D 100%); }
section[data-testid="stSidebar"] * { color: #DCE6F5; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #93A4BE !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  padding: 8px 12px; border-radius: 10px; margin: 1px 0; width: 100%; transition: background .15s; cursor: pointer; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: rgba(255,255,255,.07); }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: rgba(96,165,250,.18); box-shadow: inset 3px 0 0 #60A5FA; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p { color: #FFFFFF !important; font-weight: 650; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p { font-size: .93rem; font-weight: 500; }
section[data-testid="stSidebar"] button { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.18); }
.brand { display:flex; gap:12px; align-items:center; padding: 4px 2px 18px; border-bottom: 1px solid rgba(255,255,255,.10);
  margin-bottom: 14px; }
.brand-mark { width:40px; height:40px; border-radius:11px; display:grid; place-items:center; font-size:20px;
  background: linear-gradient(135deg,#3B82F6,#1D4ED8); box-shadow: 0 6px 16px rgba(29,78,216,.45); color:#fff !important; }
.brand-name { font-weight:700; font-size:1.02rem; color:#fff !important; line-height:1.15; }
.brand-sub { font-size:.74rem; color:#93A4BE !important; letter-spacing:.04em; text-transform:uppercase; }
.side-h { font-size:.7rem; letter-spacing:.09em; text-transform:uppercase; color:#7F93B2 !important; margin: 16px 0 6px; }
.sys-row { display:flex; justify-content:space-between; align-items:center; font-size:.82rem; padding:3px 0; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px; }

/* ---------- hero & page header ---------- */
.hero { position:relative; overflow:hidden; border-radius:18px; padding:28px 32px; margin-bottom:22px; color:#fff;
  background: radial-gradient(circle at 85% 0%, rgba(96,165,250,.45), transparent 45%),
              linear-gradient(120deg, #0B1F3A 0%, #12366E 55%, #1D4ED8 100%);
  box-shadow: 0 18px 40px rgba(11,31,58,.18); }
.hero .eyebrow { font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; color:#BFDBFE; font-weight:600; }
.hero h1 { color:#fff; font-size:1.95rem; margin:6px 0 8px; font-weight:750; }
.hero p { color:#DBEAFE; max-width:820px; margin:0; font-size:.98rem; line-height:1.55; }
.hero .chips { margin-top:16px; display:flex; flex-wrap:wrap; gap:8px; }
.hero .subtitle { color:#BFDBFE; font-size:1.2rem; font-weight:600; margin:-2px 0 10px; }
.hero .chip.lead { background:#DBEAFE; border-color:#DBEAFE; color:#1D4ED8; font-weight:600; }
.hero .chip { background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.22); color:#fff;
  padding:4px 11px; border-radius:999px; font-size:.78rem; }
.page-h { display:flex; align-items:center; gap:14px; margin: 2px 0 18px; }
.page-h .ico { width:44px; height:44px; border-radius:12px; display:grid; place-items:center; font-size:21px;
  background:#EEF4FF; border:1px solid #DBE6FE; }
.page-h h2 { margin:0; padding:0; font-size:1.5rem; font-weight:720; }
.page-h p { margin:2px 0 0; color:var(--muted); font-size:.92rem; }

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {
  border-radius:14px; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 16px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04); }
div[data-testid="stMetric"] label p { color:var(--muted) !important; font-size:.8rem !important; font-weight:600;
  text-transform:uppercase; letter-spacing:.04em; }
div[data-testid="stMetricValue"] { color:var(--ink); font-weight:700; }
.kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:14px; margin: 4px 0 18px; }
.kpi { background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; position:relative;
  box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.kpi .lbl { color:var(--muted); font-size:.74rem; font-weight:650; text-transform:uppercase; letter-spacing:.05em; }
.kpi .val { color:var(--ink); font-size:1.65rem; font-weight:750; margin-top:4px; line-height:1.1; }
.kpi .sub { color:var(--muted); font-size:.8rem; margin-top:6px; }
.kpi.tone-good { box-shadow: inset 0 3px 0 #0AAC23; } .kpi.tone-bad { box-shadow: inset 0 3px 0 #DC3C3D; }
.kpi.tone-warn { box-shadow: inset 0 3px 0 #FBB315; } .kpi.tone-brand { box-shadow: inset 0 3px 0 #1D4ED8; }
.section-t { font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:var(--muted);
  margin: 22px 0 10px; }

/* ---------- pills ---------- */
.pill { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-size:.76rem;
  font-weight:600; border:1px solid transparent; white-space:nowrap; margin: 2px 4px 2px 0; }
.pill.ok { background:#E8F7EC; color:#006C10; border-color:#BFE8C8; }
.pill.bad { background:#FDECEC; color:#B42324; border-color:#F6C6C6; }
.pill.warn { background:#FFF6E0; color:#8A5A00; border-color:#FBE0A0; }
.pill.info { background:#EEF4FF; color:#1D4ED8; border-color:#D3E1FE; }
.pill.mute { background:#F1F5F9; color:#475569; border-color:#E2E8F0; }

/* ---------- decision banner ---------- */
.decision { border-radius:16px; padding:22px 24px; margin: 6px 0 16px; display:flex; gap:18px; align-items:flex-start;
  border:1px solid var(--line); background:#fff; box-shadow: 0 8px 24px rgba(15,23,42,.06); }
.decision .icon { width:54px; height:54px; border-radius:14px; display:grid; place-items:center; font-size:26px;
  flex-shrink:0; color:#fff; }
.decision.approve { border-left:6px solid #0AAC23; } .decision.approve .icon { background:#0AAC23; }
.decision.deny { border-left:6px solid #DC3C3D; } .decision.deny .icon { background:#DC3C3D; }
.decision.escalate { border-left:6px solid #FBB315; } .decision.escalate .icon { background:#FBB315; color:#0B0B0B; }
.decision .kicker { font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.decision h2 { margin:2px 0 6px; padding:0; font-size:1.6rem; font-weight:760; }
.decision.approve h2 { color:#006C10; } .decision.deny h2 { color:#B42324; } .decision.escalate h2 { color:#8A5A00; }
.decision .meta { color:var(--ink2); font-size:.88rem; }

/* ---------- citations / docs / steps ---------- */
.cite { border:1px solid var(--line); border-left:4px solid #1D4ED8; border-radius:10px; padding:12px 14px;
  margin: 8px 0; background:#FBFCFE; }
.cite .src { font-weight:650; color:var(--ink); font-size:.9rem; }
.cite .where { color:var(--muted); font-size:.8rem; margin-left:6px; }
.cite q { display:block; margin-top:6px; color:var(--ink2); font-style:italic; quotes:none; font-size:.9rem; line-height:1.5; }
.doc { display:flex; gap:12px; align-items:center; border:1px solid var(--line); border-radius:12px; padding:10px 14px;
  background:#fff; margin:6px 0; }
.doc .fi { width:34px; height:34px; border-radius:9px; background:#EEF4FF; display:grid; place-items:center; font-size:17px; }
.doc .nm { font-weight:600; color:var(--ink); font-size:.9rem; }
.doc .ds { color:var(--muted); font-size:.78rem; }
.steps { display:flex; flex-direction:column; gap:0; }
.step { display:flex; gap:12px; padding:9px 0; }
.step .n { width:26px; height:26px; border-radius:50%; background:#EEF4FF; color:#1D4ED8; font-weight:700; font-size:.8rem;
  display:grid; place-items:center; flex-shrink:0; border:1px solid #D3E1FE; }
.step .t { font-weight:600; color:var(--ink); font-size:.9rem; } .step .d { color:var(--muted); font-size:.82rem; }
.flow { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin: 4px 0 6px; }
.flow .node { background:#fff; border:1px solid var(--line); border-radius:10px; padding:7px 11px; font-size:.8rem;
  font-weight:600; color:var(--ink2); }
.flow .arrow { color:#94A3B8; font-size:.9rem; }
.notice { border-radius:12px; padding:10px 14px; background:#F8FAFC; border:1px dashed #CBD5E1; color:var(--ink2);
  font-size:.84rem; }

.readiness { border-radius:12px; padding:12px 16px; margin: 4px 0 14px; border:1px solid; font-size:.9rem; }
.readiness b { display:block; margin-bottom:3px; font-size:.95rem; }
.readiness.ok { background:#E8F7EC; border-color:#BFE8C8; color:#0B4D17; }
.readiness.warn { background:#FFF6E0; border-color:#FBE0A0; color:#5C3D00; }
.readiness.bad { background:#FDECEC; border-color:#F6C6C6; color:#7A1A1B; }
.check { display:flex; gap:10px; align-items:flex-start; padding:9px 0; border-bottom:1px solid #EEF2F7; }
.check:last-of-type { border-bottom:0; }
.check .nm { font-weight:600; color:var(--ink); font-size:.88rem; } .check .ds { color:var(--muted); font-size:.78rem; }
.doc .ds, .check .ds { line-height:1.35; }

/* ---------- widgets ---------- */
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: linear-gradient(135deg,#2563EB,#1D4ED8); border:0; border-radius:10px; font-weight:650;
  box-shadow: 0 6px 16px rgba(29,78,216,.28); }
.stButton > button, .stFormSubmitButton > button { border-radius:10px; }
.stButton > button[kind="primary"]:disabled { background:#C7D7FB; color:#FFFFFF; box-shadow:none; }
div[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding: 18px 20px 12px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 8px 14px; font-weight:600; }
div[data-testid="stExpander"] details { border-radius:12px; border-color: var(--line); background:#fff; }
div[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; border:1px solid var(--line); }
"""


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def inject() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str, chips: list[str] | None = None, subtitle: str = "") -> None:
    """The first chip is highlighted."""
    chip_html = "".join(f'<span class="chip{" lead" if i == 0 else ""}">{esc(c)}</span>'
                        for i, c in enumerate(chips or []))
    eyebrow_html = f'<div class="eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    subtitle_html = f'<div class="subtitle">{esc(subtitle)}</div>' if subtitle else ""
    html_block(f'<div class="hero">{eyebrow_html}<h1>{esc(title)}</h1>{subtitle_html}'
               f'<p>{esc(text)}</p><div class="chips">{chip_html}</div></div>')


def page_header(icon: str, title: str, subtitle: str = "") -> None:
    html_block(f'<div class="page-h"><div class="ico">{icon}</div><div><h2>{esc(title)}</h2>'
               f'<p>{esc(subtitle)}</p></div></div>')


def section(title: str) -> None:
    html_block(f'<div class="section-t">{esc(title)}</div>')


def pill(text: str, kind: str = "mute") -> str:
    return f'<span class="pill {kind}">{esc(text)}</span>'


def kpis(items: list[tuple]) -> None:
    """items: (label, value, sub, tone) with tone in good|bad|warn|brand|None."""
    cards = []
    for label, value, sub, tone in items:
        tone_cls = f" tone-{tone}" if tone else ""
        sub_html = f'<div class="sub">{esc(sub)}</div>' if sub else ""
        cards.append(f'<div class="kpi{tone_cls}"><div class="lbl">{esc(label)}</div>'
                     f'<div class="val">{esc(value)}</div>{sub_html}</div>')
    html_block(f'<div class="kpis">{"".join(cards)}</div>')


def steps(items: list[tuple[str, str]]) -> None:
    rows = "".join(f'<div class="step"><div class="n">{i}</div><div><div class="t">{esc(t)}</div>'
                   f'<div class="d">{esc(d)}</div></div></div>' for i, (t, d) in enumerate(items, start=1))
    html_block(f'<div class="steps">{rows}</div>')


def flow(nodes: list[str]) -> None:
    parts = '<span class="arrow">→</span>'.join(f'<span class="node">{esc(n)}</span>' for n in nodes)
    html_block(f'<div class="flow">{parts}</div>')


def plotly_layout(fig, height: int = 300):
    fig.update_layout(height=height, margin={"l": 8, "r": 16, "t": 8, "b": 8}, paper_bgcolor="#FFFFFF",
                      plot_bgcolor="#FFFFFF", font={"family": "Inter, Segoe UI, sans-serif", "color": "#334155", "size": 12},
                      hoverlabel={"bgcolor": "#FFFFFF", "bordercolor": "#E2E8F0", "font_color": "#0F172A"})
    fig.update_xaxes(gridcolor="#E7E7E7", zerolinecolor="#C2C2C2", linecolor="#C2C2C2")
    fig.update_yaxes(gridcolor="#E7E7E7", zerolinecolor="#C2C2C2", linecolor="#C2C2C2")
    return fig
