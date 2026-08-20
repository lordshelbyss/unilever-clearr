"""Project CLEARR — Compliance, Legal & Real-time Risk Engine.

Enterprise AI clearance workspace for Unilever Legal Powerhouse Bangalore.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None  # type: ignore[misc, assignment]
    cosine_similarity = None  # type: ignore[misc, assignment]


OFFICER_NAME = "Legal Officer LPH-BLR-042"
OFFICER_BADGE = "Legal Officer: Legal Powerhouse Bangalore (ID: LPH-BLR-042)"

ILLUSTRATIVE_PRECEDENTS: list[dict[str, Any]] = [
    {
        "id": "P1",
        "pattern_name": "Comparative Superiority",
        "claim_pattern": (
            'Comparative claim ("10x better hair removal & smoothness" or '
            '"10x deeper nourishment than market leader")'
        ),
        "regulatory_principle": "ASCI Chapter IV (Comparative Advertising)",
        "governing_clause": "ASCI Chapter IV — Comparative Advertising",
        "compliance_requirement": (
            "Conditional Clearance. Requires explicit disclaimers detailing "
            "clinical sample size (N ≥ 100), test methodology (e.g., 28-day study), "
            "and specific baseline product named."
        ),
        "required_disclaimer": (
            "Based on 28-day clinical study (N=120) vs. standard unfortified "
            "lotion base. Test data on file."
        ),
        "adverse": True,
        "keywords": "comparative 10x better than market leader superiority nourishment smoothness",
    },
    {
        "id": "P2",
        "pattern_name": "Health & Disease Prevention",
        "claim_pattern": (
            'Disease prevention/reversal claim ("Actively prevents bone density loss in 30 days")'
        ),
        "regulatory_principle": "FSSAI Schedule III / ASCI Chapter I",
        "governing_clause": "FSSAI Schedule III — Health & Disease Risk Reduction Claims",
        "compliance_requirement": (
            "Medical & disease reduction claims require pre-filed clinical trial "
            "substantiation with regulatory bodies prior to public broadcast."
        ),
        "required_disclaimer": (
            "Not permissible as a consumer-facing claim without a pre-filed clinical "
            "dossier. Do not proceed to broadcast."
        ),
        "adverse": True,
        "keywords": "prevents bone density loss disease health nutrition 30 days medical",
    },
    {
        "id": "P3",
        "pattern_name": "Cosmetic & Performance Claims",
        "claim_pattern": (
            'Sweat/odor protection claim ("Sweat-proof performance when stoppage time strikes")'
        ),
        "regulatory_principle": "ASCI Chapter I.1 (Truthful Representation)",
        "governing_clause": "ASCI Chapter I.1 — Truthful Representation",
        "compliance_requirement": (
            "Standard cosmetic performance claim; permissible without special "
            "disclaimers provided sensory panel data is on file."
        ),
        "required_disclaimer": "None required if sensory panel data is on file.",
        "adverse": False,
        "keywords": "sweat-proof deodorant odor protection performance sports stoppage time",
    },
    {
        "id": "P4",
        "pattern_name": "Environmental & Sustainability Claims",
        "claim_pattern": 'Eco/packaging claim ("100% eco-friendly and biodegradable packaging")',
        "regulatory_principle": "ASCI Guidelines for Environmental Claims",
        "governing_clause": "ASCI Green Code — Environmental Claims",
        "compliance_requirement": (
            'Requires lifecycle analysis (LCA) certification to substantiate broad '
            '"eco-friendly" assertions.'
        ),
        "required_disclaimer": (
            "Qualify or withdraw absolute eco-friendly language pending LCA certification."
        ),
        "adverse": True,
        "keywords": "eco-friendly biodegradable packaging sustainability green 100% environment",
    },
    {
        "id": "P5",
        "pattern_name": "Germ & Antibacterial Duration",
        "claim_pattern": 'Duration germ protection ("24-Hour Active Germ Protection")',
        "regulatory_principle": "ASCI Chapter I",
        "governing_clause": "ASCI Chapter I — Health Code / Duration Claims",
        "compliance_requirement": (
            "Requires qualifying footnote disclaimer referencing specific usage "
            "conditions (e.g., twice-daily wash regimen)."
        ),
        "required_disclaimer": (
            "Based on twice-daily wash regimen under specified test conditions. "
            "Data on file."
        ),
        "adverse": True,
        "keywords": "24-hour germ protection antibacterial duration hygiene wash",
    },
]

SCENARIOS: dict[str, dict[str, Any]] = {
    "A": {
        "label": (
            "Scenario A (Marginal/Comparative — Skin Care): "
            '"New Body Lotion — Clinically proven 10x deeper nourishment than market leader"'
        ),
        "asset_id": "SKN-BL-2026-0412",
        "brand": "New Body Lotion",
        "category": "Skin Care",
        "creative_copy": (
            "New Body Lotion — Clinically proven 10x deeper nourishment than market leader."
        ),
        "tags": ["Comparative Superiority", "Health Benefit"],
        "route_key": "conditional",
        "routing_banner": (
            "Routed via Deterministic Rule Gate: ASCI Chapter IV "
            "(Comparative Advertising) ➔ Conditional Review"
        ),
        "advice": (
            "Conditional Approval. Claim '10x deeper nourishment' is permissible under "
            "ASCI Chapter IV provided Sketch Pro appends the following mandatory footnote "
            "disclaimer: 'Based on 28-day clinical study (N=120) vs. standard unfortified "
            "lotion base. Test data on file.'"
        ),
        "evidence_clause": (
            "ASCI Chapter IV (Comparative Advertising): Comparative superiority claims "
            "require explicit qualifying disclaimers stating clinical sample size (N ≥ 100), "
            "test methodology (e.g., 28-day study), and the named baseline product."
        ),
        "cited_precedent": "P1 — Comparative Superiority (ASCI Chapter IV)",
    },
    "B": {
        "label": (
            "Scenario B (Hard-Gated Health Claim — Nutrition): "
            '"Daily Health Drink — Actively prevents bone density loss in 30 days"'
        ),
        "asset_id": "NUT-HD-2026-0087",
        "brand": "Daily Health Drink",
        "category": "Nutrition",
        "creative_copy": (
            "Daily Health Drink — Actively prevents bone density loss in 30 days."
        ),
        "tags": ["Health Benefit"],
        "route_key": "hard_gate",
        "routing_banner": (
            "Hard-Gated: FSSAI Schedule III (Health & Disease Risk Reduction Claim) "
            "➔ Mandatory Human Review"
        ),
        "advice": (
            "Hard Gate / Action Required. Claim 'prevents bone density loss' constitutes "
            "a Disease Risk Reduction claim under FSSAI Schedule III. Requires pre-filed "
            "clinical dossier prior to public broadcast."
        ),
        "evidence_clause": (
            "FSSAI Schedule III / ASCI Chapter I: Medical and disease-risk-reduction claims "
            "may not be broadcast without pre-filed clinical trial substantiation with the "
            "competent regulatory body."
        ),
        "cited_precedent": "P2 — Health & Disease Prevention (FSSAI Schedule III)",
    },
    "C": {
        "label": (
            "Scenario C (Clean Fast-Track Real-Time — Deodorant/Sports): "
            '"Deo Brand X — Sweat-proof performance when stoppage time strikes"'
        ),
        "asset_id": "PC-DEO-2026-2219",
        "brand": "Deo Brand X",
        "category": "Deodorant / Sports",
        "creative_copy": (
            "Deo Brand X — Sweat-proof performance when stoppage time strikes."
        ),
        "tags": ["Lifestyle/Performance"],
        "route_key": "fast_track",
        "routing_banner": (
            "Fast-Track Route: Non-Regulated Lifestyle Claim ➔ Clean Clearance"
        ),
        "advice": (
            "Approved as-is. Claim falls under standard non-regulated cosmetic performance "
            "guidance (ASCI Chapter I.1)."
        ),
        "evidence_clause": (
            "ASCI Chapter I.1 (Truthful Representation): Standard cosmetic performance "
            "claims are permissible without special disclaimers provided sensory panel "
            "data is on file."
        ),
        "cited_precedent": "None — no adverse precedent",
    },
}

SEED_AUDIT: list[dict[str, str]] = [
    {
        "Timestamp": "2026-08-18 09:14:22",
        "Asset ID": "SKN-CR-2026-0301",
        "Category": "Skin Care",
        "Routing Reason": "Conditional Review — ASCI Chapter IV",
        "Cited Precedent": "P1 — Comparative Superiority",
        "Status": "RATIFIED",
        "Signed Officer": OFFICER_NAME,
    },
    {
        "Timestamp": "2026-08-19 16:41:08",
        "Asset ID": "NUT-ML-2026-0144",
        "Category": "Nutrition",
        "Routing Reason": "Hard Gate — FSSAI Schedule III",
        "Cited Precedent": "P2 — Health & Disease Prevention",
        "Status": "REJECTED",
        "Signed Officer": OFFICER_NAME,
    },
]

THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

    :root {
        --navy: #0B132B;
        --tech: #1C2541;
        --cyan: #48CAE4;
        --emerald: #06D6A0;
        --gold: #FFB703;
        --red: #EF476F;
        --text: #E8EEF7;
        --muted: #9AA8BC;
    }

    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: var(--navy);
        color: var(--text);
        font-family: 'IBM Plex Sans', sans-serif;
    }

    [data-testid="stHeader"] { background: var(--navy); }

    [data-testid="stSidebar"] {
        background-color: var(--tech);
        border-right: 1px solid #2A3A5C;
    }
    [data-testid="stSidebar"] * { color: var(--text); }

    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.4rem;
        max-width: 1480px;
    }

    h1, h2, h3 { letter-spacing: 0.01em; }
    p, label, span, div { font-size: 0.9rem; }

    .clearr-kicker {
        color: var(--cyan);
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.15rem;
    }
    .clearr-title {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        color: #F4F8FF;
    }
    .clearr-sub { color: var(--muted); margin-bottom: 0.8rem; }

    .panel {
        background: var(--tech);
        border: 1px solid #2A3A5C;
        border-radius: 10px;
        padding: 0.85rem 0.95rem 1rem 0.95rem;
        min-height: 100%;
    }
    .panel h3 {
        font-size: 0.92rem;
        margin: 0 0 0.65rem 0;
        color: var(--cyan);
        font-weight: 600;
    }

    .badge {
        display: inline-block;
        background: #243356;
        border: 1px solid #3A4E78;
        color: var(--cyan);
        font-size: 0.72rem;
        padding: 0.28rem 0.5rem;
        border-radius: 4px;
        margin: 0 0.28rem 0.28rem 0;
        font-family: 'IBM Plex Mono', monospace;
    }
    .meta-row { color: var(--muted); font-size: 0.78rem; margin-bottom: 0.35rem; }
    .copy-block {
        background: #121A33;
        border-left: 3px solid var(--cyan);
        padding: 0.65rem 0.75rem;
        margin: 0.5rem 0 0.7rem 0;
        font-size: 0.88rem;
        line-height: 1.45;
    }

    .banner {
        border-radius: 8px;
        padding: 0.6rem 0.75rem;
        font-size: 0.82rem;
        margin-bottom: 0.65rem;
        line-height: 1.4;
    }
    .banner-info { background: #16324A; border: 1px solid #2C6A86; color: var(--cyan); }
    .banner-gold { background: #33280C; border: 1px solid var(--gold); color: var(--gold); }
    .banner-red { background: #3A1422; border: 1px solid var(--red); color: #FF8FA8; }
    .banner-green { background: #0E3329; border: 1px solid var(--emerald); color: var(--emerald); }

    .precedent-card {
        background: #121A33;
        border: 1px solid #2A3A5C;
        border-radius: 8px;
        padding: 0.65rem 0.75rem;
        margin-bottom: 0.55rem;
    }
    .precedent-card strong { color: #F4F8FF; }
    .muted { color: var(--muted); font-size: 0.8rem; }

    .officer-chip {
        background: #121A33;
        border: 1px solid #3A4E78;
        border-radius: 8px;
        padding: 0.7rem 0.8rem;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.82rem;
    }
    .officer-chip span { color: var(--emerald); font-family: 'IBM Plex Mono', monospace; }

    [data-testid="stMetric"] {
        background: var(--tech);
        border: 1px solid #2A3A5C;
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
    }
    [data-testid="stMetricValue"] { font-size: 1.05rem; color: var(--emerald); }
    [data-testid="stMetricLabel"] { color: var(--muted); }

    div[data-testid="stDataFrame"] { border: 1px solid #2A3A5C; }

    .stButton > button {
        width: 100%;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 0.45rem 0.4rem;
    }
</style>
"""


def extract_tags(copy: str, preset_tags: list[str]) -> list[str]:
    text = copy.lower()
    found: list[str] = []
    if any(k in text for k in ("comparative", "10x", "than market", "than the market")):
        found.append("Comparative Superiority")
    if any(k in text for k in ("prevent", "bone", "disease", "clinically")):
        found.append("Health Benefit")
    if any(k in text for k in ("sweat", "performance", "stoppage", "lifestyle")):
        found.append("Lifestyle/Performance")
    merged = list(dict.fromkeys(preset_tags + found))
    return merged or ["Unclassified"]


def _precedent_corpus_text(p: dict[str, Any]) -> str:
    return " ".join(
        [
            p["pattern_name"],
            p["claim_pattern"],
            p["regulatory_principle"],
            p["keywords"],
            p["compliance_requirement"],
        ]
    )


@st.cache_resource
def get_vectorizer() -> tuple[Any, Any] | None:
    if TfidfVectorizer is None:
        return None
    docs = [_precedent_corpus_text(p) for p in ILLUSTRATIVE_PRECEDENTS]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(docs)
    return vectorizer, matrix


def retrieve_precedents(scenario: dict[str, Any], top_k: int = 2) -> list[dict[str, Any]]:
    packed = get_vectorizer()
    if packed is None:
        return [
            p
            for p in ILLUSTRATIVE_PRECEDENTS
            if p["id"] in {"P1", "P2"} and p["adverse"]
        ][:top_k]

    vectorizer, matrix = packed
    query = " ".join([scenario["creative_copy"], " ".join(scenario["tags"])])
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix).flatten()
    ranked = sorted(
        zip(ILLUSTRATIVE_PRECEDENTS, scores),
        key=lambda item: item[1],
        reverse=True,
    )
    adverse = [p for p, _score in ranked if p["adverse"]]
    return adverse[:top_k]


def routing_class(route_key: str) -> str:
    return {
        "conditional": "banner-gold",
        "hard_gate": "banner-red",
        "fast_track": "banner-green",
    }.get(route_key, "banner-info")


def init_state() -> None:
    if "audit_log" not in st.session_state:
        st.session_state.audit_log = list(SEED_AUDIT)
    if "toast" not in st.session_state:
        st.session_state.toast = ""


def append_audit(scenario: dict[str, Any], status: str, notes: str) -> None:
    routing = {
        "conditional": "Conditional Review — ASCI Chapter IV",
        "hard_gate": "Hard Gate — FSSAI Schedule III",
        "fast_track": "Fast-Track — Non-Regulated Lifestyle Claim",
    }[scenario["route_key"]]
    st.session_state.audit_log.append(
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Asset ID": scenario["asset_id"],
            "Category": scenario["category"],
            "Routing Reason": routing,
            "Cited Precedent": scenario["cited_precedent"],
            "Status": status,
            "Signed Officer": OFFICER_NAME,
            "Officer Notes": notes.strip(),
        }
    )
    st.session_state.toast = f"{status} recorded for {scenario['asset_id']}."


def main() -> None:
    st.set_page_config(
        page_title="CLEARR | Unilever Project NEXT",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    st.markdown(THEME_CSS, unsafe_allow_html=True)

    if TfidfVectorizer is None:
        st.error("scikit-learn is required. Run: pip install streamlit pandas scikit-learn")

    with st.sidebar:
        st.markdown(
            '<div class="clearr-kicker">Unilever Project NEXT</div>'
            "<h2 style='margin:0;font-size:1.15rem;'>CLEARR Module</h2>"
            "<p class='muted' style='margin-top:0.25rem;'>Compliance, Legal &amp; Real-time Risk Engine</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="officer-chip">Signed-in<br><span>{OFFICER_BADGE}</span></div>',
            unsafe_allow_html=True,
        )
        scenario_key = st.radio(
            "Scenario Preset Selector",
            options=list(SCENARIOS.keys()),
            format_func=lambda k: SCENARIOS[k]["label"],
        )

    scenario = SCENARIOS[scenario_key]
    tags = extract_tags(scenario["creative_copy"], scenario["tags"])

    st.markdown(
        '<div class="clearr-kicker">Legal Powerhouse Bangalore · UniOps</div>'
        '<div class="clearr-title">Project CLEARR — Enterprise Clearance Workspace</div>'
        '<div class="clearr-sub">Input &amp; Scenario Loader → Deterministic Triage &amp; Precedent Retrieval → One-Click Ratification &amp; Evidence Board</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.toast:
        st.success(st.session_state.toast)
        st.session_state.toast = ""

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("<h3>1 · Creative Input & Extraction</h3>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="meta-row">Asset ID · <b>{scenario["asset_id"]}</b></div>'
            f'<div class="meta-row">Brand · {scenario["brand"]}</div>'
            f'<div class="meta-row">Category · {scenario["category"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="copy-block">{scenario["creative_copy"]}</div>',
            unsafe_allow_html=True,
        )
        st.caption("Visual Tag Extractor")
        chips = "".join(f'<span class="badge">[{t}]</span>' for t in tags)
        st.markdown(chips, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("<h3>2 · Deterministic Routing & Precedent Retrieval</h3>", unsafe_allow_html=True)
        st.markdown(
            '<div class="banner banner-info">ℹ️ Demo Corpus: Illustrative ASCI Rule Structures. '
            "Production system ingests live ASCI CCC database.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="banner {routing_class(scenario["route_key"])}">{scenario["routing_banner"]}</div>',
            unsafe_allow_html=True,
        )

        st.caption("Retrieved Precedent Panel")
        if scenario["route_key"] == "fast_track":
            st.markdown(
                '<div class="banner banner-green">[No Adverse Precedent Found — '
                "Green-lit for Fast-Track Ratification]</div>",
                unsafe_allow_html=True,
            )
            st.caption("Non-adverse cosmetic-performance patterns are not treated as hits.")
        else:
            matches = retrieve_precedents(scenario)
            if not matches:
                st.warning("No matching adverse precedent in the illustrative corpus.")
            for p in matches:
                st.markdown(
                    f'<div class="precedent-card">'
                    f"<strong>{p['id']} · {p['pattern_name']}</strong><br>"
                    f'<span class="muted">{p["regulatory_principle"]}</span><br><br>'
                    f"<b>Governing clause</b><br>{p['governing_clause']}<br><br>"
                    f"<b>Required disclaimer / modification</b><br>{p['required_disclaimer']}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("<h3>3 · One-Click Human Ratification Workspace</h3>", unsafe_allow_html=True)
        rationale = st.text_area(
            "Pre-Filled Legal Rationale (Auto-Compiled Legal Advice)",
            value=scenario["advice"],
            height=150,
            key=f"rationale_{scenario_key}",
        )
        notes = st.text_area(
            "Officer Notes",
            value="",
            height=80,
            placeholder="Optional working notes for the audit file…",
            key=f"notes_{scenario_key}",
        )

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Ratify & Sign-Off", type="primary"):
                append_audit(scenario, "RATIFIED", notes or rationale)
                st.rerun()
        with b2:
            if st.button("Request Disclaimer Edit in Sketch Pro"):
                append_audit(scenario, "DISCLAIMER_EDIT_REQUESTED", notes or rationale)
                st.rerun()
        with b3:
            if st.button("Reject Asset"):
                append_audit(scenario, "REJECTED", notes or rationale)
                st.rerun()

        with st.expander("Evidence & Citation Panel", expanded=True):
            st.markdown(scenario["evidence_clause"])
            st.caption(f"Cited record: {scenario['cited_precedent']}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Enterprise Audit Log & Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Turnaround", "Same-Business-Day Ratification", "from 8–12 days")
    m2.metric("Value Realization", "3–5 Captured Moments / Year", "Full Year 1 cost recovery")
    m3.metric("Accountability", "100% Human Ratified", "0 unattributed AI auto-clears")

    audit_df = pd.DataFrame(st.session_state.audit_log)
    display_cols = [
        "Timestamp",
        "Asset ID",
        "Category",
        "Routing Reason",
        "Cited Precedent",
        "Status",
        "Signed Officer",
    ]
    st.dataframe(audit_df[display_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
