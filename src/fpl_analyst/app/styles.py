"""Custom CSS and visual styling for FPL AI Analyst Streamlit Dashboard."""

CUSTOM_CSS = """
<style>
    /* Metric & Card styling */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px 20px;
        color: #f8fafc;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .metric-title {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #f1f5f9;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #38bdf8;
        margin-top: 4px;
    }

    /* AI Executive briefing cards */
    .insight-card {
        background: #1e293b;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
        color: #e2e8f0;
    }
    .insight-title {
        font-weight: 700;
        font-size: 0.95rem;
        color: #38bdf8;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 6px;
    }

    /* Pitch Visualisation */
    .pitch-container {
        background: linear-gradient(180deg, #1b4d24 0%, #153c1c 50%, #102e16 100%);
        border: 2px solid #2e7d32;
        border-radius: 16px;
        padding: 24px 16px;
        position: relative;
        overflow: hidden;
        box-shadow: inset 0 0 40px rgba(0,0,0,0.5), 0 10px 25px -5px rgba(0,0,0,0.3);
        margin: 16px 0;
    }
    .pitch-line-center {
        position: absolute;
        top: 50%;
        left: 0;
        right: 0;
        height: 2px;
        background: rgba(255, 255, 255, 0.2);
    }
    .pitch-circle-center {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 120px;
        height: 120px;
        border: 2px solid rgba(255, 255, 255, 0.2);
        border-radius: 50%;
    }
    .pitch-row {
        display: flex;
        justify-content: space-around;
        align-items: center;
        margin-bottom: 22px;
        position: relative;
        z-index: 2;
    }
    .pitch-player {
        background: rgba(15, 23, 42, 0.92);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 10px;
        width: 105px;
        padding: 8px 4px;
        text-align: center;
        color: #f8fafc;
        box-shadow: 0 4px 6px rgba(0,0,0,0.4);
        transition: transform 0.2s;
    }
    .pitch-player:hover {
        transform: translateY(-4px);
        border-color: #38bdf8;
    }
    .pitch-name {
        font-weight: 700;
        font-size: 0.78rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin: 2px 0;
    }
    .pitch-team-pos {
        font-size: 0.68rem;
        color: #94a3b8;
    }
    .pitch-xp {
        background: #0284c7;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.72rem;
        border-radius: 4px;
        padding: 1px 6px;
        display: inline-block;
        margin-top: 3px;
    }
    .badge-c {
        background: #eab308;
        color: #000;
        font-weight: 900;
        font-size: 0.65rem;
        border-radius: 4px;
        padding: 1px 4px;
        margin-left: 2px;
    }
    .badge-vc {
        background: #94a3b8;
        color: #000;
        font-weight: 900;
        font-size: 0.65rem;
        border-radius: 4px;
        padding: 1px 4px;
        margin-left: 2px;
    }
    .pitch-bench {
        background: rgba(15, 23, 42, 0.85);
        border-top: 2px dashed rgba(255, 255, 255, 0.25);
        border-radius: 0 0 14px 14px;
        padding: 12px;
        display: flex;
        justify-content: space-around;
        align-items: center;
    }

    /* FDR badges */
    .fdr-pill-2 { background-color: #16a34a; color: white; padding: 2px 6px; border-radius: 4px; font-weight: 600; font-size: 0.75rem; }
    .fdr-pill-3 { background-color: #64748b; color: white; padding: 2px 6px; border-radius: 4px; font-weight: 600; font-size: 0.75rem; }
    .fdr-pill-4 { background-color: #ea580c; color: white; padding: 2px 6px; border-radius: 4px; font-weight: 600; font-size: 0.75rem; }
    .fdr-pill-5 { background-color: #dc2626; color: white; padding: 2px 6px; border-radius: 4px; font-weight: 600; font-size: 0.75rem; }

    /* Transfer Engine styles */
    .transfer-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 14px;
        color: #f8fafc;
    }
    .transfer-delta-pos {
        color: #22c55e;
        font-weight: 800;
    }
    .transfer-delta-neg {
        color: #ef4444;
        font-weight: 800;
    }
    .urgency-pill-high { background: #ef4444; color: white; padding: 3px 8px; border-radius: 6px; font-weight: 800; font-size: 0.72rem; }
    .urgency-pill-med { background: #f59e0b; color: black; padding: 3px 8px; border-radius: 6px; font-weight: 800; font-size: 0.72rem; }
    .urgency-pill-low { background: #0284c7; color: white; padding: 3px 8px; border-radius: 6px; font-weight: 800; font-size: 0.72rem; }
    .urgency-pill-solid { background: #10b981; color: white; padding: 3px 8px; border-radius: 6px; font-weight: 800; font-size: 0.72rem; }

    /* Captaincy Decision Engine Archetypes */
    .archetype-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        color: #f8fafc;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .archetype-best { border-top: 4px solid #eab308; }
    .archetype-safe { border-top: 4px solid #3b82f6; }
    .archetype-diff { border-top: 4px solid #a855f7; }
    .archetype-upside { border-top: 4px solid #ef4444; }
    .archetype-vc { border-top: 4px solid #10b981; }

    .badge-best { background: #eab308; color: #000; font-weight: 800; font-size: 0.72rem; padding: 2px 7px; border-radius: 4px; }
    .badge-safe { background: #3b82f6; color: #fff; font-weight: 800; font-size: 0.72rem; padding: 2px 7px; border-radius: 4px; }
    .badge-diff { background: #a855f7; color: #fff; font-weight: 800; font-size: 0.72rem; padding: 2px 7px; border-radius: 4px; }
    .badge-upside { background: #ef4444; color: #fff; font-weight: 800; font-size: 0.72rem; padding: 2px 7px; border-radius: 4px; }
    .badge-vc-alt { background: #10b981; color: #fff; font-weight: 800; font-size: 0.72rem; padding: 2px 7px; border-radius: 4px; }
</style>
"""


def apply_custom_styles(st_module) -> None:
    """Inject application CSS styles into the Streamlit session."""
    st_module.markdown(CUSTOM_CSS, unsafe_allow_html=True)
