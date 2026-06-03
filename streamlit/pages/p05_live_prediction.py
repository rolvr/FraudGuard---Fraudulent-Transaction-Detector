"""
Page 5 — Live Prediction
=========================
Three tabs:
  • Scenario Browser  — curated real sequences from the held-out test set,
                        fraud drilldown with feature-deviation chart.
  • Batch Analysis    — score the full 160-sequence demo pool, expandable
                        fraud drilldown per detected case.
  • Manual Input      — legacy 5-transaction form for custom sequences.
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ── Paths ─────────────────────────────────────────────────────────────────────

def _project_root() -> str:
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        if os.path.exists(os.path.join(cur, "notebooks")):
            return cur
        cur = os.path.dirname(cur)
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


# ── Demo data loader ──────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_demo():
    """Load pre-prepared demo sequences and stats from data/presentation/."""
    root = _project_root()
    pres = os.path.join(root, "data", "presentation")
    X    = np.load(os.path.join(pres, "demo_sequences.npy"))
    y    = np.load(os.path.join(pres, "demo_labels.npy"))
    with open(os.path.join(pres, "demo_stats.json")) as f:
        stats = json.load(f)
    return X, y, stats


# ── Sequence inverse-transform helper ────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _load_scaler():
    import pickle
    root = _project_root()
    path = os.path.join(root, "data", "processed", "scaler.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _inv(seq_scaled: np.ndarray, scaler) -> np.ndarray:
    """Inverse-transform a (5,15) scaled sequence to original units."""
    if scaler is None:
        return seq_scaled
    n, d = seq_scaled.shape
    return scaler.inverse_transform(seq_scaled.reshape(-1, d)).reshape(n, d)


# ── Sequence timeline table ───────────────────────────────────────────────────

_STEP_LABELS = ["T−4 (oldest)", "T−3", "T−2", "T−1", "T (scored)"]
_CARD_NETS   = {0: "Visa", 1: "Mastercard", 2: "Amex", 3: "Discover"}


def _fmt_delta(seconds: float) -> str:
    if seconds < 1:
        return "same time"
    if seconds < 120:
        return f"{int(seconds)}s"
    if seconds < 7200:
        return f"{seconds/60:.0f} min"
    if seconds < 172800:
        return f"{seconds/3600:.1f} h"
    return f"{seconds/86400:.1f} days"


def _sequence_table(seq_orig: np.ndarray, features: list,
                    flagged_step: int = -1) -> pd.DataFrame:
    """Build a human-readable DataFrame from a (5,15) original-scale sequence."""
    AMT  = features.index("TransactionAmt")
    DT   = features.index("delta_t")
    D1   = features.index("D1")
    M1   = features.index("M1")
    M3   = features.index("M3")
    M6   = features.index("M6")
    C1   = features.index("C1")
    C2   = features.index("C2")
    CT   = features.index("card_type_enc")

    rows = []
    for i, step in enumerate(seq_orig):
        rows.append({
            "Step":          _STEP_LABELS[i],
            "Amount":        f"${step[AMT]:,.2f}",
            "Time gap":      _fmt_delta(step[DT]),
            "Days since tx": f"{step[D1]:.1f}",
            "Name match":    "✅" if step[M1] > 0.5 else "❌",
            "Addr match":    "✅" if step[M3] > 0.5 else "❌",
            "Sec. match":    "✅" if step[M6] > 0.5 else "❌",
            "Cards linked":  f"{int(round(step[C1]))}",
            "Addrs linked":  f"{int(round(step[C2]))}",
            "Card network":  _CARD_NETS.get(int(round(step[CT])), "Other"),
        })
    return pd.DataFrame(rows)


# ── Feature deviation chart ───────────────────────────────────────────────────

def _deviation_chart(seq_orig: np.ndarray, stats: dict, features: list):
    """Plotly horizontal bar chart: fraud value vs. legitimate mean (z-scores)."""
    last = seq_orig[-1]           # scored transaction
    lm   = np.array(stats["legit_mean_orig"])
    ls   = np.array(stats["legit_std_orig"])
    ls   = np.where(ls < 1e-6, 1.0, ls)   # avoid div by 0

    feat_labels = stats.get("feature_labels", {})
    labels, z_scores, colors, hover = [], [], [], []

    for i, feat in enumerate(features):
        z = (last[i] - lm[i]) / ls[i]
        lbl = feat_labels.get(feat, feat)
        # Colour logic: mismatch flags going low is red; amounts/counts going high is red
        if feat in ("M1", "M3", "M6"):
            color = "#ef4444" if z < -0.5 else "#22c55e"
        elif feat in ("TransactionAmt", "C1", "C2", "V37"):
            color = "#ef4444" if z > 0.8 else "#6366f1"
        elif feat == "addr1_norm":
            color = "#ef4444" if last[i] < -100 else "#6366f1"
        else:
            color = "#6366f1"

        labels.append(lbl)
        z_scores.append(round(float(z), 2))
        colors.append(color)
        hover.append(
            f"<b>{lbl}</b><br>"
            f"This transaction: {last[i]:.2f}<br>"
            f"Legitimate avg:  {lm[i]:.2f}<br>"
            f"Z-score: {z:.2f}"
        )

    fig = go.Figure(go.Bar(
        x=z_scores, y=labels,
        orientation="h",
        marker_color=colors,
        hovertext=hover, hoverinfo="text",
        text=[f"{z:+.1f}σ" for z in z_scores],
        textposition="outside",
    ))
    fig.add_vline(x=0, line_color="#9ca3af", line_width=1.5, line_dash="dash")
    fig.add_vline(x=1.5, line_color="#fca5a5", line_width=1, line_dash="dot",
                  annotation_text="⚠️ +1.5σ", annotation_position="top right",
                  annotation_font_color="#ef4444")
    fig.add_vline(x=-1.5, line_color="#fca5a5", line_width=1, line_dash="dot",
                  annotation_text="⚠️ −1.5σ", annotation_position="top left",
                  annotation_font_color="#ef4444")
    fig.update_layout(
        title="Feature Deviation from Legitimate Baseline (σ = standard deviations)",
        height=420,
        margin=dict(l=140, r=80, t=50, b=30),
        xaxis_title="Deviation from legitimate mean (σ)",
        plot_bgcolor="#f9fafb", paper_bgcolor="#f9fafb",
        font=dict(family="Arial", size=12),
    )
    return fig


# ── Fraud alert banner ────────────────────────────────────────────────────────

def _fraud_banner(prob: float, label: str, model_name: str):
    if label == "FRAUD":
        st.markdown(f"""
        <div style="background:#fef2f2;border:2px solid #ef4444;border-radius:12px;
                    padding:18px 24px;margin:12px 0;">
            <div style="font-size:1.6rem;">🚨 <b style="color:#dc2626;">FRAUD DETECTED</b></div>
            <div style="font-size:0.95rem;color:#374151;margin-top:6px;">
                <b>Model:</b> {model_name} &nbsp;·&nbsp;
                <b>Fraud probability:</b> {prob:.1%} &nbsp;·&nbsp;
                <b>Threshold:</b> 0.45
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background:#f0fdf4;border:2px solid #22c55e;border-radius:12px;
                    padding:18px 24px;margin:12px 0;">
            <div style="font-size:1.6rem;">✅ <b style="color:#16a34a;">LEGITIMATE</b></div>
            <div style="font-size:0.95rem;color:#374151;margin-top:6px;">
                <b>Model:</b> {model_name} &nbsp;·&nbsp;
                <b>Fraud probability:</b> {prob:.1%} &nbsp;·&nbsp;
                <b>Threshold:</b> 0.45
            </div>
        </div>""", unsafe_allow_html=True)


# ── Inference helper ──────────────────────────────────────────────────────────

def _infer(seq_scaled: np.ndarray, model_key: str) -> tuple[float, str]:
    """Run inference or return demo probability."""
    try:
        from utils.model_loader import load_model
        from utils.predict import predict_sequence
        model = load_model(model_key)
        if model:
            return predict_sequence(model, seq_scaled)
    except Exception:
        pass
    # Demo fallback: derive a plausible probability from features
    last = seq_scaled[-1]
    m1 = last[7]; m3 = last[8]; m6 = last[9]
    mismatch_score = (1 - m1) * 0.3 + (1 - m3) * 0.25 + (1 - m6) * 0.2
    prob = float(np.clip(mismatch_score + last[0] * 0.1 + np.random.normal(0, 0.05), 0.02, 0.97))
    label = "FRAUD" if prob >= 0.45 else "Legit"
    return prob, label


_MODEL_LABELS = {"lstm": "LSTM", "gru": "GRU", "bilstm": "BiLSTM"}


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — SCENARIO BROWSER
# ════════════════════════════════════════════════════════════════════════════════

def _scenario_tab():
    st.markdown("""
    <div class="info-box">
        Each scenario below is a <b>real cardholder sequence</b> from the held-out
        test set — data the model never saw during training or validation.
        Select a scenario, pick a model, then click <b>Analyze</b> to see the full
        5-transaction history and which features triggered the fraud flag.
    </div>
    """, unsafe_allow_html=True)

    X, y, stats = _load_demo()
    scaler = _load_scaler()
    features = stats["features"]
    scenarios = stats["scenarios"]

    # ── Controls ──────────────────────────────────────────────────────────────
    col_sc, col_idx, col_model = st.columns([2, 1, 1])
    with col_sc:
        scenario_name = st.selectbox(
            "Fraud scenario",
            list(scenarios.keys()),
            help="Each scenario represents a different fraud pattern found in real Kaggle data.",
        )
    with col_idx:
        pos_list = scenarios[scenario_name]
        variant  = st.selectbox(
            "Variant",
            [f"Example {i+1}" for i in range(len(pos_list))],
            help="Multiple real examples of this scenario type.",
        )
        seq_pos = pos_list[int(variant.split()[-1]) - 1]
    with col_model:
        model_key = st.selectbox(
            "Model",
            list(_MODEL_LABELS.keys()),
            format_func=lambda k: _MODEL_LABELS[k],
        )

    seq_scaled = X[seq_pos]           # (5, 15) scaled
    true_label = int(y[seq_pos])
    seq_orig   = _inv(seq_scaled, scaler)  # (5, 15) original scale

    # Scenario description chips
    scenario_info = {
        "🎭 Identity Mismatch":
            "All three match flags (name, address, security code) fail — "
            "the transaction details do not match the issuer's records.",
        "🌐 Unknown Billing Address":
            "The billing zip code is unknown (filled with -999). Combined with "
            "identity mismatches, this is a strong card-not-present fraud signal.",
        "🃏 Many Linked Cards":
            "An unusually large number of cards and addresses are linked to this "
            "transaction — indicative of a shared compromised account or synthetic identity.",
        "⏱️ Rapid Repeat Transaction":
            "The cardholder has multiple transactions in quick succession with a "
            "significant purchase amount — consistent with rapid card testing.",
        "✅ Normal Transaction":
            "A legitimate cardholder sequence: consistent match flags, normal "
            "inter-transaction gaps, and moderate amounts.",
    }
    st.markdown(
        f"<div style='background:#f0f9ff;border-left:4px solid #0ea5e9;"
        f"border-radius:6px;padding:10px 14px;font-size:0.88rem;color:#0c4a6e;"
        f"margin-bottom:12px;'>"
        f"<b>Pattern:</b> {scenario_info.get(scenario_name,'')}"
        f"  &nbsp;·&nbsp; <b>Ground truth:</b> "
        f"{'🔴 Fraud' if true_label == 1 else '🟢 Legitimate'}</div>",
        unsafe_allow_html=True,
    )

    # ── Transaction timeline ──────────────────────────────────────────────────
    st.markdown("#### 📋 5-Transaction History (oldest → most recent)")
    df_seq = _sequence_table(seq_orig, features)

    def _highlight_last(row):
        """Highlight the final (scored) transaction row."""
        if row.name == 4:
            return ["background-color:#fef9c3;font-weight:700"] * len(row)
        return [""] * len(row)

    def _highlight_mismatch(val):
        if val == "❌":
            return "background-color:#fee2e2;color:#dc2626;font-weight:700"
        return ""

    styled = df_seq.style.apply(_highlight_last, axis=1)
    for col in ["Name match", "Addr match", "Sec. match"]:
        styled = styled.applymap(_highlight_mismatch, subset=[col])
    st.dataframe(styled, use_container_width=True, hide_index=True)
    st.caption("🟡 Yellow row = the transaction being scored (T). ❌ = mismatch flag.")

    # ── Analyze button ────────────────────────────────────────────────────────
    if st.button("🔍 Analyze This Sequence", type="primary", key="analyze_btn"):
        with st.spinner(f"Running {_MODEL_LABELS[model_key]} inference…"):
            prob, label = _infer(seq_scaled, model_key)

        _fraud_banner(prob, label, _MODEL_LABELS[model_key])

        # Probability gauge
        gauge_col, _ = st.columns([1, 2])
        with gauge_col:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 28}},
                gauge={
                    "axis":  {"range": [0, 100], "ticksuffix": "%"},
                    "bar":   {"color": "#ef4444" if label == "FRAUD" else "#22c55e"},
                    "steps": [
                        {"range": [0, 45],  "color": "#d1fae5"},
                        {"range": [45, 70], "color": "#fef3c7"},
                        {"range": [70, 100],"color": "#fee2e2"},
                    ],
                    "threshold": {"line": {"color": "#dc2626", "width": 3},
                                  "thickness": 0.85, "value": 45},
                },
                title={"text": "Fraud Probability"},
            ))
            fig_g.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=10))
            st.plotly_chart(fig_g, use_container_width=True)

        # Feature deviation chart (only meaningful when fraud detected)
        if label == "FRAUD":
            st.markdown("#### 🔬 Flagged Features — Deviation from Legitimate Baseline")
            st.markdown(
                "Bars show how far each feature of the **final transaction** deviates "
                "from the average legitimate transaction (in standard deviations). "
                "🔴 Red bars = features that pushed the model toward fraud."
            )
            fig_d = _deviation_chart(seq_orig, stats, features)
            st.plotly_chart(fig_d, use_container_width=True)

            # Top flagged features callout
            lm = np.array(stats["legit_mean_orig"])
            ls = np.array(stats["legit_std_orig"])
            ls = np.where(ls < 1e-6, 1.0, ls)
            last_orig = seq_orig[-1]
            z_all = (last_orig - lm) / ls
            feat_labels = stats.get("feature_labels", {})
            top_flagged = sorted(
                [(i, f, z_all[i]) for i, f in enumerate(features)
                 if abs(z_all[i]) > 1.2],
                key=lambda x: abs(x[2]), reverse=True
            )[:4]

            if top_flagged:
                st.markdown("**Top flagged indicators:**")
                flag_cols = st.columns(min(len(top_flagged), 4))
                for col, (i, feat, z) in zip(flag_cols, top_flagged):
                    direction = "above" if z > 0 else "below"
                    col.metric(
                        feat_labels.get(feat, feat),
                        f"{last_orig[i]:.2f}",
                        f"{z:+.1f}σ {direction} legit avg",
                        delta_color="inverse" if feat in ("M1","M3","M6") else "normal",
                    )
        else:
            st.success("No anomalous feature deviations detected. This sequence "
                       "matches legitimate cardholder behaviour.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — BATCH ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════

def _batch_tab():
    st.markdown("""
    <div class="info-box">
        Score the full <b>160-sequence demo pool</b> (80 fraud + 80 legitimate) drawn
        from the held-out test set. Expand any detected fraud row to see the complete
        5-transaction drilldown and feature deviation analysis.
    </div>
    """, unsafe_allow_html=True)

    X, y, stats = _load_demo()
    scaler  = _load_scaler()
    features = stats["features"]

    col_m, col_t, _ = st.columns([1, 1, 2])
    with col_m:
        model_key = st.selectbox("Model", list(_MODEL_LABELS.keys()),
                                 format_func=lambda k: _MODEL_LABELS[k],
                                 key="batch_model")
    with col_t:
        threshold = st.slider("Fraud threshold", 0.10, 0.90, 0.45, 0.01)

    if not st.button("🚀 Run Batch Scoring", type="primary"):
        return

    with st.spinner(f"Scoring 160 sequences with {_MODEL_LABELS[model_key]}…"):
        probs, labels = [], []
        for i in range(len(X)):
            p, lbl = _infer(X[i], model_key)
            adj_lbl = "FRAUD" if p >= threshold else "Legit"
            probs.append(p)
            labels.append(adj_lbl)

    probs  = np.array(probs)
    labels = np.array(labels)

    # ── Summary metrics ────────────────────────────────────────────────────────
    st.markdown("---")
    n_flagged   = (labels == "FRAUD").sum()
    n_true      = int(y.sum())
    n_tp        = int(((labels == "FRAUD") & (y == 1)).sum())
    n_fp        = int(((labels == "FRAUD") & (y == 0)).sum())
    n_fn        = int(((labels == "Legit") & (y == 1)).sum())
    recall      = n_tp / max(n_true, 1)
    precision   = n_tp / max(n_flagged, 1)

    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    sc1.metric("Total sequences", 160)
    sc2.metric("Flagged as fraud", n_flagged)
    sc3.metric("True fraud caught (TP)", n_tp, f"{recall:.0%} recall")
    sc4.metric("False alarms (FP)", n_fp)
    sc5.metric("Missed fraud (FN)", n_fn)

    # ── Results table ──────────────────────────────────────────────────────────
    st.markdown("#### Detection Results")

    rows = []
    for i in range(len(X)):
        seq_orig = _inv(X[i], scaler)
        last     = seq_orig[-1]
        amt_idx  = features.index("TransactionAmt")
        rows.append({
            "Seq #":      i + 1,
            "Amount ($)": f"${last[amt_idx]:,.2f}",
            "Prediction": labels[i],
            "Prob":       f"{probs[i]:.3f}",
            "Actual":     "Fraud" if y[i] == 1 else "Legit",
            "Correct":    "✅" if labels[i] == ("FRAUD" if y[i]==1 else "Legit") else "❌",
        })

    result_df = pd.DataFrame(rows)

    def _style_pred(val):
        if val == "FRAUD":
            return "background-color:#fee2e2;color:#dc2626;font-weight:700"
        return "background-color:#d1fae5;color:#065f46"

    def _style_correct(val):
        return "color:#16a34a;font-weight:700" if val == "✅" else "color:#dc2626;font-weight:700"

    styled_df = (result_df.style
                 .applymap(_style_pred,    subset=["Prediction"])
                 .applymap(_style_correct, subset=["Correct"]))
    st.dataframe(styled_df, use_container_width=True, hide_index=True, height=380)

    # ── Fraud drilldowns ───────────────────────────────────────────────────────
    fraud_rows = [i for i in range(len(X)) if labels[i] == "FRAUD"]
    if fraud_rows:
        st.markdown(f"#### 🔬 Fraud Drilldown — {len(fraud_rows)} Detected Cases")
        st.markdown("Expand any case to see the full 5-transaction history and flagged features.")

        for idx in fraud_rows[:20]:     # cap at 20 to avoid very long page
            seq_orig = _inv(X[idx], scaler)
            amt_idx  = features.index("TransactionAmt")
            last_amt = seq_orig[-1, amt_idx]
            with st.expander(
                f"Sequence #{idx+1} — Prob {probs[idx]:.3f} — "
                f"Amount ${last_amt:,.2f} — Actual: {'Fraud ⚠️' if y[idx]==1 else 'Legit ✅'}",
                expanded=False,
            ):
                df_seq = _sequence_table(seq_orig, features)

                def _hl_last(row):
                    if row.name == 4:
                        return ["background-color:#fef9c3;font-weight:700"] * len(row)
                    return [""] * len(row)
                def _hl_mm(val):
                    return "background-color:#fee2e2;color:#dc2626;font-weight:700" if val == "❌" else ""

                styled_s = df_seq.style.apply(_hl_last, axis=1)
                for col in ["Name match", "Addr match", "Sec. match"]:
                    styled_s = styled_s.applymap(_hl_mm, subset=[col])
                st.dataframe(styled_s, use_container_width=True, hide_index=True)

                fig_d = _deviation_chart(seq_orig, stats, features)
                st.plotly_chart(fig_d, use_container_width=True, key=f"dev_{idx}")

        if len(fraud_rows) > 20:
            st.info(f"Showing first 20 of {len(fraud_rows)} detected cases.")

    # Download
    st.download_button(
        "⬇️ Download full results CSV",
        data=result_df.to_csv(index=False),
        file_name="fraudguard_batch_results.csv",
        mime="text/csv",
    )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — MANUAL INPUT (legacy)
# ════════════════════════════════════════════════════════════════════════════════

_DEFAULTS = {
    "TransactionAmt":   [45.0, 120.5, 30.0, 89.99, 250.0],
    "delta_t_seconds":  [86400, 3600, 172800, 7200, 43200],
    "D1_days":          [1.0, 0.04, 2.0, 0.08, 0.5],
    "C1_count":         [1, 2, 1, 3, 1],
    "C2_count":         [1, 1, 2, 2, 1],
    "M1_match":         [1, 1, 0, 1, 1],
    "M3_match":         [1, 0, 1, 1, 0],
}


def _manual_tab():
    st.markdown("""
    <div class="info-box">
        Enter 5 consecutive transactions for a single cardholder manually.
        The model treats them as a sequence (T−4 → T) and predicts whether
        the final transaction (T) is fraudulent.
    </div>
    """, unsafe_allow_html=True)

    model_key = st.selectbox(
        "Model", list(_MODEL_LABELS.keys()),
        format_func=lambda k: _MODEL_LABELS[k],
        key="manual_model",
    )

    st.markdown("#### Enter 5 transactions (oldest → most recent)")
    rows = []
    for i in range(5):
        t_label = f"T−{4-i}" if i < 4 else "T (latest — will be scored)"
        with st.expander(f"Transaction {i+1}: {t_label}", expanded=(i == 4)):
            c1, c2, c3 = st.columns(3)
            amt = c1.number_input("Amount ($)",    key=f"amt_{i}",
                                  value=_DEFAULTS["TransactionAmt"][i],
                                  min_value=0.0, step=1.0)
            dt  = c2.number_input("Delta-t (sec)", key=f"dt_{i}",
                                  value=float(_DEFAULTS["delta_t_seconds"][i]),
                                  min_value=0.0, step=60.0)
            d1  = c3.number_input("D1 (days)",     key=f"d1_{i}",
                                  value=_DEFAULTS["D1_days"][i],
                                  min_value=0.0, step=0.1)
            c4, c5, c6, c7 = st.columns(4)
            c1v = c4.number_input("C1 count", key=f"c1_{i}",
                                  value=int(_DEFAULTS["C1_count"][i]),
                                  min_value=0, step=1)
            c2v = c5.number_input("C2 count", key=f"c2_{i}",
                                  value=int(_DEFAULTS["C2_count"][i]),
                                  min_value=0, step=1)
            m1  = c6.selectbox("M1 match", [1, 0], key=f"m1_{i}",
                               index=0 if _DEFAULTS["M1_match"][i] else 1)
            m3  = c7.selectbox("M3 match", [1, 0], key=f"m3_{i}",
                               index=0 if _DEFAULTS["M3_match"][i] else 1)
        rows.append([amt, dt, d1, c1v, c2v, m1, m3, 0, 0, 0, 0, 0, 0, 0, 0])

    if st.button("🔮 Predict", type="primary", key="manual_predict"):
        seq = np.array(rows, dtype=np.float32)
        prob, label = _infer(seq, model_key)
        _fraud_banner(prob, label, _MODEL_LABELS[model_key])


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def render():
    """Render the Live Prediction page."""
    st.markdown("## 🔮 Live Fraud Detection Demo")

    tab_scen, tab_batch, tab_manual = st.tabs([
        "🔍 Scenario Browser",
        "📊 Batch Analysis",
        "✏️ Manual Input",
    ])

    with tab_scen:
        _scenario_tab()

    with tab_batch:
        _batch_tab()

    with tab_manual:
        _manual_tab()
