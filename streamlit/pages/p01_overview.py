"""
Page 1 — Overview
==================
Hero banner, pipeline summary, 3-model status cards, and quick-stat metrics.
"""

import streamlit as st
import plotly.graph_objects as go


def render():
    # ── Hero ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1e1b4b,#4338ca);
                border-radius:12px; padding:32px 36px; margin-bottom:28px;">
        <div style="font-size:2.2rem; font-weight:800; color:#fff; letter-spacing:1px;">
            🛡️ FraudGuard
        </div>
        <div style="font-size:1.05rem; color:#c7d2fe; margin-top:6px; max-width:640px;">
            Sequential credit-card fraud detection using recurrent neural networks.
            We model each cardholder's transaction history as a time series and train
            three architectures — LSTM, GRU, and Bidirectional LSTM — to flag
            fraudulent activity in real time.
        </div>
        <div style="margin-top:20px;">
            <span class="badge-model">LSTM</span>
            <span class="badge-model">GRU</span>
            <span class="badge-model">BiLSTM</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Quick stats ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Transactions", "590,540")
    c2.metric("Fraud Rate", "3.5 %")
    c3.metric("Unique Cardholders", "~138 K")
    c4.metric("Sequence Length", "5 steps")

    st.markdown("<hr style='margin:20px 0;'>", unsafe_allow_html=True)

    # ── Model Leaderboard ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Model Leaderboard (demo values)</div>',
                unsafe_allow_html=True)

    from utils.data_loader import load_all_metrics
    metrics = load_all_metrics()

    rows = [
        {"Model": "🥇 Bidirectional LSTM", "key": "bilstm",
         "AUC-ROC": metrics["bilstm"]["auc"],
         "F1":      metrics["bilstm"]["f1"],
         "Precision": metrics["bilstm"]["precision"],
         "Recall":  metrics["bilstm"]["recall"],
         "Params":  f'{metrics["bilstm"]["params"]:,}'},
        {"Model": "🥈 LSTM", "key": "lstm",
         "AUC-ROC": metrics["lstm"]["auc"],
         "F1":      metrics["lstm"]["f1"],
         "Precision": metrics["lstm"]["precision"],
         "Recall":  metrics["lstm"]["recall"],
         "Params":  f'{metrics["lstm"]["params"]:,}'},
        {"Model": "🥉 GRU", "key": "gru",
         "AUC-ROC": metrics["gru"]["auc"],
         "F1":      metrics["gru"]["f1"],
         "Precision": metrics["gru"]["precision"],
         "Recall":  metrics["gru"]["recall"],
         "Params":  f'{metrics["gru"]["params"]:,}'},
    ]

    import pandas as pd
    df = pd.DataFrame(rows).drop(columns=["key"])
    st.dataframe(
        df.style
          .format({"AUC-ROC": "{:.4f}", "F1": "{:.4f}",
                   "Precision": "{:.4f}", "Recall": "{:.4f}"})
          .background_gradient(subset=["AUC-ROC", "F1"], cmap="Blues"),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("<hr style='margin:20px 0;'>", unsafe_allow_html=True)

    # ── Pipeline diagram ─────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Data & Modelling Pipeline</div>',
                unsafe_allow_html=True)

    steps = [
        ("1", "Raw CSV\nDownload", "#6366f1"),
        ("2", "Cardholder\nUID", "#8b5cf6"),
        ("3", "Sort &\nDelta-t", "#a855f7"),
        ("4", "15 Feature\nSelection", "#ec4899"),
        ("5", "Sliding\nWindow (5)", "#f43f5e"),
        ("6", "Scale &\nSplit", "#ef4444"),
        ("7", "Train\nLSTM/GRU/BiLSTM", "#f97316"),
        ("8", "Evaluate &\nCompare", "#eab308"),
        ("9", "Deploy\nStreamlit", "#22c55e"),
    ]

    fig = go.Figure()
    for i, (num, label, color) in enumerate(steps):
        # Node box
        fig.add_trace(go.Scatter(
            x=[i], y=[0],
            mode="markers+text",
            marker=dict(size=48, color=color, line=dict(color="#fff", width=2)),
            text=[num],
            textfont=dict(color="white", size=14, family="Arial Black"),
            textposition="middle center",
            hovertext=label.replace("\n", " "),
            hoverinfo="text",
            showlegend=False,
        ))
        # Label below
        fig.add_annotation(x=i, y=-0.18, text=label,
                           showarrow=False, font=dict(size=10, color="#374151"),
                           align="center")
        # Arrow
        if i < len(steps) - 1:
            fig.add_annotation(
                x=i + 0.62, y=0, ax=i + 0.38, ay=0,
                xref="x", yref="y", axref="x", ayref="y",
                arrowhead=2, arrowcolor="#9ca3af", arrowsize=1.2, arrowwidth=1.5,
            )

    fig.update_layout(
        height=180, margin=dict(l=20, r=20, t=10, b=50),
        xaxis=dict(visible=False, range=[-0.6, len(steps) - 0.4]),
        yaxis=dict(visible=False, range=[-0.45, 0.35]),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#f8fafc",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<hr style='margin:20px 0;'>", unsafe_allow_html=True)

    # ── Team structure ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Team & Ownership</div>',
                unsafe_allow_html=True)

    # Team member data
    TEAM = [
        {
            "name": "Rolando Vazquezrodriguez",
            "student_id": "101580328",
            "email": "rolando.vazquezrodriguez@georgebrown.ca",
            "github": "https://github.com/rolvr",
            "github_handle": "rolvr",
            "role": "Project Manager · Pair 1 (LSTM)",
            "bg": "#dbeafe", "accent": "#1d4ed8", "sub": "#2563eb", "icon": "🎯",
            "badge": "PM · LSTM",
        },
        {
            "name": "Diana Moreno Pamoreno",
            "student_id": "101567372",
            "email": "101567372@georgebrown.ca",
            "github": "https://github.com/dipamoreno-cyber",
            "github_handle": "dipamoreno-cyber",
            "role": "Pair 1 — LSTM Model",
            "bg": "#dbeafe", "accent": "#1d4ed8", "sub": "#2563eb", "icon": "🧠",
            "badge": "Pair 1 · LSTM",
        },
        {
            "name": "Sarathkumar Raju",
            "student_id": "101589631",
            "email": "Sarathkumar.Raju@georgebrown.ca",
            "github": "https://github.com/sarath3098",
            "github_handle": "sarath3098",
            "role": "Pair 2 — GRU Model",
            "bg": "#d1fae5", "accent": "#065f46", "sub": "#059669", "icon": "⚡",
            "badge": "Pair 2 · GRU",
        },
        {
            "name": "Muthu Kumaran L",
            "student_id": "101545626",
            "email": "101545626@georgebrown.ca",
            "github": "https://github.com/muthukumaranL",
            "github_handle": "muthukumaranL",
            "role": "Pair 2 — GRU Model",
            "bg": "#d1fae5", "accent": "#065f46", "sub": "#059669", "icon": "⚡",
            "badge": "Pair 2 · GRU",
        },
        {
            "name": "Ricardo Varela",
            "student_id": "101272281",
            "email": "ricardo.varela@georgebrown.ca",
            "github": "https://github.com/RV922",
            "github_handle": "RV922",
            "role": "Pair 3 — BiLSTM Model",
            "bg": "#fce7f3", "accent": "#9d174d", "sub": "#be185d", "icon": "🔁",
            "badge": "Pair 3 · BiLSTM",
        },
        {
            "name": "Hessam Motahari",
            "student_id": "101644957",
            "email": "hessam.motahari@georgebrown.ca",
            "github": "https://github.com/curvedastroid",
            "github_handle": "curvedastroid",
            "role": "Pair 3 · Data Preparation · Streamlit",
            "bg": "#ede9fe", "accent": "#4338ca", "sub": "#7c3aed", "icon": "🛠️",
            "badge": "Pair 3 · Data · App",
        },
    ]

    def _member_card(m):
        return f"""
        <div style='background:{m["bg"]};border-radius:12px;padding:16px 14px;
                    height:100%;box-sizing:border-box;'>
            <div style='font-size:1.8rem;text-align:center;margin-bottom:6px;'>{m["icon"]}</div>
            <div style='font-weight:800;font-size:0.88rem;color:{m["accent"]};
                        text-align:center;line-height:1.3;min-height:2.4em;'>{m["name"]}</div>
            <div style='text-align:center;margin:6px 0 4px;'>
                <span style='background:{m["sub"]};color:#fff;border-radius:999px;
                             padding:2px 10px;font-size:0.72rem;font-weight:700;'>
                    {m["badge"]}
                </span>
            </div>
            <div style='font-size:0.74rem;color:#374151;margin-top:8px;line-height:1.6;'>
                <div>🎓 <span style='color:#6b7280;'>ID:</span> {m["student_id"]}</div>
                <div>✉️ <a href="mailto:{m["email"]}"
                           style='color:{m["sub"]};text-decoration:none;word-break:break-all;
                                  font-size:0.72rem;'>{m["email"]}</a></div>
                <div>🐙 <a href="{m["github"]}" target="_blank"
                           style='color:{m["sub"]};text-decoration:none;'>
                           github.com/{m["github_handle"]}</a></div>
            </div>
            <div style='font-size:0.72rem;color:{m["sub"]};margin-top:8px;
                        font-style:italic;text-align:center;'>{m["role"]}</div>
        </div>"""

    # 3-column × 2-row grid
    row1 = st.columns(3)
    row2 = st.columns(3)
    for col, member in zip(row1, TEAM[:3]):
        with col:
            st.markdown(_member_card(member), unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    for col, member in zip(row2, TEAM[3:]):
        with col:
            st.markdown(_member_card(member), unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Pair summary strip
    st.markdown("""
    <div style='display:flex;gap:10px;flex-wrap:wrap;margin-top:8px;'>
        <div style='flex:1;min-width:160px;background:#dbeafe;border-radius:8px;
                    padding:10px 14px;border-left:4px solid #2563eb;'>
            <div style='font-weight:700;font-size:0.82rem;color:#1d4ed8;'>Pair 1 — LSTM</div>
            <div style='font-size:0.78rem;color:#374151;margin-top:2px;'>
                Rolando Vazquezrodriguez &amp; Diana Moreno Pamoreno</div>
        </div>
        <div style='flex:1;min-width:160px;background:#d1fae5;border-radius:8px;
                    padding:10px 14px;border-left:4px solid #059669;'>
            <div style='font-weight:700;font-size:0.82rem;color:#065f46;'>Pair 2 — GRU</div>
            <div style='font-size:0.78rem;color:#374151;margin-top:2px;'>
                Sarathkumar Raju &amp; Muthu Kumaran L</div>
        </div>
        <div style='flex:1;min-width:160px;background:#fce7f3;border-radius:8px;
                    padding:10px 14px;border-left:4px solid #be185d;'>
            <div style='font-weight:700;font-size:0.82rem;color:#9d174d;'>Pair 3 — BiLSTM</div>
            <div style='font-size:0.78rem;color:#374151;margin-top:2px;'>
                Ricardo Varela &amp; Hessam Motahari</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
