"""
Page 6 — Documentation / Project Report
=========================================
Interactive report with section navigation sidebar, embedded PDF viewer,
and download buttons for both .docx and .pdf formats.
"""

import os
import base64
import streamlit as st


# ── Path helpers ──────────────────────────────────────────────────────────────

def _project_root() -> str:
    """Walk up from this file until finding the notebooks/ directory."""
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        if os.path.exists(os.path.join(cur, "notebooks")):
            return cur
        cur = os.path.dirname(cur)
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _pdf_b64(path: str):
    """Return base64-encoded PDF string, or None if file missing."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ── Section registry ──────────────────────────────────────────────────────────

SECTIONS = [
    ("overview",      "📋 Overview"),
    ("dataset",       "📊 Dataset Selection"),
    ("assessment",    "🔍 Data Assessment"),
    ("pipeline",      "⚙️ Data Pipeline"),
    ("architecture",  "🧠 Model Architectures"),
    ("training",      "🏋️ Training Config"),
    ("results",       "📈 Results & Analysis"),
    ("conclusion",    "✅ Conclusion"),
    ("team",          "👥 Team"),
    ("report",        "📄 Full Report (PDF)"),
]


# ── Individual section renderers ──────────────────────────────────────────────

def _section_overview():
    st.markdown("### 📋 Project Overview")
    st.markdown("""
    <div class="info-box">
        <b>FraudGuard</b> reframes credit card fraud detection as a
        <b>sequential modelling problem</b>. Instead of scoring transactions in
        isolation, we model each cardholder's recent transaction history as a
        time series and train three RNN architectures to detect anomalous patterns
        that only emerge across multiple steps.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", "IEEE-CIS 2019")
    c2.metric("Transactions", "590,540")
    c3.metric("Fraud Rate", "3.5 %")
    c4.metric("Sequence Length", "5 steps")

    st.markdown("""
    **Key insight:** A single \\$300 purchase looks legitimate. But \\$300 followed
    30 seconds later by \\$800, then \\$1,200 at an overseas merchant is a strong
    fraud signal — one that sequential models can capture but tabular classifiers cannot.

    Three architectures are compared under identical conditions:

    | Architecture | Params | AUC-ROC |
    |---|---|---|
    | GRU | 25,377 | **0.8323** |
    | LSTM | 33,313 | 0.8305 |
    | Bidirectional LSTM | 83,009 | 0.8182 |
    """)


def _section_dataset():
    st.markdown("### 📊 Dataset Selection")
    st.markdown("""
    **Shortlisting criteria** used to evaluate candidate datasets:
    - Real-world records (not synthetic)
    - ≥ 500,000 transactions for deep learning viability
    - Temporal dimension (timestamps) to construct sequences
    - Labelled ground truth (confirmed fraud / legitimate)
    - Publicly available, no personally identifiable information
    """)

    st.markdown("**Datasets evaluated:**")
    import pandas as pd
    df = pd.DataFrame([
        {"Dataset": "IEEE-CIS Fraud Detection (Kaggle 2019)",
         "Transactions": "590,540", "Features": "394 + 41",
         "Temporal": "✅ Yes", "Selected": "✅ Yes"},
        {"Dataset": "PaySim (Synthetic Mobile Money)",
         "Transactions": "6,362,620", "Features": "11",
         "Temporal": "⚠️ Partial", "Selected": "❌ No"},
        {"Dataset": "Credit Card Fraud 2013 (Kaggle)",
         "Transactions": "284,807", "Features": "28 (PCA)",
         "Temporal": "❌ 1-day", "Selected": "❌ No"},
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("""
    **Why IEEE-CIS won:**
    1. `TransactionDT` enables true chronological sequencing per cardholder
    2. 590,540 transactions — sufficient for RNN training without overfitting
    3. 435 total features including device/network identity metadata
    4. Realistic 28:1 class imbalance — representative of production fraud rates
    5. Kaggle community benchmarks provide an external AUC-ROC reference frame
    """)


def _section_assessment():
    st.markdown("### 🔍 Initial Dataset Assessment & Challenges")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Class Imbalance", "Missing Values", "M-Flag Bug", "UID Construction"
    ])

    with tab1:
        st.markdown("""
        **28:1 ratio** — 96.5 % legitimate, 3.5 % fraud.

        A naive "always predict legitimate" classifier scores 96.5 % accuracy
        yet catches **zero fraud**. Standard accuracy is meaningless here.

        **Resolution:** Compute class weights from training data and pass to
        `model.fit()`. No SMOTE, no undersampling — the distribution is preserved.

        | Class | Weight |
        |---|---|
        | 0 — Legitimate | 0.519 |
        | 1 — Fraud | **13.72** |

        Each missed fraud is penalised ~26× more than a missed legitimate
        transaction in the loss function.
        """)

    with tab2:
        st.markdown("""
        The merged dataset has **435 columns**. Many V-series features (V1–V339)
        had > 50 % missing values.

        - **V-series (Vesta):** Anonymised; > 60 % had > 50 % null rate → select only top 3
        - **D-series:** Days since various events; D1 had 22 % null rate
        - **C-series:** Count features (cards/addresses linked); dense and informative
        - **M-series:** Match flags — stored as strings (see next tab)

        **Resolution:** Select 15 high-signal features; fill remaining NaNs with
        per-column median.
        """)

    with tab3:
        st.markdown("""
        **Critical bug discovered during integration testing:**

        M-series columns (M1, M3, M6) are stored as the character strings
        `'T'` and `'F'` rather than binary integers. NumPy's
        `astype(np.float32)` raises a `ValueError` when it encounters these.

        **Fix applied in Step 6 of the pipeline:**
        ```python
        M_COLS = ['M1', 'M3', 'M6']
        for col in M_COLS:
            if col in df.columns:
                df[col] = df[col].map({'T': 1, 'F': 0}).fillna(0).astype(np.int8)
        ```
        This conversion must happen **before** the NaN fill loop and
        **before** sequence tensor construction.
        """)

    with tab4:
        st.markdown("""
        The dataset has **no explicit cardholder ID**. A composite proxy key
        was engineered from card and address fields:

        ```python
        uid = card1.astype(str) + '_' + addr1.astype(str)
        ```

        | Metric | Value |
        |---|---|
        | Unique UIDs | 39,974 |
        | Mean transactions / UID | 14.8 |
        | Max transactions / UID | 9,928 |

        NaN values in card1/addr1 are replaced with `-999` before concatenation
        to prevent UID collapse.
        """)


def _section_pipeline():
    st.markdown("### ⚙️ Data Pipeline — 10 Steps")
    st.markdown(
        "Implemented in `notebooks/00_data_pipeline.ipynb` "
        "· Owner: PM · Environment: Local Anaconda"
    )

    steps = [
        ("1",  "Download & Verify",
         "Download `train_transaction.csv` + `train_identity.csv` from Kaggle. "
         "Verify files exist and are non-empty."),
        ("2",  "Load & Merge",
         "Load both CSVs with `pd.read_csv()`. Left-join on `TransactionID`. "
         "Result: 590,540 rows × 434 columns."),
        ("3",  "Exploratory Analysis",
         "Class distribution bar chart, TransactionAmt histogram, D1 distribution. "
         "Saved as `eda_overview.png`."),
        ("4",  "Cardholder UID",
         "`uid = card1 + '_' + addr1`. Fill NaN with -999 before concatenation "
         "→ 39,974 unique UIDs."),
        ("5",  "Sort & Delta-t",
         "Sort by `uid` then `TransactionDT`. Compute `delta_t = diff()` per group "
         "(seconds since previous transaction)."),
        ("6",  "Feature Selection",
         "Select 15 features. Convert M-flag 'T'/'F' strings → 1/0. "
         "Fill remaining NaNs with column median."),
        ("7",  "Sliding Window",
         "`SEQ_LEN = 5`. Slide over each cardholder's sorted transactions. "
         "Label = `isFraud` of the final step."),
        ("8",  "Train / Val / Test Split",
         "70 % train / 15 % val / 15 % test. Stratified on `isFraud`. "
         "`random_state = 42`."),
        ("9",  "Normalisation",
         "Fit `MinMaxScaler` on X_train ONLY. Transform X_val and X_test. "
         "Save `scaler.pkl` for inference."),
        ("10", "Save Artefacts",
         "Save `X_train/val/test.npy`, `y_train/val/test.npy`, "
         "`scaler.pkl`, `class_weights.json`, `meta.json`."),
    ]

    for num, title, body in steps:
        with st.expander(f"Step {num}: {title}"):
            st.markdown(body)

    st.markdown("---")
    st.markdown("**Output tensor shapes:**")
    import pandas as pd
    df = pd.DataFrame([
        {"Array": "X_train", "Shape": "(348,676 × 5 × 15)", "Size": "104 MB"},
        {"Array": "X_val",   "Shape": "(74,716 × 5 × 15)",  "Size": "22 MB"},
        {"Array": "X_test",  "Shape": "(74,717 × 5 × 15)",  "Size": "22 MB"},
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)


def _section_architecture():
    st.markdown("### 🧠 Model Architectures")

    root = _project_root()
    arch_tabs = st.tabs(["LSTM — Pair 1", "GRU — Pair 2", "BiLSTM — Pair 3"])

    archs = [
        ("LSTM", "01_lstm_pair1.ipynb",
         "Long Short-Term Memory uses **three gates** (input, forget, output) and a separate "
         "cell state to selectively remember and forget information across time steps.",
         "Input (batch, 5, 15)\n"
         "  └─ Masking(mask_value=0.)          # ignores zero-padded steps\n"
         "  └─ LSTM(64, return_sequences=True)\n"
         "  └─ BatchNormalization + Dropout(0.3)\n"
         "  └─ LSTM(32, return_sequences=False)\n"
         "  └─ BatchNormalization + Dropout(0.3)\n"
         "  └─ Dense(1, activation='sigmoid')\n"
         "  Parameters: 33,313",
         "models/lstm/lstm_training_curves.png"),

        ("GRU", "02_gru_pair2.ipynb",
         "Gated Recurrent Units merge the input and forget gates into a single **update gate**, "
         "reducing parameters by ~25 % vs LSTM while achieving comparable accuracy on short sequences.",
         "Input (batch, 5, 15)\n"
         "  └─ Masking(mask_value=0.)\n"
         "  └─ GRU(64, return_sequences=True)\n"
         "  └─ BatchNormalization + Dropout(0.3)\n"
         "  └─ GRU(32, return_sequences=False)\n"
         "  └─ BatchNormalization + Dropout(0.3)\n"
         "  └─ Dense(1, activation='sigmoid')\n"
         "  Parameters: 25,377",
         "models/gru/gru_training_curves.png"),

        ("BiLSTM", "03_bilstm_pair3.ipynb",
         "Bidirectional LSTM processes the 5-step window in **both forward and backward** "
         "directions and concatenates the hidden states, giving the model context from both "
         "ends of the sequence.",
         "Input (batch, 5, 15)\n"
         "  └─ Masking(mask_value=0.)\n"
         "  └─ Bidirectional(LSTM(64), merge='concat')\n"
         "  └─ BatchNormalization + Dropout(0.3)\n"
         "  └─ Bidirectional(LSTM(32), merge='concat')\n"
         "  └─ BatchNormalization + Dropout(0.3)\n"
         "  └─ Dense(1, activation='sigmoid')\n"
         "  Parameters: 83,009",
         "models/bilstm/bilstm_training_curves.png"),
    ]

    for tab, (name, nb, description, arch, img_rel) in zip(arch_tabs, archs):
        with tab:
            st.markdown(f"**Notebook:** `{nb}`")
            st.markdown(description)
            st.code(arch, language="text")
            img_path = os.path.join(root, img_rel)
            if os.path.exists(img_path):
                st.image(img_path, use_container_width=True,
                         caption=f"{name} — Loss & AUC-ROC training curves")
            else:
                st.info(f"Training curve image not found: `{img_rel}`")


def _section_training():
    st.markdown("### 🏋️ Training Configuration")
    st.markdown(
        "All three models share identical hyperparameters — "
        "only the recurrent layer type differs."
    )

    import pandas as pd
    df = pd.DataFrame([
        {"Parameter": "Optimizer",         "Value": "Adam, lr = 0.001"},
        {"Parameter": "Loss function",      "Value": "Binary cross-entropy"},
        {"Parameter": "Batch size",         "Value": "256"},
        {"Parameter": "Max epochs",         "Value": "50 (EarlyStopping triggers well before this)"},
        {"Parameter": "EarlyStopping",
         "Value": "monitor=val_auc, patience=5, restore_best_weights=True"},
        {"Parameter": "ReduceLROnPlateau",  "Value": "factor=0.5, patience=3, min_lr=1e-5"},
        {"Parameter": "ModelCheckpoint",    "Value": "save_best_only=True, monitor=val_auc"},
        {"Parameter": "Class weight",       "Value": "{0: 0.519,  1: 13.72}"},
        {"Parameter": "Decision threshold", "Value": "0.45  (tuned on validation PR curve)"},
        {"Parameter": "Masking layer",      "Value": "mask_value=0.0 — ignores zero-padded timesteps"},
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.info(
        "**Why 50 epochs?** EarlyStopping with patience=5 is the real stopping "
        "mechanism. Models converge between epoch 15–25. 50 is a safe ceiling "
        "that is never reached in practice."
    )


def _section_results():
    st.markdown("### 📈 Results & Analysis")

    root = _project_root()

    import pandas as pd
    df = pd.DataFrame([
        {"Rank": "🥇 1", "Model": "GRU",
         "AUC-ROC": 0.8323, "F1": 0.1788, "Precision": 0.1013, "Recall": 0.7619,
         "Params": "25,377"},
        {"Rank": "🥈 2", "Model": "LSTM",
         "AUC-ROC": 0.8305, "F1": 0.1774, "Precision": 0.1005, "Recall": 0.7550,
         "Params": "33,313"},
        {"Rank": "🥉 3", "Model": "BiLSTM",
         "AUC-ROC": 0.8182, "F1": 0.1687, "Precision": 0.0952, "Recall": 0.7414,
         "Params": "83,009"},
    ])
    st.dataframe(
        df.style
          .format({"AUC-ROC": "{:.4f}", "F1": "{:.4f}",
                   "Precision": "{:.4f}", "Recall": "{:.4f}"})
          .background_gradient(subset=["AUC-ROC", "F1", "Recall"], cmap="Greens"),
        use_container_width=True, hide_index=True,
    )

    roc_path = os.path.join(root, "evaluation", "roc_comparison.png")
    cm_path  = os.path.join(root, "evaluation", "confusion_matrices.png")

    col_roc, col_txt = st.columns([1, 1])
    with col_roc:
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curve — All Models",
                     use_container_width=True)
    with col_txt:
        st.markdown("""
        **ROC Analysis:**
        - All models substantially outperform random (AUC = 0.5)
        - GRU and LSTM curves nearly overlap — architecture is secondary
        - BiLSTM underperforms despite 83K params — bidirectional context
          adds no benefit for causal 5-step sequences
        - AUC gap between models is only 0.014 — feature engineering
          matters more than architecture choice for this dataset
        """)

    if os.path.exists(cm_path):
        st.image(cm_path, caption="Confusion Matrices at Threshold = 0.45",
                 use_container_width=True)

    st.markdown("""
    **Precision–Recall trade-off:** The ~10 % precision means ~9 false alarms
    per confirmed fraud. In production this is addressed by raising the threshold,
    adding a secondary review tier, or using the raw fraud probability as a risk
    score rather than a binary alert. The 76 % recall means 3 in 4 true fraud
    cases are caught — far superior to zero-detection by a naive classifier.
    """)


def _section_conclusion():
    st.markdown("### ✅ Conclusion")
    st.markdown("""
    <div class="info-box">
        <b>Winner: GRU</b> — highest AUC-ROC (0.8323), highest recall (76.2 %), and the
        smallest model (25,377 parameters). For production with latency constraints,
        GRU is the recommended architecture.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    **Key takeaways:**

    1. **Sequential framing works.** Modelling 5-transaction windows captures temporal
       fraud signals that flat transaction classifiers cannot.

    2. **GRU ≈ LSTM for short sequences.** The simplified gating of GRU is sufficient
       for SEQ_LEN=5; LSTM adds 8 K parameters with negligible AUC gain.

    3. **BiLSTM is the wrong tool here.** Bidirectionality assumes context from future
       steps — which don't exist at inference time in a causal fraud detection system.

    4. **The pipeline is the critical factor.** The composite UID, delta_t feature,
       M-flag string fix, and class-weight strategy each contributed more to performance
       than the architectural differences between models.

    **Limitations & next steps:**
    - SHAP explainability for per-feature contribution
    - Longer windows (SEQ_LEN = 10, 20) to capture slower fraud patterns
    - Include identity features (device, browser, network) from `train_identity.csv`
    - Online learning for adaptation to evolving fraud patterns
    - Automated threshold optimisation on the validation PR curve
    """)


def _section_team():
    st.markdown("### 👥 Project Team")
    st.markdown("**GBC AI/ML Development Program 2026 — Applied Mathematics for Deep Learning I**")

    TEAM = [
        ("🎯", "Rolando Vazquezrodriguez", "101580328",
         "rolando.vazquezrodriguez@georgebrown.ca",
         "https://github.com/rolvr", "rolvr",
         "Project Manager · Pair 1 (LSTM)"),
        ("🧠", "Diana Moreno Pamoreno", "101567372",
         "101567372@georgebrown.ca",
         "https://github.com/dipamoreno-cyber", "dipamoreno-cyber",
         "Pair 1 — LSTM Model"),
        ("⚡", "Sarathkumar Raju", "101589631",
         "Sarathkumar.Raju@georgebrown.ca",
         "https://github.com/sarath3098", "sarath3098",
         "Pair 2 — GRU Model"),
        ("⚡", "Muthu Kumaran L", "101545626",
         "101545626@georgebrown.ca",
         "https://github.com/muthukumaranL", "muthukumaranL",
         "Pair 2 — GRU Model"),
        ("🔁", "Ricardo Varela", "101272281",
         "ricardo.varela@georgebrown.ca",
         "https://github.com/RV922", "RV922",
         "Pair 3 — BiLSTM Model"),
        ("🛠️", "Hessam Motahari", "101644957",
         "hessam.motahari@georgebrown.ca",
         "https://github.com/curvedastroid", "curvedastroid",
         "Pair 3 · Data Preparation · Streamlit"),
    ]

    import pandas as pd
    rows = []
    for icon, name, sid, email, gh, _, role in TEAM:
        rows.append({
            "Member":     f"{icon}  {name}",
            "Student ID": sid,
            "Email":      email,
            "GitHub":     gh,
            "Role":       role,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("""
    | Pair | Members | Model | Notebook |
    |---|---|---|---|
    | Pair 1 | Rolando Vazquezrodriguez · Diana Moreno Pamoreno | LSTM | `01_lstm_pair1.ipynb` |
    | Pair 2 | Sarathkumar Raju · Muthu Kumaran L | GRU | `02_gru_pair2.ipynb` |
    | Pair 3 | Ricardo Varela · Hessam Motahari | BiLSTM | `03_bilstm_pair3.ipynb` |
    | Data Pipeline | Hessam Motahari | Pipeline | `00_data_pipeline.ipynb` |
    """)


def _section_report(root: str):
    st.markdown("### 📄 Full Project Report")

    docx_path = os.path.join(root, "FraudGuard_Report.docx")
    pdf_path  = os.path.join(root, "FraudGuard_Report.pdf")

    # ── Download buttons ─────────────────────────────────────────────────────
    dl_col1, dl_col2, _ = st.columns([1, 1, 2])
    with dl_col1:
        if os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                st.download_button(
                    "⬇️ Download PDF",
                    data=f.read(),
                    file_name="FraudGuard_Report.pdf",
                    mime="application/pdf",
                    type="primary",
                )
        else:
            st.warning("PDF not found.")
    with dl_col2:
        if os.path.exists(docx_path):
            with open(docx_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Word (.docx)",
                    data=f.read(),
                    file_name="FraudGuard_Report.docx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument"
                        ".wordprocessingml.document"
                    ),
                )
        else:
            st.warning("DOCX not found.")

    st.markdown("---")

    # ── Embedded PDF viewer ──────────────────────────────────────────────────
    b64 = _pdf_b64(pdf_path)
    if b64:
        st.markdown("**Embedded Report Viewer** *(scroll to browse all pages)*")
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="820px" '
            f'style="border:1px solid #e5e7eb;border-radius:8px;" '
            f'type="application/pdf">'
            f'<p>Your browser does not support embedded PDFs. '
            f'<a href="data:application/pdf;base64,{b64}" '
            f'download="FraudGuard_Report.pdf">Download the PDF</a> instead.</p>'
            f'</iframe>',
            unsafe_allow_html=True,
        )
    else:
        st.info("PDF viewer unavailable — use the download button above.")


# ── Main render ───────────────────────────────────────────────────────────────

def render():
    """Render the Documentation page with interactive section navigation."""
    root = _project_root()

    st.markdown("## 📄 Project Documentation")

    st.markdown("""
    <div class="info-box">
        Use the <b>section menu in the sidebar</b> to jump to any part of the
        report, or use the ← → buttons at the bottom to step through in order.
        The full formatted report is available as a downloadable PDF in the
        <b>Full Report</b> section.
    </div>
    """, unsafe_allow_html=True)

    section_keys   = [k for k, _ in SECTIONS]
    section_labels = [l for _, l in SECTIONS]

    # Initialise index-based state (avoids mutating a widget key directly)
    if "doc_nav_idx" not in st.session_state:
        st.session_state["doc_nav_idx"] = 0

    # ── Sidebar navigation ───────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        st.markdown("**📄 Report Sections**")
        chosen_label = st.radio(
            "Jump to:",
            section_labels,
            index=st.session_state["doc_nav_idx"],
            label_visibility="collapsed",
            key="doc_nav_widget",
        )
        # Keep index in sync when the user clicks the radio directly
        st.session_state["doc_nav_idx"] = section_labels.index(chosen_label)

    chosen_key = section_keys[st.session_state["doc_nav_idx"]]

    st.markdown(f"#### {chosen_label}")
    st.markdown("---")

    # ── Dispatch ─────────────────────────────────────────────────────────────
    dispatch = {
        "overview":     _section_overview,
        "dataset":      _section_dataset,
        "assessment":   _section_assessment,
        "pipeline":     _section_pipeline,
        "architecture": _section_architecture,
        "training":     _section_training,
        "results":      _section_results,
        "conclusion":   _section_conclusion,
        "team":         _section_team,
        "report":       lambda: _section_report(root),
    }
    dispatch[chosen_key]()

    # ── Bottom prev / next navigation ────────────────────────────────────────
    st.markdown("---")
    idx = st.session_state["doc_nav_idx"]
    nav_left, nav_mid, nav_right = st.columns([1, 4, 1])
    if idx > 0:
        if nav_left.button(f"← {section_labels[idx - 1]}", key="doc_prev"):
            st.session_state["doc_nav_idx"] = idx - 1
            st.rerun()
    if idx < len(SECTIONS) - 1:
        if nav_right.button(f"{section_labels[idx + 1]} →", key="doc_next"):
            st.session_state["doc_nav_idx"] = idx + 1
            st.rerun()
