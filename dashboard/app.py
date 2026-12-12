"""Home Credit Default Risk - Interactive Dashboard."""
import base64
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Home Credit Default Risk", layout="wide")

TEAL = "#2DD4BF"
CORAL = "#FB7185"
BG_CARD = "#1C2541"
ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CLEANED = ROOT / "data" / "cleaned"

st.markdown(
    """
<style>
.kpi-card {
    background: #1C2541;
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.35);
    border-left: 4px solid #2DD4BF;
    margin-bottom: 12px;
}
.kpi-value { font-size: 1.75rem; font-weight: 700; color: #F8FAFC; line-height: 1.2; }
.kpi-label { font-size: 0.85rem; color: #94A3B8; margin-top: 4px; }
.phase-card {
    background: #1C2541;
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.25);
    margin-bottom: 12px;
}
.info-box {
    background: rgba(45, 212, 191, 0.08);
    border-left: 4px solid #2DD4BF;
    border-radius: 8px;
    padding: 14px 18px;
    margin-top: 24px;
    color: #E2E8F0;
}
</style>
""",
    unsafe_allow_html=True,
)


def kpi_card(label, value, accent=TEAL):
    st.markdown(
        f'<div class="kpi-card" style="border-left-color:{accent};">'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>',
        unsafe_allow_html=True,
    )


def info_box(what, why):
    st.markdown(
        f'<div class="info-box"><b>What you see:</b> {what}<br><b>Why it matters:</b> {why}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def load_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_split_stats():
    files = [CLEANED / "train_clean.csv", CLEANED / "val_clean.csv", CLEANED / "test_clean.csv"]
    if not all(f.exists() for f in files):
        return None
    sizes = [len(pd.read_csv(f, usecols=["TARGET"])) for f in files]
    y_tr = pd.read_csv(files[0], usecols=["TARGET"])["TARGET"]
    return {"train": sizes[0], "val": sizes[1], "test": sizes[2], "total": sum(sizes), "default_rate": float(y_tr.mean())}


@st.cache_data
def load_train_cats(cols):
    p = CLEANED / "train_clean.csv"
    if not p.exists():
        return None
    avail = [c for c in cols if c in pd.read_csv(p, nrows=1).columns]
    return pd.read_csv(p, usecols=avail)


def style_fig(fig):
    fig.update_layout(
        paper_bgcolor="#0B132B",
        plot_bgcolor="#0B132B",
        font_color="#F8FAFC",
        margin=dict(t=45, b=40, l=40, r=20),
    )
    return fig


def missing_msg(name):
    st.warning(f"Missing required file: `{name}`. Run the corresponding pipeline step to generate it.")


def page_home():
    st.title("Home Credit Default Risk")
    st.write(
        "This project predicts whether a loan applicant will experience payment difficulties (TARGET = 1) or repay on time (TARGET = 0) using a leak-free binary classification pipeline. "
        "All preprocessing, feature engineering, and model selection follow strict train-only statistics and single-shot test evaluation."
    )
    stats = load_split_stats()
    lb = load_csv(REPORTS / "leaderboard.csv")
    c1, c2, c3, c4 = st.columns(4)
    if stats:
        with c1:
            kpi_card("Total Applications", f"{stats['total']:,}")
        with c2:
            kpi_card("Train Default Rate", f"{stats['default_rate']*100:.2f}%", CORAL)
    else:
        missing_msg("data/cleaned/*.csv")
    if lb is not None and not lb.empty:
        best = lb.sort_values("Test ROC-AUC", ascending=False).iloc[0]
        with c3:
            kpi_card("Best Model (Test ROC-AUC)", str(best["Model Name"]))
        with c4:
            kpi_card("Best Test ROC-AUC", f"{float(best['Test ROC-AUC']):.4f}")
    else:
        missing_msg("reports/leaderboard.csv")

    st.subheader("Pipeline Phases")
    phases = [
        ("Phase 1: Data Cleaning", "Stratified 70/15/15 split, missingness taxonomy, anomaly & outlier fixes."),
        ("Phase 2: Exploratory Data Analysis", "Train-only distributions, default rates, correlations, and statistical tests."),
        ("Phase 3: Feature Engineering", "Five financial ratio features and in-fold ColumnTransformer encoding."),
        ("Phase 4: Classification Modeling", "OLS diagnostic plus 6 models trained with 5-fold stratified CV."),
        ("Phase 5: Evaluation & Explainability", "Validation threshold tuning, single-shot test leaderboard, and odds ratios."),
        ("Phase 6: Documentation", "Executed notebooks, modular src/, PDF report, and this dashboard."),
    ]
    cols = st.columns(3)
    for i, (title, desc) in enumerate(phases):
        with cols[i % 3]:
            st.markdown(f'<div class="phase-card"><b>{title}</b><br><span style="color:#94A3B8;font-size:0.9rem;">{desc}</span></div>', unsafe_allow_html=True)

    info_box(
        "The overall scale of the dataset, the class imbalance rate, and the top-performing model on the held-out test set.",
        "With fewer than one in ten applicants defaulting, accurate ranking and threshold selection prevent both credit losses and false rejections.",
    )


def page_cleaning():
    st.title("Data Cleaning & Missingness")
    stats = load_split_stats()
    mv = load_csv(REPORTS / "missing_values_analysis.csv")
    if stats is None:
        missing_msg("data/cleaned/*.csv")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Train Split (70%)", f"{stats['train']:,}")
        with c2:
            kpi_card("Validation Split (15%)", f"{stats['val']:,}")
        with c3:
            kpi_card("Test Split (15%)", f"{stats['test']:,}")

    if mv is None:
        missing_msg("reports/missing_values_analysis.csv")
        return

    dropped = int(((mv["Missing_Pct"] >= 50) & (~mv["Column"].str.contains("EXT_SOURCE", na=False))).sum())
    cls_counts = mv["Classification"].value_counts()
    c4, c5, c6, c7 = st.columns(4)
    with c4:
        kpi_card("Columns Dropped (>=50%)", f"{dropped}", CORAL)
    with c5:
        kpi_card("MAR Columns", f"{int(cls_counts.get('MAR', 0))}")
    with c6:
        kpi_card("MCAR Columns", f"{int(cls_counts.get('MCAR', 0))}")
    with c7:
        kpi_card("Structural / Complete", f"{int(cls_counts.get('Structural', 0) + cls_counts.get('No Missing', 0))}")

    top15 = mv.sort_values("Missing_Pct", ascending=False).head(15).iloc[::-1]
    fig = px.bar(
        top15, x="Missing_Pct", y="Column", orientation="h", color="Classification",
        color_discrete_map={"MAR": CORAL, "MCAR": TEAL, "Structural": "#94A3B8"},
        title="Top 15 Columns by Missing Percentage (Train Set)",
        labels={"Missing_Pct": "Missing (%)", "Column": "Feature"},
    )
    st.plotly_chart(style_fig(fig), use_container_width=True)

    st.subheader("Missing Value Taxonomy Summary")
    st.dataframe(cls_counts.rename_axis("Classification").reset_index(name="Column Count"), use_container_width=True, hide_index=True)

    info_box(
        "The stratified split sizes and how missing columns are classified into MAR, MCAR, or Structural nulls.",
        "Splitting before cleaning prevents test leakage, and distinguishing MAR from MCAR preserves predictive missingness signals.",
    )


def page_risk_drivers():
    st.title("Risk Drivers & Statistical Tests")
    corrs = load_csv(REPORTS / "top_correlations.csv")
    if corrs is None:
        missing_msg("reports/top_correlations.csv")
    else:
        corrs = corrs.rename(columns={corrs.columns[0]: "Feature"}).sort_values("pearson_corr")
        corrs["Direction"] = np.where(corrs["pearson_corr"] >= 0, "Risk-Increasing", "Risk-Decreasing")
        fig = px.bar(
            corrs, x="pearson_corr", y="Feature", orientation="h", color="Direction",
            color_discrete_map={"Risk-Increasing": CORAL, "Risk-Decreasing": TEAL},
            title="Top Positive & Negative Correlations with TARGET (Train Set)",
            labels={"pearson_corr": "Pearson Correlation", "Feature": "Feature"},
        )
        st.plotly_chart(style_fig(fig), use_container_width=True)

    cat_options = [
        "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "CODE_GENDER",
        "NAME_CONTRACT_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
        "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
    ]
    df_cat = load_train_cats(["TARGET"] + cat_options)
    if df_cat is None:
        missing_msg("data/cleaned/train_clean.csv")
    else:
        avail_cats = [c for c in cat_options if c in df_cat.columns]
        chosen = st.selectbox("Select Categorical Feature", avail_cats)
        grp = df_cat.groupby(chosen, dropna=False).agg(
            sample_count=("TARGET", "size"),
            default_rate=("TARGET", lambda s: float(s.mean() * 100)),
        ).reset_index().sort_values("default_rate", ascending=True)
        grp[chosen] = grp[chosen].astype(str)
        fig2 = px.bar(
            grp, x="default_rate", y=chosen, orientation="h",
            hover_data={"sample_count": ":,", "default_rate": ":.2f"},
            title=f"Default Rate (%) by {chosen} (with Sample Counts)",
            labels={"default_rate": "Default Rate (%)", chosen: chosen},
            color_discrete_sequence=[CORAL],
        )
        fig2.update_traces(text=grp["sample_count"].apply(lambda n: f"n={n:,}"), textposition="outside")
        st.plotly_chart(style_fig(fig2), use_container_width=True)

    tests = load_csv(REPORTS / "statistical_tests.csv")
    if tests is None:
        missing_msg("reports/statistical_tests.csv")
    else:
        st.subheader("Statistical Hypothesis Tests (Train Set)")
        st.dataframe(tests, use_container_width=True, hide_index=True)

    info_box(
        "The strongest linear correlations, category-level default rates with sample sizes, and hypothesis test results.",
        "Identifying which borrower segments and scores separate defaulters from non-defaulters guides feature engineering and underwriting.",
    )


def page_model_comparison():
    st.title("Model Comparison")
    lb = load_csv(REPORTS / "leaderboard.csv")
    if lb is None:
        missing_msg("reports/leaderboard.csv")
        return

    best_idx = int(lb["Test ROC-AUC"].astype(float).idxmax())
    st.subheader("Test Set Leaderboard")
    num_cols = [c for c in lb.select_dtypes(include=[np.number]).columns]
    fmt = {c: "{:.4f}" for c in num_cols}
    if "Tuned Threshold" in fmt:
        fmt["Tuned Threshold"] = "{:.2f}"
    styled = lb.style.format(fmt).apply(
        lambda r: ["background-color: rgba(45, 212, 191, 0.22)" if r.name == best_idx else "" for _ in r],
        axis=1,
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    fig_bar = px.bar(
        lb.sort_values("Test ROC-AUC", ascending=True),
        x="Test ROC-AUC", y="Model Name", orientation="h",
        title="Test ROC-AUC by Model",
        labels={"Test ROC-AUC": "Test ROC-AUC", "Model Name": "Model"},
        color_discrete_sequence=[TEAL],
    )
    fig_bar.update_xaxes(range=[0.65, 0.80])
    st.plotly_chart(style_fig(fig_bar), use_container_width=True)

    roc_df = load_csv(REPORTS / "curves_roc.csv")
    pr_df = load_csv(REPORTS / "curves_pr.csv")
    if roc_df is not None and pr_df is not None:
        c1, c2 = st.columns(2)
        with c1:
            fig_roc = px.line(roc_df, x="x", y="y", color="model", title="ROC Curves (Test Set)", labels={"x": "False Positive Rate", "y": "True Positive Rate"})
            fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#94A3B8"))
            st.plotly_chart(style_fig(fig_roc), use_container_width=True)
        with c2:
            fig_pr = px.line(pr_df, x="x", y="y", color="model", title="Precision-Recall Curves (Test Set)", labels={"x": "Recall", "y": "Precision"})
            st.plotly_chart(style_fig(fig_pr), use_container_width=True)
    elif (REPORTS / "roc_pr_curves.png").exists():
        st.image(str(REPORTS / "roc_pr_curves.png"), caption="Combined ROC and Precision-Recall Curves")
    else:
        missing_msg("reports/curves_roc.csv and reports/curves_pr.csv")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button("Download Leaderboard CSV", data=(REPORTS / "leaderboard.csv").read_bytes(), file_name="leaderboard.csv", mime="text/csv")
    with d2:
        pdf_path = REPORTS / "DS_Final_Project_Report.pdf"
        if pdf_path.exists():
            st.download_button("Download Final PDF Report", data=pdf_path.read_bytes(), file_name="DS_Final_Project_Report.pdf", mime="application/pdf")

    info_box(
        "Cross-validated and single-shot test performance across all 6 models, alongside ROC and Precision-Recall curves.",
        "Comparing linear and tree-based models on ROC-AUC and thresholded F1 confirms which model ranks risk best without overfitting.",
    )


def page_threshold():
    st.title("Threshold Playground")
    preds = load_csv(REPORTS / "test_predictions.csv")
    lb = load_csv(REPORTS / "leaderboard.csv")
    if preds is None:
        missing_msg("reports/test_predictions.csv")
        return

    model_name = str(preds["model"].iloc[0])
    default_thr = 0.50
    if lb is not None and model_name in lb["Model Name"].values:
        default_thr = float(lb.loc[lb["Model Name"] == model_name, "Tuned Threshold"].iloc[0])

    st.write(f"Model: **{model_name}** | Validation-tuned threshold: **{default_thr:.2f}**")
    thr = st.slider("Decision Threshold", 0.01, 0.99, float(default_thr), 0.01)

    y_true = preds["y_true"].to_numpy()
    y_pred = (preds["proba"].to_numpy() >= thr).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Precision (Class 1)", f"{prec:.4f}")
    with c2:
        kpi_card("Recall (Class 1)", f"{rec:.4f}")
    with c3:
        kpi_card("F1 Score (Class 1)", f"{f1:.4f}", CORAL)

    z = [[tn, fp], [fn, tp]]
    text = [
        [f"Good customers approved<br><b>{tn:,}</b>", f"Good customers rejected<br><b>{fp:,}</b>"],
        [f"Defaulters missed<br><b>{fn:,}</b>", f"Defaulters caught<br><b>{tp:,}</b>"],
    ]
    fig = go.Figure(data=go.Heatmap(
        z=z, x=["Predicted Repay (0)", "Predicted Default (1)"], y=["Actual Repay (0)", "Actual Default (1)"],
        text=text, texttemplate="%{text}", colorscale=[[0, "#1C2541"], [1, TEAL]], showscale=False,
    ))
    fig.update_layout(title=f"Confusion Matrix at Threshold = {thr:.2f} (Tuned Marker = {default_thr:.2f})")
    st.plotly_chart(style_fig(fig), use_container_width=True)

    info_box(
        "Live Precision, Recall, F1, and borrower outcomes as the decision threshold moves between 0.01 and 0.99.",
        "Credit teams can trade off catching more defaulters against falsely rejecting reliable borrowers without retraining the model.",
    )


def page_explainability():
    st.title("Why the Model Decides")
    or_df = load_csv(REPORTS / "odds_ratios.csv")
    if or_df is None:
        missing_msg("reports/odds_ratios.csv")
        return

    inc = or_df[or_df["odds_ratio"] > 1].sort_values("odds_ratio", ascending=False).head(10)
    dec = or_df[or_df["odds_ratio"] < 1].sort_values("odds_ratio", ascending=True).head(10)
    plot_df = pd.concat([dec.iloc[::-1], inc.iloc[::-1]])
    plot_df["Direction"] = np.where(plot_df["odds_ratio"] > 1, "Risk-Increasing", "Risk-Decreasing")

    fig = px.bar(
        plot_df, x="odds_ratio", y="feature", orientation="h", color="Direction",
        color_discrete_map={"Risk-Increasing": CORAL, "Risk-Decreasing": TEAL},
        title="Top 10 Risk-Increasing & Risk-Decreasing Odds Ratios",
        labels={"odds_ratio": "Odds Ratio = exp(coef)", "feature": "Feature"},
    )
    fig.add_vline(x=1.0, line_dash="dash", line_color="#94A3B8")
    st.plotly_chart(style_fig(fig), use_container_width=True)
    st.caption("Note: Numeric feature odds ratios reflect a 1-unit change after RobustScaler transformation.")

    st.subheader("Key Takeaways in Plain English")
    top_inc = inc.iloc[0]
    top_dec1, top_dec2 = dec.iloc[0], dec.iloc[1]
    st.markdown(f"- Higher **{top_dec1['feature']}** lowers the odds of default by **{(1 - top_dec1['odds_ratio'])*100:.1f}%** (odds ratio {top_dec1['odds_ratio']:.3f}).")
    st.markdown(f"- Higher **{top_dec2['feature']}** lowers the odds of default by **{(1 - top_dec2['odds_ratio'])*100:.1f}%** (odds ratio {top_dec2['odds_ratio']:.3f}).")
    st.markdown(f"- Higher **{top_inc['feature']}** raises the odds of default by **{top_inc['odds_ratio']:.2f}x** (odds ratio {top_inc['odds_ratio']:.3f}).")

    info_box(
        "The top features pushing predicted default odds up (coral) or down (teal) in the winning logistic regression model.",
        "Transparent odds ratios let risk officers audit model decisions and verify they align with sound credit domain logic.",
    )


def render_notebook(nb):
    has_outputs = any(len(c.get("outputs", [])) > 0 for c in nb.cells if c.cell_type == "code")
    if not has_outputs:
        st.info("This notebook has no saved outputs.")
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            st.markdown(cell.source)
        elif cell.cell_type == "code":
            with st.expander("Code", expanded=False):
                st.code(cell.source, language="python")
            for out in cell.get("outputs", []):
                otype = out.get("output_type")
                if otype == "stream":
                    st.text(out.get("text", ""))
                elif otype == "error":
                    st.error("\n".join(out.get("traceback", [out.get("evalue", "Error")])))
                elif otype in ("display_data", "execute_result"):
                    data = out.get("data", {})
                    if "image/png" in data:
                        st.image(base64.b64decode(data["image/png"]))
                    elif "text/html" in data:
                        components.html(data["text/html"], height=300, scrolling=True)
                    elif "text/plain" in data:
                        st.text(data["text/plain"])


def page_notebooks():
    st.title("Project Notebooks")
    use_proj = st.checkbox("Use project notebooks", value=True)
    uploaded = st.file_uploader("Or upload .ipynb file(s)", type=["ipynb"], accept_multiple_files=True)
    nbs = []
    if uploaded:
        for f in uploaded:
            nbs.append((f.name, nbformat.reads(f.getvalue().decode("utf-8"), as_version=4)))
    elif use_proj:
        for p in sorted((ROOT / "notebooks").glob("*.ipynb")):
            nbs.append((p.name, nbformat.read(p, as_version=4)))

    if not nbs:
        st.info("No notebooks selected or found.")
        return

    titles = []
    for fname, nb in nbs:
        h = next((c.source.splitlines()[0].lstrip("# ").strip() for c in nb.cells if c.cell_type == "markdown" and c.source.strip()), fname)
        titles.append(h)

    for tab, (_, nb) in zip(st.tabs(titles), nbs):
        with tab:
            render_notebook(nb)


PAGES = {
    "Home": page_home,
    "Data Cleaning": page_cleaning,
    "Risk Drivers": page_risk_drivers,
    "Model Comparison": page_model_comparison,
    "Threshold Playground": page_threshold,
    "Why the Model Decides": page_explainability,
    "Notebooks": page_notebooks,
}

with st.sidebar:
    st.title("Home Credit Risk")
    page = st.radio("Navigation", list(PAGES.keys()))
    with st.expander("Glossary"):
        st.markdown(
            "- **ROC-AUC**: Probability a random defaulter is ranked riskier than a random non-defaulter.\n"
            "- **Precision**: Share of predicted defaulters who actually default.\n"
            "- **Recall**: Share of actual defaulters caught by the model.\n"
            "- **F1**: Harmonic mean of Precision and Recall.\n"
            "- **Threshold**: Probability cutoff above which an applicant is flagged as default.\n"
            "- **Odds Ratio**: Multiplicative change in default odds per unit feature increase.\n"
            "- **Data Leakage**: Using validation or test information during training or preprocessing."
        )

PAGES[page]()
