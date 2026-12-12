"""Generate consolidated PDF report for Home Credit Default Risk project using fpdf2."""
from pathlib import Path
import pandas as pd
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"


class ReportPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 100, 100)
            self.cell(0, 8, "Home Credit Default Risk - Binary Classification Pipeline", align="L")
            self.cell(0, 8, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
            self.ln(2)

    def section_title(self, title):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(26, 54, 93)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(26, 54, 93)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def sub_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(45, 55, 72)
        self.cell(0, 7, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def add_image_safe(self, img_path, caption="", w=175):
        if Path(img_path).exists():
            if self.get_y() > 195:
                self.add_page()
            self.image(str(img_path), x=(self.w - w) / 2, w=w)
            if caption:
                self.set_font("Helvetica", "I", 8.5)
                self.set_text_color(90, 90, 90)
                self.multi_cell(0, 4.5, caption, align="C")
            self.ln(3)


def main():
    leaderboard = pd.read_csv(REPORTS_DIR / "leaderboard.csv")
    odds = pd.read_csv(REPORTS_DIR / "odds_ratios.csv")
    stat_tests = pd.read_csv(REPORTS_DIR / "statistical_tests.csv")
    ols_text = (REPORTS_DIR / "ols_summary.txt").read_text(encoding="utf-8").strip()
    l1_text = (REPORTS_DIR / "l1_sparsity.txt").read_text(encoding="utf-8").strip()

    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- PAGE 1: COVER PAGE ---
    pdf.add_page()
    pdf.ln(35)
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(26, 54, 93)
    pdf.multi_cell(0, 12, "Home Credit Default Risk\nLeak-Free Binary Classification Pipeline", align="C")
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 13)
    pdf.set_text_color(70, 70, 70)
    pdf.cell(0, 8, "Data Science Course Project - Fall 2026", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, "National University of Computer & Emerging Sciences", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(15)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, "Consolidated Final Report (Phases 1 - 6)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, "Date: December 12, 2026", align="C", new_x="LMARGIN", new_y="NEXT")

    # --- PAGE 2: WORK DISTRIBUTION ---
    pdf.add_page()
    pdf.section_title("Work Distribution")
    pdf.body_text(
        "This project follows all six lifecycle phases of the Home Credit Default Risk binary classification "
        "specification. Below is the breakdown of responsibilities across phases and deliverables:"
    )
    work_rows = [
        ("Phase 1: Data Cleaning", "Stratified 70/15/15 split, MCAR/MAR/Structural missingness audit, anomaly & outlier remediation", "Member 1 & Member 2"),
        ("Phase 2: EDA & Stats", "Target imbalance analysis, KDE/bar plots, correlation audit, Chi-square & Mann-Whitney U tests", "Member 1"),
        ("Phase 3: Feature Eng.", "5 domain financial ratios, ColumnTransformer (OHE, in-fold TargetEncoder, RobustScaler)", "Member 2"),
        ("Phase 4: Modeling", "OLS diagnostic, Vanilla/L2/L1 Logistic Regression, SMOTE comparison, Decision Tree & Random Forest", "Member 1 & Member 2"),
        ("Phase 5: Evaluation", "Validation threshold tuning (0.01-0.99), single-shot Test leaderboard, ROC/PR, Odds Ratios", "Member 1"),
        ("Phase 6: Documentation", "Modular repo, executed notebooks, slides, README, and consolidated PDF report", "Member 2"),
    ]
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_fill_color(230, 238, 248)
    pdf.cell(42, 8, "Phase", border=1, fill=True)
    pdf.cell(108, 8, "Key Deliverables & Tasks", border=1, fill=True)
    pdf.cell(40, 8, "Owner", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    for phase, desc, owner in work_rows:
        pdf.cell(42, 7, phase, border=1)
        pdf.cell(108, 7, desc[:68], border=1)
        pdf.cell(40, 7, owner, border=1, new_x="LMARGIN", new_y="NEXT")

    # --- PAGE 3: EXECUTIVE SUMMARY ---
    pdf.add_page()
    pdf.section_title("Executive Summary")
    pdf.body_text(
        "Financial institutions must accurately assess default risk for loan applicants without traditional credit "
        "bureau histories. Using the Home Credit Default Risk dataset (307,511 training applications, 122 columns; "
        "48,744 unlabelled test applications, 121 columns), we built a strictly leak-free end-to-end binary "
        "classification pipeline."
    )
    pdf.body_text(
        "Key Highlights:\n"
        "- Strict Anti-Leakage: Stratified 70/15/15 split (215,257 Train / 46,127 Val / 46,127 Test, RANDOM_STATE=42) "
        "performed before any cleaning, imputation, or scaling.\n"
        "- Winning Logistic Model (by 5-fold CV ROC-AUC): Logistic (L2) achieved 0.7407 +/- 0.0064 CV ROC-AUC and "
        "0.7490 Test ROC-AUC.\n"
        "- Threshold Optimization: Sweeping 0.01-0.99 on Validation improved Logistic (L2) Class-1 F1 from 0.2617 "
        "(at 0.50) to 0.2932 (at 0.67), and Logistic (Vanilla) to 0.2942 (at 0.67)."
    )

    # --- PHASE 1 ---
    pdf.section_title("Phase 1: Data Cleaning & Anti-Leakage Split")
    pdf.body_text(
        "1. Data Verification & Stratified Split: Loaded application_train.csv (307,511 x 122) and "
        "application_test.csv (48,744 x 121). Performed stratified 70/15/15 split immediately, preserving the "
        "8.07% default rate across Train (215,257), Val (46,127), and Test (46,127).\n"
        "2. Missing Value Taxonomy: Quantified missingness on Train only. Classified OWN_CAR_AGE (missing when "
        "FLAG_OWN_CAR=N) as Structural, and features with chi-square p < 0.05 and >= 1 pp default-rate gap as MAR. "
        "Dropped 40 columns with >= 50% missingness while explicitly retaining EXT_SOURCE_1/2/3.\n"
        "3. Anomaly & Outlier Remediation: Flagged sentinel DAYS_EMPLOYED == 365243 via DAYS_EMPLOYED_ANOM and "
        "replaced with NaN; converted negative day counts (DAYS_BIRTH, DAYS_EMPLOYED, DAYS_ID_PUBLISH) to positive "
        "scales; Winsorized AMT_INCOME_TOTAL and AMT_CREDIT at Train 1st-99th percentiles."
    )

    # --- PHASE 2 ---
    pdf.add_page()
    pdf.section_title("Phase 2: Exploratory Data Analysis & Statistical Testing")
    pdf.body_text(
        "Target Imbalance (8.07% Default): Because 91.93% of applications are non-defaults, a trivial classifier "
        "predicting 0 for every applicant achieves 91.93% accuracy while catching 0% of defaults (Recall = 0, F1 = 0). "
        "Therefore, accuracy is mathematically invalid; ROC-AUC and Class-1 F1-Score are used instead."
    )
    pdf.add_image_safe(REPORTS_DIR / "eda_target_imbalance.png", "Figure 1: Target class distribution on Train (91.93% vs 8.07%).", w=120)
    pdf.add_image_safe(REPORTS_DIR / "eda_continuous_kde.png", "Figure 2: KDE distributions of key continuous features by TARGET.", w=165)
    pdf.add_image_safe(REPORTS_DIR / "eda_categorical_default_rates.png", "Figure 3: Default rates with sample counts across categorical features.", w=165)
    pdf.add_image_safe(REPORTS_DIR / "eda_correlation_heatmap.png", "Figure 4: Pearson correlation heatmap of top 15 features and TARGET.", w=155)

    pdf.sub_title("Statistical Hypothesis Tests (Train Set)")
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_fill_color(230, 238, 248)
    pdf.cell(60, 7, "Feature", border=1, fill=True)
    pdf.cell(35, 7, "Test", border=1, fill=True)
    pdf.cell(30, 7, "p-value", border=1, fill=True)
    pdf.cell(35, 7, "Effect Size", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    for _, r in stat_tests.head(10).iterrows():
        pdf.cell(60, 6, str(r.iloc[0])[:34], border=1)
        pdf.cell(35, 6, str(r.iloc[1])[:18], border=1)
        pdf.cell(30, 6, f"{float(r.iloc[2]):.2e}" if pd.notna(r.iloc[2]) else "N/A", border=1)
        pdf.cell(35, 6, f"{float(r.iloc[3]):.4f}" if pd.notna(r.iloc[3]) else "N/A", border=1, new_x="LMARGIN", new_y="NEXT")

    # --- PHASE 3 ---
    pdf.add_page()
    pdf.section_title("Phase 3: Feature Engineering & Preprocessing")
    pdf.body_text(
        "Engineered 5 domain financial ratios with division-by-zero guards:\n"
        "1. CREDIT_INCOME_RATIO = AMT_CREDIT / AMT_INCOME_TOTAL\n"
        "2. ANNUITY_INCOME_RATIO = AMT_ANNUITY / AMT_INCOME_TOTAL\n"
        "3. CREDIT_TERM = AMT_CREDIT / AMT_ANNUITY\n"
        "4. EMPLOYED_AGE_RATIO = EMPLOYED_YEARS / AGE_YEARS\n"
        "5. INCOME_PER_PERSON = AMT_INCOME_TOTAL / CNT_FAM_MEMBERS\n\n"
        "Preprocessing Pipeline (ColumnTransformer, refitted inside every CV fold):\n"
        "- Numeric (77 features): SimpleImputer(median, add_indicator=True) -> RobustScaler()\n"
        "- Low-cardinality categorical (11 features): SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown='ignore')\n"
        "- High-cardinality categorical (2 features: ORGANIZATION_TYPE, OCCUPATION_TYPE): SimpleImputer(most_frequent) -> TargetEncoder()\n"
        "Total encoded features: 157 (from 90 input features)."
    )

    # --- PHASE 4 ---
    pdf.section_title("Phase 4: Binary Classification Modeling")
    pdf.body_text(
        f"OLS Linear Regression Diagnostic: {ols_text}. "
        "This empirically proves OLS produces invalid out-of-range probabilities and heteroscedastic residual bands.\n\n"
        f"Six classification pipelines were evaluated with 5-fold StratifiedKFold CV (RANDOM_STATE=42). "
        f"{l1_text}."
    )
    pdf.add_image_safe(REPORTS_DIR / "ols_diagnostic.png", "Figure 5: OLS out-of-range predictions and heteroscedastic residuals.", w=165)
    pdf.add_image_safe(REPORTS_DIR / "tree_feature_importance.png", "Figure 6: Random Forest top 15 Gini feature importances.", w=150)

    # --- PHASE 5 ---
    pdf.add_page()
    pdf.section_title("Phase 5: Evaluation, Threshold Tuning & Explainability")
    pdf.body_text(
        "Thresholds were tuned on Validation (0.01-0.99, step 0.01) to maximize Class-1 F1. "
        "The winning Logistic Regression model selected by 5-fold CV ROC-AUC is Logistic (L2) (0.7407 +/- 0.0064). "
        "All models were evaluated exactly once on the held-out Test set:"
    )

    # Leaderboard table
    cols = ["Model Name", "CV ROC-AUC", "Test ROC-AUC", "F1@0.50", "Tuned Thr", "F1@tuned", "Log-Loss", "Brier"]
    widths = [34, 30, 22, 18, 18, 18, 18, 18]
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_fill_color(230, 238, 248)
    for col, w in zip(cols, widths):
        pdf.cell(w, 7, col, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7.5)
    for _, row in leaderboard.iterrows():
        vals = [
            str(row["Model Name"]),
            str(row["CV ROC-AUC"]).replace("+/-", "+/-"),
            f"{row['Test ROC-AUC']:.4f}",
            f"{row['F1@0.50']:.4f}",
            f"{row['Tuned Threshold']:.2f}",
            f"{row['F1@tuned']:.4f}",
            f"{row['Log-Loss']:.4f}",
            f"{row['Brier Score']:.4f}",
        ]
        for val, w in zip(vals, widths):
            pdf.cell(w, 6, val, border=1)
        pdf.ln()
    pdf.ln(3)

    pdf.body_text(
        "Calibration Note: Models using class_weight='balanced' or SMOTE up-weight minority class errors, "
        "shifting predicted probabilities upward and inflating Log-Loss (~0.58-0.63) and Brier Score (~0.20-0.22) "
        "relative to uncalibrated base rates, even though ranking (ROC-AUC ~0.749) is strong."
    )

    pdf.add_image_safe(REPORTS_DIR / "threshold_tuning.png", "Figure 7: Validation F1-score vs. decision threshold across all 6 models.", w=165)
    pdf.add_image_safe(REPORTS_DIR / "roc_pr_curves.png", "Figure 8: Combined Test ROC and Precision-Recall curves.", w=165)
    pdf.add_image_safe(REPORTS_DIR / "odds_ratios.png", "Figure 9: Top 10 risk-increasing and risk-decreasing Odds Ratios (Logistic L2).", w=155)
    pdf.add_image_safe(REPORTS_DIR / "confusion_matrix.png", "Figure 10: Confusion matrix on Test set at tuned threshold.", w=120)

    # --- CONCLUSION ---
    pdf.add_page()
    pdf.section_title("Conclusion & Anti-Leakage Verification")
    pdf.body_text(
        "1. Leak-Free Pipeline: Stratified 70/15/15 split was executed prior to any cleaning, imputation, "
        "Winsorization, or encoding; all ColumnTransformer steps were refitted inside 5-fold CV.\n"
        "2. Key Risk Drivers: External credit scores (EXT_SOURCE_1/2/3) are the strongest protective predictors "
        "(odds ratios 0.24-0.58), while higher credit amount (AMT_CREDIT, OR=3.27) and high-risk occupation/organization "
        "encodings increase default odds.\n"
        "3. Practical Impact: Threshold tuning on Validation improves Class-1 F1 across every model compared to "
        "the default 0.50 cutoff, enabling flexible precision-recall trade-offs for credit underwriting."
    )

    out_path = REPORTS_DIR / "DS_Final_Project_Report.pdf"
    pdf.output(str(out_path))
    print(f"Saved consolidated PDF report to {out_path}")


if __name__ == "__main__":
    main()
