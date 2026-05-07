"""
Streamlit application for Auto Imputer Assistant.
"""
import os
import json
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import streamlit as st

from settings import settings
from logger_config import logger
from file_utils import safe_read_csv
from profiling import generate_profile
from lean_profiler import generate_lean_profile
from eda_summary import generate_eda_summary_with_context
from summarizer import extract_missing_data_info
from strategy_generator import generate_imputation_plan
from evaluator import find_best_imputation_plan
from imputer import apply_imputation
from analytics_generator import suggest_analytics
from report_generator import generate_visuals
from user_override import apply_user_overrides
from data_utils import is_mostly_numeric


def run_pipeline(file_path: str, user_context: str, user_overrides: Dict[str, str] = None) -> Dict[str, Any] | None:
    """
    Run the full pipeline with progress tracking.
    
    Args:
        file_path: Path to input CSV file
        user_context: User-provided context about dataset
        user_overrides: Optional user overrides for imputation methods
        
    Returns:
        Dictionary with paths to output files
    """
    output_dir = settings.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    raw_profile = output_dir / "sample_profile.json"
    lean_profile = output_dir / "lean_profile.json"
    sample_rows = output_dir / "sample_rows.json"
    cleaned_dataset = output_dir / "cleaned_dataset.csv"
    cleaned_profile = output_dir / "cleaned_profile.json"
    eda_summary = output_dir / "eda_summary.txt"
    imputation_summary = output_dir / "imputation_summary.json"
    visual_plan = output_dir / "visual_plan.json"
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Phase 0: Lean profiling
        status_text.text("Phase 0: Lean Profiling...")
        progress_bar.progress(10)
        generate_lean_profile(file_path, str(lean_profile), str(sample_rows), settings.sample_size)
        
        # Phase 0b: EDA Summary
        status_text.text("Phase 0b: Generating EDA Summary...")
        progress_bar.progress(20)
        generate_profile(file_path, str(raw_profile))
        generate_eda_summary_with_context(
            str(lean_profile),
            str(sample_rows),
            user_context,
            str(eda_summary)
        )
        
        # Phase 2: Imputation Strategy
        status_text.text("Phase 2: Generating Imputation Strategy...")
        progress_bar.progress(40)
        summary = extract_missing_data_info(str(lean_profile))
        hypotheses = generate_imputation_plan(summary)
        
        # Apply user overrides if provided
        if user_overrides:
            hypotheses = apply_user_overrides(hypotheses, user_overrides)
        
        # Phase 3: Evaluation
        status_text.text("Phase 3: Evaluating Imputation Methods...")
        progress_bar.progress(60)
        df = safe_read_csv(file_path)
        best_plan = find_best_imputation_plan(df, hypotheses)
        
        # Phase 4: Imputation
        status_text.text("Phase 4: Applying Imputation...")
        progress_bar.progress(75)
        apply_imputation(file_path, best_plan, str(cleaned_dataset), str(imputation_summary))
        
        # Profiling on cleaned dataset
        status_text.text("Generating cleaned dataset profile...")
        progress_bar.progress(85)
        generate_profile(str(cleaned_dataset), str(cleaned_profile))
        
        # Phase 5: Analytics Recommendation
        status_text.text("Phase 5: Generating Analytics Recommendations...")
        progress_bar.progress(90)
        analytics = suggest_analytics(str(cleaned_dataset))
        with open(visual_plan, "w", encoding="utf-8") as f:
            json.dump(analytics, f, indent=2, ensure_ascii=False)
        
        # Phase 6: Visual Report
        status_text.text("Phase 6: Generating Visualizations...")
        progress_bar.progress(95)
        generate_visuals(str(cleaned_dataset), visual_plan_path=str(visual_plan))
        
        progress_bar.progress(100)
        status_text.text("✅ Pipeline complete!")
        
        return {
            "eda_summary": str(eda_summary),
            "imputation_summary": str(imputation_summary),
            "visual_plan": str(visual_plan),
            "plots_dir": str(output_dir / "plots"),
            "cleaned_dataset": str(cleaned_dataset),
        }
    except Exception as e:
        status_text.text("❌ Error while running the pipeline.")
        logger.error(f"Pipeline error: {e}", exc_info=True)
        st.error("Something went wrong while running the pipeline. See technical details below.")
        with st.expander("Technical details"):
            st.exception(e)
        return None

# --------- Streamlit UI ----------
st.set_page_config(page_title="Auto Imputer Assistant", layout="wide")
st.title("📊 Auto Imputer Assistant")
st.markdown("An enterprise-ready pipeline for **EDA, Imputation, and Business Visualizations**.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
user_context = st.text_area(
    "📝 Add business context (domain, purpose, key questions):",
    placeholder="Example: Retail transactions dataset, used to analyze sales and customer behavior."
)

if uploaded_file and user_context:
    uploads_dir = settings.uploads_dir
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / uploaded_file.name
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    df = safe_read_csv(file_path)
    st.subheader("👀 Data Preview")
    st.dataframe(df.head(20))
    
    # User overrides section
    st.sidebar.header("⚙️ Imputation Overrides (Optional)")
    st.sidebar.markdown(
        "You can override the automatically chosen imputation method per column.\n\n"
        "- **mean / median / knn**: for numeric-like columns\n"
        "- **most_frequent**: for categorical/text columns\n"
        "- **Skip**: do not impute this column"
    )
    
    columns_with_missing = [col for col in df.columns if df[col].isnull().sum() > 0]
    user_overrides: Dict[str, str | None] = {}
    
    if columns_with_missing:
        for col in columns_with_missing:
            col_series = df[col]
            numeric_like = pd.api.types.is_numeric_dtype(col_series) or is_mostly_numeric(col_series)
            if numeric_like:
                options = ["Auto", "mean", "median", "most_frequent", "knn", "Skip"]
            else:
                options = ["Auto", "most_frequent", "Skip"]

            selected = st.sidebar.selectbox(
                f"{col} ({df[col].isnull().sum()} missing)",
                options=options,
                key=f"override_{col}"
            )
            if selected != "Auto":
                user_overrides[col] = None if selected == "Skip" else selected

    st.markdown(
        "> **Note:** Running the full pipeline may take **1–3 minutes** depending on file size. "
        "You will see each phase update in the status bar below."
    )

    if st.button("🚀 Run Full Pipeline"):
        results = run_pipeline(str(file_path), user_context, user_overrides if user_overrides else None)

        if results is None:
            st.stop()

        tab_eda, tab_imp, tab_vis, tab_dl = st.tabs(
            ["📄 EDA Summary", "🛠️ Imputation", "📈 Visuals", "📥 Downloads"]
        )

        # EDA tab
        with tab_eda:
            st.subheader("📄 EDA Summary (Business-Friendly)")
            with open(results["eda_summary"], "r", encoding="utf-8") as f:
                st.markdown(f.read())

        # Imputation tab
        with tab_imp:
            st.subheader("🛠️ Imputation Strategy & Summary")
            with open(results["imputation_summary"], "r", encoding="utf-8") as f:
                imp_summary = json.load(f)
            st.json(imp_summary)

            # Highlight key quality warnings
            skipped_cols = []
            coerced_cols = []

            for col, info in imp_summary.items():
                reason = info.get("reason", "")
                chosen = info.get("chosen_method")
                coerced_flag = info.get("coerced_to_numeric", False)

                if chosen is None and "No missing values" not in reason:
                    skipped_cols.append((col, reason))
                if coerced_flag:
                    coerced_cols.append(col)

            if skipped_cols or coerced_cols:
                st.markdown("### ⚠️ Data Quality Notes")

            if skipped_cols:
                st.markdown("**Columns skipped for imputation:**")
                for col, reason in skipped_cols:
                    st.markdown(f"- **{col}**: {reason}")

            if coerced_cols:
                st.markdown("**Columns coerced from dirty strings to numeric:**")
                st.markdown(
                    "The following columns contained values like `ERROR`/`UNKNOWN` which were "
                    "treated as missing and converted to numeric before imputation:"
                )
                st.markdown(", ".join(f"`{c}`" for c in coerced_cols))

        # Visuals tab
        with tab_vis:
            st.subheader("📈 Suggested Visuals")
            with open(results["visual_plan"], "r", encoding="utf-8") as f:
                visual_plan = json.load(f)

            plots = visual_plan.get("plots", [])
            if plots:
                for plot in plots:
                    p_type = plot.get("type", "unknown").title()
                    cols = ", ".join(plot.get("columns", []))
                    reason = plot.get("reason", "")
                    st.markdown(f"**{p_type}** on **{cols}**")
                    st.caption(f"What this plot answers: {reason}")
            else:
                st.markdown("_No visuals could be suggested for this dataset._")

            st.markdown("---")
            st.subheader("📊 Generated Plot Images")
            plots_dir = results["plots_dir"]
            valid_exts = (".png", ".jpg", ".jpeg", ".gif", ".webp")
            for plot_file in os.listdir(plots_dir):
                if not plot_file.lower().endswith(valid_exts):
                    continue
                plot_path = os.path.join(plots_dir, plot_file)
                st.image(plot_path, caption=plot_file)

        # Downloads tab
        with tab_dl:
            st.subheader("📥 Download Cleaned Dataset")
            with open(results["cleaned_dataset"], "rb") as f:
                st.download_button(
                    label="Download cleaned CSV",
                    data=f,
                    file_name="cleaned_dataset.csv",
                    mime="text/csv",
                )
