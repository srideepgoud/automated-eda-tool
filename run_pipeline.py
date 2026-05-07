"""
Main pipeline execution script with improved error handling and progress tracking.
"""
import json
import sys
from pathlib import Path
from typing import Optional
from tqdm import tqdm

from settings import settings
from logger_config import logger
from error_handler import handle_errors, PipelineError
from file_utils import safe_read_csv
from profiling import generate_profile
from summarizer import extract_missing_data_info
from strategy_generator import generate_imputation_plan
from evaluator import find_best_imputation_plan
from imputer import apply_imputation
from analytics_generator import suggest_analytics
from report_generator import generate_visuals
from lean_profiler import generate_lean_profile
from eda_summary import generate_eda_summary_with_context


@handle_errors(log_error=True, reraise=True)
def run_pipeline(
    input_file: Optional[Path | str] = None,
    user_context: Optional[str] = None
) -> None:
    """
    Execute the full data imputation pipeline.
    
    Args:
        input_file: Path to input CSV file (uses settings if None)
        user_context: User-provided context about the dataset
    """
    # Use settings/defaults if not provided
    if input_file is None:
        if settings.input_file is not None:
            input_file = settings.input_file
        else:
            # Fallback to common default if it exists
            default_path = Path("data/sample.csv")
            if default_path.exists():
                input_file = default_path
            else:
                raise ValueError(
                    "No input file specified. Set INPUT_FILE in .env, "
                    "pass a path as an argument, or place a CSV at data/sample.csv."
                )
    else:
        input_file = Path(input_file)
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    # Setup output paths
    output_dir = settings.output_dir
    raw_profile_json = output_dir / "sample_profile.json"
    cleaned_profile_json = output_dir / "cleaned_profile.json"
    cleaned_dataset = output_dir / "cleaned_dataset.csv"
    lean_profile_json = output_dir / "lean_profile.json"
    sample_rows_json = output_dir / "sample_rows.json"
    eda_summary_txt = output_dir / "eda_summary.txt"
    imputation_summary_json = output_dir / "imputation_summary.json"
    visual_plan_json = output_dir / "visual_plan.json"
    
    logger.info(f"Starting pipeline for: {input_file}")
    
    try:
        # Phase 0a: Lean Profiling
        logger.info("Phase 0a: Lean Profiling")
        with tqdm(total=1, desc="Lean Profiling") as pbar:
            generate_lean_profile(
                str(input_file),
                str(lean_profile_json),
                str(sample_rows_json),
                sample_size=settings.sample_size
            )
            pbar.update(1)
        
        # Phase 0b: User Context
        if user_context is None:
            logger.info("Phase 0b: User Context")
            user_context = input(
                "Please describe your dataset domain or purpose "
                "(e.g., healthcare, sales, finance): "
            ).strip()
            if not user_context:
                user_context = "General dataset analysis"
        
        # Phase 0c: EDA Summary
        logger.info("Phase 0c: EDA Summary")
        with tqdm(total=2, desc="EDA Summary") as pbar:
            generate_profile(str(input_file), str(raw_profile_json))
            pbar.update(1)
            generate_eda_summary_with_context(
                str(lean_profile_json),
                str(sample_rows_json),
                user_context,
                str(eda_summary_txt)
            )
            pbar.update(1)
        
        # Phase 2: LLM-Guided Strategy
        logger.info("Phase 2: LLM-Guided Strategy")
        with tqdm(total=1, desc="Strategy Generation") as pbar:
            summary = extract_missing_data_info(str(lean_profile_json))
            hypotheses = generate_imputation_plan(summary)
            pbar.update(1)
        
        # Phase 3: Imputation Strategy Evaluation
        logger.info("Phase 3: Imputation Strategy Evaluation")
        with tqdm(total=1, desc="Strategy Evaluation") as pbar:
            df = safe_read_csv(input_file)
            best_plan = find_best_imputation_plan(df, hypotheses)
            pbar.update(1)
        
        # Phase 4: Imputation
        logger.info("Phase 4: Imputation")
        with tqdm(total=1, desc="Applying Imputation") as pbar:
            apply_imputation(
                input_file,
                best_plan,
                cleaned_dataset,
                imputation_summary_json
            )
            pbar.update(1)
        
        # Generate profile on cleaned data
        logger.info("Generating profile for cleaned dataset")
        generate_profile(str(cleaned_dataset), str(cleaned_profile_json))
        
        # Phase 5: Analytics Recommendation
        logger.info("Phase 5: Analytics Recommendation")
        with tqdm(total=1, desc="Analytics Generation") as pbar:
            analytics = suggest_analytics(str(cleaned_dataset))
            with open(visual_plan_json, "w", encoding="utf-8") as f:
                json.dump(analytics, f, indent=2, ensure_ascii=False)
            logger.info(f"Suggested Visuals:\n{json.dumps(analytics, indent=2)}")
            pbar.update(1)
        
        # Phase 6: Visual Report
        logger.info("Phase 6: Visual Report")
        with tqdm(total=1, desc="Generating Visuals") as pbar:
            generate_visuals(
                str(cleaned_dataset),
                visual_plan_path=str(visual_plan_json)
            )
            pbar.update(1)
        
        # Avoid Unicode-only symbols in console/logs for Windows compatibility
        logger.info(f"All steps complete. Check the {output_dir} folder.")
        print("\nPipeline completed successfully!")
        print(f"Output directory: {output_dir}")
        print(f"Cleaned dataset: {cleaned_dataset}")
        print(f"EDA Summary: {eda_summary_txt}")
        print(f"Visualizations: {output_dir / 'plots'}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise PipelineError(f"Pipeline execution failed: {e}") from e


if __name__ == "__main__":
    # Allow command-line arguments
    input_file = None
    user_context = None
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        user_context = sys.argv[2]
    
    run_pipeline(input_file=input_file, user_context=user_context)
