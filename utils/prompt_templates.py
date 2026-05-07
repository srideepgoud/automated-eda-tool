# utils/prompt_templates.py

basic_summary_prompt = """
You are an expert data scientist. Based on the profiling report below, summarize the key issues:
- Data quality problems (e.g., missing values, outliers)
- Suggestions for preprocessing
- Any columns that need special attention

Use clear, professional language and suggest actions the user can take.
"""
