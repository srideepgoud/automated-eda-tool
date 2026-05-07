# llm_critique.py

import os
import json
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-2.5-flash")

def critique_imputation(before_path, after_path):
    with open(before_path) as f:
        before = json.load(f)
    with open(after_path) as f:
        after = json.load(f)

    prompt = (
        "You are a data quality expert. Based on the before and after profiling reports, "
        "evaluate whether the imputation improved the data quality. Provide actionable comments."
        "\n\n--- BEFORE REPORT ---\n"
        f"{json.dumps(before, indent=2)}"
        "\n\n--- AFTER REPORT ---\n"
        f"{json.dumps(after, indent=2)}"
        "\n\nRespond with a concise critique."
    )

    response = model.generate_content(prompt)
    return response.text
