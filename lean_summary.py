import json

def generate_lean_summary(profile_json_path: str, output_summary_path: str):
    with open(profile_json_path) as f:
        profile = json.load(f)

    lean_summary = {}
    for col, stats in profile["variables"].items():
        lean_summary[col] = {
            "type": stats.get("type"),
            "missing_count": stats.get("n_missing"),
            "missing_percent": stats.get("p_missing"),
            "distinct_count": stats.get("n_distinct"),
            "is_constant": stats.get("is_constant"),
            "is_unique": stats.get("is_unique"),
            "mean": stats.get("mean"),
            "median": stats.get("median"),
            "std": stats.get("std"),
            "min": stats.get("min"),
            "max": stats.get("max"),
            "top": stats.get("value_counts", {}).get("top", None),
            "top_freq": stats.get("value_counts", {}).get("freq", None)
        }

    with open(output_summary_path, "w") as f:
        json.dump(lean_summary, f, indent=2)

    print(f"✅ Lean summary saved to: {output_summary_path}")
