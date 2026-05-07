from analytics_generator import suggest_analytics
from report_generator import generate_visuals
import json
"""
print("📈 Phase 5: Analytics Recommendation")
analytics = suggest_analytics("output/cleaned_dataset.csv")
print("🔍 Suggested Visuals:\n", json.dumps(analytics, indent=2))

# Save to file
with open("output/visual_plan.json", "w") as f:
    json.dump(analytics, f, indent=2)
"""
print("📊 Phase 6: Visual Report")
generate_visuals("output/cleaned_dataset.csv", visual_plan_path="output/visual_plan.json")

print("✅ All steps complete. Check the /output folder.")
