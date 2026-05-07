import json

def route_alerts(report_json_path: str) -> dict:
    """
    Parses alerts from the profiling report and returns a dictionary
    of recommended actions per column.
    """
    try:
        with open(report_json_path, 'r') as f:
            report = json.load(f)

        alerts = report.get("alerts", [])
        actions = {}

        for alert in alerts:
            if "HIGH_CARDINALITY" in alert:
                col = alert.split(":")[-1]
                actions[col] = "consider encoding or dropping"
            elif "MISSING" in alert:
                col = alert.split(":")[-1]
                actions[col] = "impute"
            elif "CONSTANT" in alert:
                col = alert.split(":")[-1]
                actions[col] = "drop"
            elif "HIGH_CORRELATION" in alert:
                col = alert.split(":")[-1]
                actions[col] = "review correlation matrix"
            elif "SKEWED" in alert:
                col = alert.split(":")[-1]
                actions[col] = "consider log transformation"

        return actions

    except Exception as e:
        print(f"❌ Error parsing alerts: {e}")
        return {}
