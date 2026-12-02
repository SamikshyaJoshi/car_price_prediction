"""Data drift monitoring, inference logging, and alerting for Car MSRP Prediction."""
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Optional
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
INFERENCE_LOG_PATH = Path("logs/inference_logs.csv")
ALERT_REPORT_PATH = Path("reports/drift_alert.md")

FEATURE_COLUMNS = [
    "make",
    "model",
    "year",
    "engine_fuel_type",
    "engine_hp",
    "engine_cylinders",
    "transmission_type",
    "driven_wheels",
    "number_of_doors",
    "market_category",
    "vehicle_size",
    "vehicle_style",
    "highway_mpg",
    "city_mpg",
    "popularity",
]


def log_inference(
    input_df: pd.DataFrame,
    predicted_msrp: float,
    log_path: Path = INFERENCE_LOG_PATH,
) -> None:
    """Append a single inference payload and predicted MSRP to the CSV log."""
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    record = input_df.copy()
    record["predicted_msrp"] = float(predicted_msrp)
    record["timestamp"] = datetime.now(timezone.utc).isoformat()

    write_header = not log_file.exists() or log_file.stat().st_size == 0
    record.to_csv(log_file, mode="a", header=write_header, index=False)


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Load logged production inference records if available."""
    log_file = Path(log_path)
    if not log_file.exists() or log_file.stat().st_size == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["predicted_msrp", "timestamp"])
    return pd.read_csv(log_file)


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    drift_share_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Compare reference and production feature distributions using two-sample KS tests."""
    features_report: Dict[str, Dict[str, Any]] = {}
    drifted_count = 0
    evaluated_features = [col for col in FEATURE_COLUMNS if col in reference_df.columns and col in current_df.columns]

    for col in evaluated_features:
        ref_series = reference_df[col].dropna()
        curr_series = current_df[col].dropna()

        if len(ref_series) == 0 or len(curr_series) == 0:
            continue

        is_numeric = pd.api.types.is_numeric_dtype(ref_series) and pd.api.types.is_numeric_dtype(curr_series)

        if is_numeric:
            ks_stat, p_val = ks_2samp(ref_series, curr_series)
            ref_mean = float(ref_series.mean())
            curr_mean = float(curr_series.mean())
            mean_shift = curr_mean - ref_mean
        else:
            # Compare normalized category frequencies via KS test on aligned distributions
            categories = sorted(set(ref_series.astype(str)).union(set(curr_series.astype(str))))
            ref_counts = ref_series.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0.0).values
            curr_counts = curr_series.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0.0).values
            ks_stat, p_val = ks_2samp(ref_counts, curr_counts)
            ref_mean = None
            curr_mean = None
            mean_shift = None

        drift_detected = bool(p_val < p_value_threshold)
        if drift_detected:
            drifted_count += 1

        features_report[col] = {
            "drift_detected": drift_detected,
            "p_value": float(p_val),
            "ks_statistic": float(ks_stat),
            "reference_mean": ref_mean,
            "current_mean": curr_mean,
            "mean_shift": mean_shift,
        }

    total_features = len(features_report)
    drift_share_pct = round((drifted_count / total_features) * 100.0, 2) if total_features > 0 else 0.0
    dataset_drift_detected = bool(
        total_features > 0 and (drifted_count / total_features) >= drift_share_threshold
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_drift_detected": dataset_drift_detected,
        "drifted_features": drifted_count,
        "total_features": total_features,
        "drift_share_pct": drift_share_pct,
        "features": features_report,
    }


def generate_alert_markdown(
    report: Dict[str, Any],
    output_path: Path = ALERT_REPORT_PATH,
) -> str:
    """Generate a Markdown summary report for data drift results."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    status_banner = (
        "🚨 DATA DRIFT DETECTED — Continuous Training Required"
        if report["dataset_drift_detected"]
        else "✅ NO SIGNIFICANT DRIFT DETECTED"
    )

    lines = [
        "# Production Data Drift Monitoring Report",
        "",
        f"## {status_banner}",
        "",
        f"- **Generated (UTC):** `{report.get('timestamp', datetime.now(timezone.utc).isoformat())}`",
        f"- **Statistical Test:** Kolmogorov-Smirnov (KS) Two-Sample Test",
        f"- **Drifted Features:** `{report['drifted_features']} / {report['total_features']}` (`{report['drift_share_pct']}%`)",
        "",
        "| Feature | Status | KS Statistic | p-value | Reference Mean | Current Mean | Mean Shift |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for feat, stats in report.get("features", {}).items():
        status = "DRIFT" if stats["drift_detected"] else "HEALTHY"
        ref_m = f"{stats['reference_mean']:.2f}" if stats.get("reference_mean") is not None else "N/A"
        cur_m = f"{stats['current_mean']:.2f}" if stats.get("current_mean") is not None else "N/A"
        shift = f"{stats['mean_shift']:+.2f}" if stats.get("mean_shift") is not None else "N/A"
        lines.append(
            f"| `{feat}` | {status} | {stats['ks_statistic']:.4f} | {stats['p_value']:.4f} | {ref_m} | {cur_m} | {shift} |"
        )

    md_content = "\n".join(lines) + "\n"
    out_file.write_text(md_content, encoding="utf-8")
    return md_content


def send_drift_alert(report: Dict[str, Any], webhook_url: Optional[str] = None) -> bool:
    """Send a JSON drift alert payload to a Slack/Teams/Discord webhook if configured."""
    if not webhook_url or not report.get("dataset_drift_detected", False):
        return False

    payload = {
        "text": (
            f"🚨 Car MSRP Data Drift Alert: {report['drifted_features']}/{report['total_features']} "
            f"features drifted ({report['drift_share_pct']}%)."
        )
    }
    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


if __name__ == "__main__":
    logs = load_inference_logs()
    if logs.empty or not REFERENCE_DATA_PATH.exists():
        print("Insufficient logs or missing reference dataset for drift check.")
    else:
        ref = pd.read_csv(REFERENCE_DATA_PATH)
        drift_report = analyze_drift(ref, logs)
        generate_alert_markdown(drift_report)
        print(f"Drift check complete. Dataset drift detected: {drift_report['dataset_drift_detected']}")