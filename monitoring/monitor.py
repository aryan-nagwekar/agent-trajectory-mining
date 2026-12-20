"""Compare a labeled batch with a fixed reference. No network services."""
import os
os.environ.update(DO_NOT_TRACK="1", MLFLOW_DISABLE_TELEMETRY="true")
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from evidently import Report, DataDefinition, Dataset
from evidently.presets import DataDriftPreset
import mlflow

ROOT = Path("monitoring/local")


def quality(df):
    if df.isna().any().any() or not df.score.between(0,1).all() or set(df.failed)!={0,1}:
        raise ValueError("Expected complete rows, scores in [0,1] and both binary classes")
    return {"auc":float(roc_auc_score(df.failed,df.score)),
            "brier":float(brier_score_loss(df.failed,df.score))}


def compare(ref, current, dest):
    baseline, observed = quality(ref), quality(current)
    schema = DataDefinition(numerical_columns=["score","errors"], categorical_columns=["framework"])
    def dataset(df):
        return Dataset.from_pandas(df[["score","errors","framework"]],data_definition=schema)
    report = Report([DataDriftPreset(drift_share=0.5)]).run(
        reference_data=dataset(ref), current_data=dataset(current))
    report.save_html(str(dest/"drift.html"))
    metrics = report.dict()["metrics"]
    (dest/"metrics.json").write_text(json.dumps(metrics,indent=2))
    drop = baseline["auc"]-observed["auc"]
    drift = next(m["value"] for m in metrics if m["metric_name"].startswith("DriftedColumnsCount"))
    return dict(reference=baseline,current=observed,auc_drop=drop,
                performance_alert=drop>=0.05,drift=drift, drift_alert=drift["share"]>=0.5)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--current",type=Path)
    parser.add_argument("--lora",action="store_true")
    args=parser.parse_args()
    if args.lora:
        ROOT = ROOT/"lora"
    mlflow.set_tracking_uri("sqlite:///tracking/runs.db")
    mlflow.set_experiment("five-action-failure")
    with mlflow.start_run(run_name="lora-batch-monitor" if args.lora else "batch-monitor"):
        stats=compare(pd.read_csv(ROOT/"reference.csv"),pd.read_csv(args.current or ROOT/"current.csv"),ROOT)
        print(stats)
        mlflow.log_metrics(dict(**stats["current"],auc_drop=stats["auc_drop"]))
        mlflow.set_tags({k:str(stats[k]) for k in ("performance_alert","drift_alert")})
        mlflow.log_dict(stats,"summary.json")
        for name in ("drift.html","metrics.json"):
            mlflow.log_artifact(str(ROOT/name))
