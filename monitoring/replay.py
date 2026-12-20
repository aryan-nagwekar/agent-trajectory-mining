"""Independently reload the tracked model and verify its held-out predictions."""
import os
os.environ.update(HF_HUB_OFFLINE="1", MLFLOW_DISABLE_TELEMETRY="true")
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizerFast, BertForSequenceClassification
import mlflow
from train import LOCAL, load


def verify(data, lora=False):
    torch.set_num_threads(2)
    mlflow.set_tracking_uri("sqlite:///tracking/runs.db")
    dest = LOCAL/"lora" if lora else LOCAL
    if lora:
        from peft import PeftModel
        run_id = (dest/"run_id").read_text().strip()
        path = mlflow.artifacts.download_artifacts(run_id=run_id,artifact_path="adapter")
        base = BertForSequenceClassification.from_pretrained(LOCAL/"pretrained",use_safetensors=True)
        model = PeftModel.from_pretrained(base,path).eval()
    else:
        runs = mlflow.search_runs(experiment_names=["five-action-failure"],
            filter_string="attributes.status = 'FINISHED' AND attributes.run_name = 'bert-tiny-fold-1'",
            order_by=["start_time DESC"],max_results=1)
        run_id = runs.iloc[0].run_id
        path = mlflow.artifacts.download_artifacts(run_id=run_id,artifact_path="bert")
        model = BertForSequenceClassification.from_pretrained(path, use_safetensors=True).eval()
    tokenizer = BertTokenizerFast.from_pretrained(path)
    test = load(data).query("partition=='test'")
    expected = pd.read_csv(dest/"current.csv")
    np.testing.assert_array_equal(test.failed, expected.failed)
    scores=[]
    with torch.no_grad():
        for start in range(0,len(test),64):
            x = tokenizer(test.prefix.iloc[start:start+64].tolist(),padding=True,return_tensors="pt")
            scores.extend(model(**x).logits.softmax(1)[:,1].tolist())
    np.testing.assert_allclose(scores,expected.score,atol=1e-5,rtol=0)
    print(f"Verified {len(scores)} held-out scores from MLflow run {run_id}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--lora",action="store_true")
    args=parser.parse_args()
    verify(args.data,args.lora)
