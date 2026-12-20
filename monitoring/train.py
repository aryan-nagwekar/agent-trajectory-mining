"""Fine-tune a tiny pretrained BERT on the first five normalized actions."""
import os
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR="false", MLFLOW_DISABLE_TELEMETRY="true")
from pathlib import Path
import argparse, json
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
import torch
from transformers import BertTokenizerFast, BertForSequenceClassification

REV = "30b0a37ccaaa32f332884b96992754e246e48c5f"
LOCAL = Path("monitoring/local")


def prefixes(steps):
    rows = steps.loc[steps.step_idx.between(0, 4)].sort_values("step_idx")
    if rows.duplicated(["run_id", "step_idx"]).any():
        raise ValueError("duplicate step")
    groups = rows.groupby("run_id").token
    return groups.agg(" ; ".join)[groups.size() == 5].rename("prefix")


def load(data):
    split = pd.read_parquet(data/"splits.parquet").query("scheme=='grouped' and fold==1")
    if split.groupby("instance_id").partition.nunique().max() != 1:
        raise ValueError("task overlap")
    labels = pd.read_parquet(data/"runs.parquet", columns=["run_id","failed"])
    actions = pd.read_parquet(data/"steps.parquet", columns=["run_id","step_idx","token"])
    return split.merge(labels, validate="one_to_one").join(prefixes(actions), on="run_id", how="inner")


def fit(data, checkpoint):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tokenizer = BertTokenizerFast.from_pretrained(checkpoint)
    model = BertForSequenceClassification.from_pretrained(checkpoint, use_safetensors=True)
    before = model.bert.encoder.layer[0].attention.self.query.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    encoded = tokenizer(data.prefix.tolist(), padding=True, return_tensors="pt")
    labels = torch.tensor(data.failed.to_numpy(), dtype=torch.long)

    def batch(idx):
        return {k:v[idx] for k,v in encoded.items()}

    @torch.no_grad()
    def score(idx):
        model.eval()
        return torch.cat([model(**batch(i)).logits.softmax(1)[:,1] for i in idx.split(64)]).numpy()

    train, cal, test = [torch.tensor(np.flatnonzero(data.partition.eq(p))) for p in
                        ("train","calibration","test")]
    summary = {p:len(i) for p,i in zip(("train","calibration","test"),(train,cal,test))}
    summary["pretrained_cal_auc"] = roc_auc_score(labels[cal],score(cal))
    for epoch in range(3):
        model.train()
        total = 0
        for idx in train[torch.randperm(len(train))].split(32):
            optimizer.zero_grad()
            loss = model(**batch(idx),labels=labels[idx]).loss
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        metrics = dict(loss=total/len(train), calibration_auc=roc_auc_score(labels[cal],score(cal)))
        mlflow.log_metrics(metrics,step=epoch+1)
        print(epoch+1, metrics,flush=True)

    change = (before-model.bert.encoder.layer[0].attention.self.query.weight.detach()).norm().item()
    assert change>0
    summary["encoder_weight_delta_l2"] = change
    for tag,idx in [("reference",cal),("current",test)]:
        df = data.iloc[idx.numpy()][["framework","failed","prefix"]].copy()
        df["score"] = score(idx)
        df["errors"] = df.prefix.str.count(":error")
        df.drop(columns="prefix").to_csv(LOCAL/f"{tag}.csv",index=False)
        summary[tag+"_auc"] = roc_auc_score(df.failed,df.score)
        summary[tag+"_brier"] = brier_score_loss(df.failed,df.score)
    model.save_pretrained(LOCAL/"model")
    tokenizer.save_pretrained(LOCAL/"model")
    mlflow.log_artifacts(str(LOCAL/"model"), artifact_path="bert")
    mlflow.log_metrics(summary)
    mlflow.log_dict(summary,"scores.json")
    Path("monitoring/scores.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("checkpoint",type=Path)
    args = parser.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///tracking/runs.db")
    Path("tracking").mkdir(exist_ok=True)
    mlflow.set_experiment("five-action-failure")
    with mlflow.start_run(run_name="bert-tiny-fold-1"):
        mlflow.log_params(dict(fold=1,seed=42,learning_rate=5e-5,epochs=3,batch=32,
                               revision=REV,checkpoint="google/bert_uncased_L-2_H-128_A-2"))
        fit(load(args.data),args.checkpoint)
