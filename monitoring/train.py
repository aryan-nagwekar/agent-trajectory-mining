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


def fit(data, checkpoint, lora=False):
    dest = LOCAL/"lora" if lora else LOCAL
    dest.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tokenizer = BertTokenizerFast.from_pretrained(checkpoint)
    model = BertForSequenceClassification.from_pretrained(checkpoint, use_safetensors=True)
    before = model.bert.encoder.layer[0].attention.self.query.weight.detach().clone()
    if lora:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model,LoraConfig(
            task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["query","value"], modules_to_save=["classifier"]))
        assert all("lora_" in name or "classifier" in name
                   for name, param in model.named_parameters() if param.requires_grad)
    trainable = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-4 if lora else 5e-5)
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
    summary["trainable_parameters"] = sum(v.numel() for v in trainable)
    summary["total_parameters"] = sum(v.numel() for v in model.parameters())
    if lora:
        assert change==0
        delta = sum(p.detach().norm().item() for n,p in model.named_parameters() if "lora_B" in n)
        assert delta>0
        summary["adapter_B_norm_sum"]=delta
    else:
        assert change>0
    summary["encoder_weight_delta_l2"] = change
    for tag,idx in [("reference",cal),("current",test)]:
        df = data.iloc[idx.numpy()][["framework","failed","prefix"]].copy()
        df["score"] = score(idx)
        df["errors"] = df.prefix.str.count(":error")
        df.drop(columns="prefix").to_csv(dest/f"{tag}.csv",index=False)
        summary[tag+"_auc"] = roc_auc_score(df.failed,df.score)
        summary[tag+"_brier"] = brier_score_loss(df.failed,df.score)
    model.save_pretrained(dest/"model")
    tokenizer.save_pretrained(dest/"model")
    mlflow.log_artifacts(str(dest/"model"), artifact_path="adapter" if lora else "bert")
    mlflow.log_metrics(summary)
    mlflow.log_dict(summary,"scores.json")
    (dest/"run_id").write_text(mlflow.active_run().info.run_id)
    (dest/"scores.json" if lora else Path("monitoring/scores.json")).write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--lora",action="store_true")
    args = parser.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///tracking/runs.db")
    Path("tracking").mkdir(exist_ok=True)
    mlflow.set_experiment("five-action-failure")
    with mlflow.start_run(run_name="lora-fold-1" if args.lora else "bert-tiny-fold-1"):
        mlflow.log_params(dict(fold=1,seed=42,learning_rate=5e-4 if args.lora else 5e-5,epochs=3,batch=32,
                               revision=REV,checkpoint="google/bert_uncased_L-2_H-128_A-2"))
        if args.lora:
            mlflow.log_params(dict(rank=8,alpha=16,dropout=0.05,targets="query,value"))
        fit(load(args.data),args.checkpoint,args.lora)
