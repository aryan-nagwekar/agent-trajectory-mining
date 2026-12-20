# Can five actions predict a failed coding run?

I fine-tuned [Google’s two-layer BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) on normalized action and outcome tokens from steps 0–4. The model sees no issue IDs, repository names, raw commands, later steps or final labels as input. The classifier head starts randomly initialized. AdamW updates both the head and the pretrained encoder.

## Recorded run

| Grouped fold 1 | Eligible runs | AUROC | Brier score |
|---|---:|---:|---:|
| Training | 3,176 | — | — |
| Calibration, used as monitoring reference | 792 | 0.612 | 0.234 |
| Held-out test, used as incoming batch | 993 | 0.601 | 0.246 |

Four of 4,965 runs lacked a complete prefix. Tasks are disjoint across the three partitions. Higher AUROC and lower Brier scores are preferable. The random head on pretrained features scored 0.549 calibration AUROC before training. The first attention query matrix changed by 0.174 in L2 norm during training. [Recorded scores](scores.json)

This is an exploratory single-fold run. The original study's five-fold fixed-cohort results use a different population. These measurements do not demonstrate an improvement over LightGBM.

## Experiment tracking and monitoring

MLflow records the seed, optimizer settings, checkpoint revision, epoch metrics, weights, tokenizer and batch reports locally. Reloading the MLflow artifact reproduced all 993 held-out probabilities within 0.00001.

Evidently compared predicted failure probability, action error count and framework. No column crossed the 0.05 significance threshold. With a 50% drift-share threshold, two of three columns must drift to trigger an alert. A separate alert checks for an AUROC drop of at least 0.05. The observed drop was 0.0105. Both alerts fired on a separate synthetic test with inverted score rankings and elevated error counts.

This is offline batch monitoring. The split is task-based, so these results cannot establish stability over time. The thresholds illustrate an alerting policy and need validation on operational traffic. The tests assume independent samples even though runs can share tasks within a partition.

## Reproduce from the repository root

Use the original study's normalization and split stages to obtain runs.parquet, steps.parquet and splits.parquet. Pass their parent directory to the scripts. Use a separate Python 3.11 environment for this extension.

~~~sh
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r monitoring/requirements.txt
sh monitoring/fetch.sh
python monitoring/train.py data/processed monitoring/local/pretrained
python monitoring/replay.py data/processed
python monitoring/monitor.py
python -m pytest -q monitoring
mlflow ui --backend-store-uri sqlite:///tracking/runs.db --host 127.0.0.1
~~~

The fetch script verifies three files from a pinned revision. Training uses two CPU threads. Open monitoring/local/drift.html for the interactive report. To score another labeled batch, pass --current path/to/batch.csv to monitor.py with columns framework, failed (0 or 1), score (probability of failure) and errors (prefix error count). Both classes must occur. Local CSVs and HTML are replaced on rerun. MLflow retains separate runs.

The checkpoint, generated data and tracking database are ignored by Git. No hosted tracking account is needed.

## LoRA and Apache Airflow

I repeated the experiment on the same grouped fold with PEFT adapters on attention query and value matrices. The classifier also trains. Rank 8, alpha 16, dropout 0.05, AdamW at 0.0005, seed 42, batch size 32 and three epochs. The full model used a lower learning rate, so this comparison cannot isolate the effect of adapters alone.

| Training | Held-out AUROC | Brier score |
|---|---:|---:|
| Full fine-tuning | 0.601 | 0.246 |
| LoRA and classifier | 0.587 | 0.244 |

The adapter run updated 8,450 of 4,394,628 parameters in the wrapped model (0.19%). It gave up some ranking performance. This fraction measures trainable parameters, not runtime savings. The saved adapter requires the original pretrained model. [Recorded LoRA metrics](lora_scores.json)

The [Airflow DAG](trajectory_dag.py) runs three tasks sequentially in local test mode. It trains the adapter, reloads the exact MLflow artifact to verify all 993 held-out scores, then compares the calibration and test batches with Evidently. The reference AUROC was 0.591. The batch triggered neither alert. This is an on-demand DAG test without a persistent scheduler.

From the repository root, use the ML environment, processed files and verified pretrained files described above. Keep Airflow in its own Python 3.11 environment.

~~~sh
.venv/bin/python -m venv .venv-airflow
.venv-airflow/bin/pip install apache-airflow==2.11.0 --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.11.0/constraints-3.11.txt
sh monitoring/run_airflow.sh
~~~

Run one local pipeline at a time. LoRA reports and checkpoints go under monitoring/local/lora. Open drift.html there to inspect the distributions. Each execution logs a separate MLflow training run. The full fine-tuning results remain in their original directory.
