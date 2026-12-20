"""Run the local ML environment from an isolated Airflow installation."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
from airflow import DAG
from airflow.operators.bash import BashOperator

ROOT = Path(__file__).resolve().parents[1]

with DAG("trajectory_lora", schedule=None, catchup=False, max_active_runs=1,
         start_date=datetime(2026,1,1,tzinfo=timezone.utc)) as dag:
    def stage(name, args):
        return BashOperator(task_id=name,cwd=str(ROOT),
                            bash_command=".venv/bin/python monitoring/"+args,
                            do_xcom_push=False, execution_timeout=timedelta(minutes=10))

    train = stage("fine_tune","train.py data/processed monitoring/local/pretrained --lora")
    replay = stage("verify_adapter","replay.py data/processed --lora")
    monitor = stage("check_drift","monitor.py --lora")
    train >> replay >> monitor

if __name__=="__main__":
    result = dag.test()
    if result.state != "success":
        raise SystemExit("Pipeline failed")
