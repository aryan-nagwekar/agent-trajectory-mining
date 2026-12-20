#!/bin/sh
set -eu
export AIRFLOW_HOME="$PWD/monitoring/local/airflow"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/monitoring"
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export AIRFLOW__USAGE_DATA_COLLECTION__ENABLED=False
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=True
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/python monitoring/trajectory_dag.py
