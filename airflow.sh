#!/bin/sh
# Airflow с настройками проекта: sh airflow.sh standalone
ROOT="$(cd "$(dirname "$0")" && pwd)"
export AIRFLOW_HOME="$ROOT/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$ROOT/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
# Локальный учебный режим без пароля, поэтому сервер слушает только этот компьютер.
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__API__PORT="${AIRFLOW_PORT:-8080}"
export AIRFLOW__API__BASE_URL="http://127.0.0.1:$AIRFLOW__API__PORT"
export AIRFLOW__CORE__EXECUTION_API_SERVER_URL="$AIRFLOW__API__BASE_URL/execution/"
# macOS: без этого дочерние процессы Airflow могут падать.
export no_proxy="*" OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export PATH="$ROOT/.venv-airflow/bin:$PATH"
exec airflow "$@"
