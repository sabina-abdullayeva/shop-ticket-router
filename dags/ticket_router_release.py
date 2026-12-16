"""DAG выпуска модели: prepare → evaluate → validate → publish. Запуск вручную, версия задаётся параметром."""
import os
from datetime import timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

ROOT = Path(__file__).resolve().parent.parent
# Шаги выполняет Python проекта: зависимости Airflow и модели не смешиваются.
PROJECT_PYTHON = os.getenv("PROJECT_PYTHON", str(ROOT / ".venv/bin/python"))

with DAG(
    dag_id="ticket_router_release",
    description="Проверка и выпуск версии модели",
    schedule=None,
    catchup=False,
    max_active_runs=1,  # шаги пишут в общие папки
    params={"version": Param("hybrid", enum=["baseline", "hybrid", "hybrid_c1", "light", "broken"], description="Какую версию выпускать")},
    tags=["shop-ticket-router"],
) as dag:

    def step(name: str, retries: int = 1) -> BashOperator:
        return BashOperator(
            task_id=name,
            bash_command=f'"$PROJECT_PYTHON" -m pipeline.steps {name} --version "$MODEL_VERSION"',
            env={"PROJECT_PYTHON": PROJECT_PYTHON, "MODEL_VERSION": "{{ params.version }}"},
            append_env=True,
            cwd=str(ROOT),
            retries=retries,
            retry_delay=timedelta(seconds=10),
            execution_timeout=timedelta(minutes=10),
        )

    # validate без retry: решение gate от повтора не изменится.
    step("prepare") >> step("evaluate") >> step("validate", retries=0) >> step("publish")
