# Shop Ticket Router

Сервис для поддержки интернет-магазина: по тексту обращения на английском выбирает команду или передаёт обращение человеку.

| Команда | Темы |
|---|---|
| `orders` | состав заказа, отмена, добавление товара |
| `delivery` | статус, стоимость, адрес и скорость доставки |
| `billing` | оплата, списания, подписка |
| `refunds` | возвраты и обмен |
| `account` | вход, логин, личные данные |
| `shop` | товары, цены, промокоды, работа сайта |
| `care` | жалобы, просьба позвать человека |
| `operator` | не по теме или низкая уверенность |

Путь В: небольшая ML-модель на CPU. Выбранная версия `hybrid`: TF-IDF (слова, биграммы, символьные n-граммы) + эмбеддинги MiniLM → логистическая регрессия.

## Установка и данные

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
sh download.sh
```

`download.sh` скачивает около 148 МБ, ревизии закреплены.

| Источник | Роль | Лицензия |
|---|---|---|
| [ABCD](https://github.com/asappresearch/abcd) | диалоги людей с поддержкой магазина, основа train/dev/test | MIT |
| [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) | обращения не по теме | CC BY 3.0 |
| [Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | команда `care` и небольшая добавка | CDLA-Sharing-1.0 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | эмбеддинги | Apache-2.0 |

Из ABCD берутся первые две содержательные реплики покупателя. Имена, email, телефоны и номера удаляются. Разметка интентов по командам лежит в `params.yaml`.

## Pipeline

```bash
.venv/bin/python -m pipeline.steps prepare
.venv/bin/python -m pipeline.steps train --version hybrid
.venv/bin/python -m pipeline.steps evaluate --version hybrid
.venv/bin/python -m pipeline.steps validate --version hybrid
.venv/bin/python -m pipeline.steps publish --version hybrid
```

Версии: `baseline`, `hybrid`, `broken`. Сначала выполните `train` и `evaluate` для `baseline`, с ним сравнивается gate. Если версия заблокирована, `validate` завершается с кодом 1.

| Шаг | Вход | Выход |
|---|---|---|
| `prepare` | `data/raw` | `data/processed/{train,dev,test}.csv` |
| `train` | `data/processed`, `params.yaml` | `artifacts/models/<версия>.joblib` |
| `evaluate` | модель, test, `eval/eval_v2.csv` | `artifacts/reports/<версия>.json` |
| `validate` | отчёт и пороги | код 0 или 1 |
| `publish` | модель и отчёт | `artifacts/published/releases/<id>/`, ссылка `current` |

`publish` сам перепроверяет gate и сверяет хеш модели с отчётом, поэтому выпустить непроверенный файл нельзя. Повтор с той же моделью ничего не меняет. При выпуске новой модели прежняя остаётся по ссылке `previous`.

Повторное обучение даёт те же предсказания, но другой хеш файла: порядок записи внутри joblib меняется от запуска к запуску.

## Airflow

Airflow стоит в отдельном окружении, чтобы не менять зависимости проекта:

```bash
uv venv --python 3.11 .venv-airflow
uv pip install --python .venv-airflow/bin/python "apache-airflow==3.4.1" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.1/constraints-3.11.txt"
sh airflow.sh standalone
```

DAG `ticket_router_release`: `prepare → evaluate → validate → publish`, запуск вручную. Обучение в DAG не входит: сначала обучите версии командой `train` и оцените `baseline`.

Интерфейс: http://127.0.0.1:8080 → `ticket_router_release` → Trigger, версия выбирается в поле `version`. То же из второго терминала:

```bash
sh airflow.sh dags unpause ticket_router_release
sh airflow.sh dags trigger ticket_router_release -c '{"version": "hybrid"}'
```

| Запуск | Версия | validate | publish | Итог |
|---|---|---|---|---|
| `demo-1-success` | hybrid | success | success | выпущен `hybrid-4a085602519f` |
| `demo-2-blocked` | broken | **failed** | upstream_failed | выпуск не изменился |
| `demo-3-repeat` | hybrid | success | success | «уже выпущен, изменений нет» |

Подробности запусков: `artifacts/airflow_runs.json`, скриншоты: `artifacts/screenshots/`. Остальные шаги при сбое повторяются один раз, `validate` не повторяется: решение gate от этого не изменится.

Вход без пароля включён только для локальной работы, сервер слушает `127.0.0.1`. Если порт занят, задайте `AIRFLOW_PORT`.

## MLflow

Запись версии после `evaluate`. С флагом `--register` версия попадает в Registry, если прошла gate:

```bash
.venv/bin/python -m pipeline.track --version baseline
.venv/bin/python -m pipeline.track --version broken
.venv/bin/python -m pipeline.track --version hybrid --register
```

Просмотр на http://127.0.0.1:5001:

```bash
.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

- **Run:** параметры, метрики, отчёт, `params.yaml`, `requirements.txt`, eval-набор, три трассы на учебных фразах.
- **Теги:** хеши кода, модели, train, test и eval, ревизии источников, коммит, результат gate.
- **Registry:** модель `shop-ticket-router`, алиас `champion` у выпущенной версии, `previous` у предыдущей. Та же модель повторно не регистрируется.
- Веса MiniLM в Registry не входят. При загрузке оттуда задайте `MINILM_DIR`.

Сводка выпуска с run ID: `artifacts/mlflow_release.json`.

## Сервис и тесты

Сервис отдаёт выпущенную модель `artifacts/published/current`, поэтому сначала выполните `publish`.

```bash
.venv/bin/python -m uvicorn app.main:app
```

```bash
.venv/bin/python -m pytest -q
```

Пример запроса:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text": "Where is my parcel?"}'
```

`GET /version` возвращает версию модели, выпуск (`release_id`) и коммит кода. Пустой или слишком длинный текст получает код 422.

## Docker

Нужны выпущенная модель (`publish`) и веса MiniLM (`download.sh`): они копируются в образ, поэтому контейнер работает без сети.

```bash
TAG=$(sh build.sh)
docker run -d --name router -p 127.0.0.1:8000:8000 "$TAG"
python3 smoke.py http://127.0.0.1:8000
docker rm -f router
```

Тег: `shop-ticket-router:<выпуск>-<коммит>`. Если есть незакоммиченные изменения, в конце будет `-dirty`, такой образ не выпускайте.

`smoke.py` проверяет `/health`, `/version`, один запрос и отказ на пустой текст, при ошибке завершается с кодом 1. Вторым аргументом можно передать ожидаемый `release_id`. Сервис в контейнере работает не от root и занимает около 250 МБ памяти, образ 263 МБ в сжатом виде.

## CI

`.github/workflows/ci.yml` запускается при каждом push в `main` и в pull request, без ключей, GPU, исходных данных и MiniLM:

1. **Тесты.** Модель обучается на крошечных искусственных данных.
2. **Quality gate** по сохранённым отчётам: `hybrid` должна пройти, `broken` должна быть заблокирована. Тест `test_reports.py` пересчитывает macro-F1 и долю верных случаев из матрицы ошибок и ответов, поэтому исправить только итоговое число не получится.
3. **Docker:** сборка образа с учебной моделью и smoke-test.

CI не переобучает настоящую модель: после изменения данных, признаков или eval заново выполните `evaluate` и закоммитьте отчёты.

## Результаты

| Версия | Macro-F1, тест ABCD | Не по теме → оператор | Ручные случаи | Gate |
|---|---|---|---|---|
| baseline (TF-IDF, слова) | 0,942 | 0,950 | 11/17 | заблокирована |
| **hybrid** | **0,962** | **0,962** | **16/17** | **прошла** |
| broken (перемешанные метки) | 0,145 | 1,000 | 2/17 | заблокирована |

Задержка `hybrid` на Apple M4 Max: p50 4,0 мс, p95 6,6 мс на запрос, без учёта HTTP.

**Как выбрана модель.** На dev (`pipeline.compare`) варианты почти равны: 0,967 у TF-IDF с n-граммами и 0,971 у гибрида.
На 48 ручных фразах другого стиля (`pipeline.compare_style`) разница большая: 25 против 38 верных. Поэтому выбран гибрид.

### Разобранные ошибки

- **f15** «pakage never came n its been 2 wks!!» → `operator` вместо `delivery`: опечатки и сокращения в каждом втором слове.
- **Тест ABCD** «i think i got charged a different amount for my order…» → `billing` вместо `delivery`: человек отошёл от сценария, ответ модели разумен, а метка спорная.

## Ограничения

- ABCD написан по общим сценариям, поэтому 0,962 завышает качество на незнакомых формулировках. Ориентир для них: 38 из 48 на ручных фразах.
- `eval_v2` написан после просмотра примеров ABCD, поэтому не полностью независим.
- `care` обучается и проверяется только на синтетическом Bitext, её recall 1,0 ненадёжен.
- Порог уверенности на dev получился 0,2, то есть почти не срабатывает: чужие темы отсекает класс `operator`.

## История

Этап 1 (только Bitext) сохранён в `artifacts/history_bitext/`. Macro-F1 0,999 на тесте Bitext не отражал качества: фразы почти повторялись. Поэтому данные заменены.

## Осталось сделать

- [x] Данные, модель, gate, API, тесты
- [x] MLflow: runs, Registry, трассы
- [x] Шаг publish и Airflow DAG
- [x] Dockerfile, smoke-test, CI
- [ ] Сводка мониторинга, откат, `project_passport.md`
