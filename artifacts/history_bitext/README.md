# Support router

Сервис для оператора поддержки интернет-магазина: по тексту обращения (на английском) выбирает команду
`orders`, `delivery`, `billing`, `refunds`, `account` или `care`. При низкой уверенности передаёт обращение человеку (`operator`).

Путь В: небольшая ML-модель на CPU. Baseline: TF-IDF по словам + логистическая регрессия. Кандидат: плюс символьные n-граммы. Выбранная версия `candidate_v2`: ещё стемминг и удаление стоп-слов.

## Установка

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Данные

Bitext Customer Support, лицензия CDLA-Sharing-1.0, 19,2 МБ, ревизия закреплена в `params.yaml`.

```bash
curl -fL --create-dirs -o data/raw/bitext.csv "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
```

## Pipeline

```bash
.venv/bin/python -m pipeline.steps prepare
.venv/bin/python -m pipeline.steps train --version baseline
.venv/bin/python -m pipeline.steps evaluate --version baseline
.venv/bin/python -m pipeline.steps validate --version baseline
```

Повторите последние три шага для `candidate`, `candidate_v2` и `broken`. `validate` завершается с кодом 1, если версия заблокирована.

## Сервис и тесты

```bash
.venv/bin/python -m uvicorn app.main:app
```

```bash
.venv/bin/python -m pytest -q
```

## Результаты на eval v1

| Версия | Верно из 17 | Accuracy | Macro-F1 на тесте Bitext | Gate (порог 0,80) |
|---|---|---|---|---|
| baseline | 10 | 0,588 | 0,996 | заблокирована |
| candidate | 13 | 0,765 | 0,999 | заблокирована |
| **candidate_v2** | **15** | **0,882** | **0,999** | **прошла** |
| broken | 2 | 0,118 | 0,125 | заблокирована |

Порог и eval-набор после получения результатов не менялись. Macro-F1 на тесте считается без порога уверенности.
Подробности по каждому случаю: `artifacts/reports/`.

### Как выбран candidate_v2

`python -m pipeline.compare` перебирает 60 конфигураций и 7 порогов уверенности на `eval/dev_v1.csv` (48 фраз).
Лучший результат dev по типу модели: LogReg 0,833, LinearSVC 0,792, ComplementNB 0,792.
Выбраны LogReg (C=5), стемминг и удаление стоп-слов, символьные n-граммы, порог 0,35.

### Две ошибки candidate_v2

- **e06** «copy of the bill for my accountant» → `account` вместо `billing`. Стеммер превращает `accountant` в `account`.
- **e17** «Write me a poem about the sea» → `care` вместо `operator`. В обучении `write` встречается только в `care`, примеров не по теме нет.

## Ограничения

- Оценка на dev оптимистична: 420 вариантов сравнивались на 48 фразах.
- Ошибки первого кандидата на eval v1 были известны до составления dev, поэтому eval v1 для `candidate_v2` не полностью независим.

- Данные Bitext частично синтетические, фразы похожи друг на друга. `test_macro_f1` поэтому завышен, решение о выпуске принимается по `eval/`.
- 17 валидных eval-случаев: одна ошибка меняет accuracy примерно на 6 п.п.

## Осталось сделать

- [x] Обучить версии на настоящих данных
- [x] Получить версию, которая проходит gate, и описать две ошибки
- [ ] MLflow: runs, Registry
- [ ] Шаг publish и Airflow DAG
- [ ] Dockerfile, smoke-test, CI
- [ ] Сводка мониторинга, откат, `project_passport.md`
