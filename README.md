# Bank Support AI Agent

Учебный проект по классификации обращений клиентов банка и обработке запросов через LLM-агента.

В проекте используются две модели классификации:

- TF-IDF и логистическая регрессия — базовое решение;
- дообученный `DeepPavlov/rubert-base-cased` — основная модель.

Обе модели проверяются на одной тестовой выборке Banking77 из 3 076 русскоязычных обращений.

## Результаты

| Модель | Accuracy | Precision macro | Recall macro | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.8599 | 0.8669 | 0.8599 | 0.8601 |
| RuBERT | 0.9168 | 0.9205 | 0.9167 | 0.9166 |

Русские тексты получены переводом Banking77. В тесте обнаружено 470 переводов, совпадающих с переводами из train. На 2 606 неповторяющихся переводах macro-F1 базовой модели составляет 0.8381.

## Как работает приложение

1. RuBERT определяет интент обращения и уверенность.
2. LLM-агент выбирает действие.
3. Инструменты получают данные из PostgreSQL, выполняют поиск по базе знаний или создают заявку оператору.
4. LLM формирует итоговый ответ клиенту.

Доступные инструменты:

- `get_account_info` и `get_transactions` — данные счёта и операций;
- `search_knowledge_base` — RAG-поиск через pgvector;
- `create_ticket` — эскалация обращения оператору.

## Структура

```text
main.ipynb                              обучение и оценка RuBERT
notebooks/tfidf_logreg_baseline.ipynb  TF-IDF и логистическая регрессия
data/                                  итоговые train/test parquet-файлы
src/agent.py                           классификатор, LLM-агент и инструменты
src/evaluate_baseline.py               повторный расчёт метрик baseline
src/evaluate_rubert.py                 повторный расчёт метрик RuBERT
src/plot_training.py                   графики обучения из MLflow
src/rag_ingest.py                      загрузка базы знаний в pgvector
reports/generated/                     проверенные метрики и изображения
db/init.sql                            схема PostgreSQL и демонстрационные данные
app.py                                 интерфейс Chainlit
```

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
Copy-Item .env.example .env
```

В `.env` нужно указать адрес и ключ OpenAI-совместимого API, а также локальный пароль PostgreSQL.

## Запуск

Поднять базу данных:

```powershell
docker compose up -d
Get-Content db/init.sql | docker exec -i bank_db psql -U bank_user -d bank
```

Для RAG нужен локальный файл `db/vtb_kb_clean.json`. Он не публикуется в репозитории. После его добавления:

```powershell
python src/rag_ingest.py
```

RuBERT-модель хранится локально в `pt_save_pretrained/`, поскольку размер весов превышает ограничение GitHub. Её можно получить повторным выполнением `main.ipynb`.

Запуск интерфейса:

```powershell
chainlit run app.py
```

Повторный расчёт результатов:

```powershell
python src/evaluate_baseline.py
python src/evaluate_rubert.py
python src/plot_training.py
```

## Ограничения

- используются переведённые, а не исходно русскоязычные обращения;
- PostgreSQL содержит демонстрационные данные;
- база знаний собрана из публичных материалов и требует проверки перед реальным использованием;
- проект предназначен для учебной демонстрации.
