# bank-support-ai-agent

ИИ-ассистент поддержки банка: классификация клиентских обращений (RuBERT) + LLM-агент с инструментами над реальной БД и базой знаний. Проект сделан по мотивам кейса ВТБ (автоклассификация обращений контакт-центра и бот-помощник).

> 🚧 Учебный проект. База знаний собрана из **публичных** источников (vtb.ru, mos.ru, пресс-комментарии ВТБ) и используется как учебный/демо-датасет, не как официальный источник.

## Архитектура

```
Обращение = (client_id, текст)
        │
        ▼
1. RuBERT: классификация  →  интент + уверенность (подсказка агенту)
        │
        ▼
2. LLM-агент (tool calling) решает и действует:
   ├─ вопрос по аккаунту   → get_account_info / get_transactions (Postgres) → ответ
   ├─ общий вопрос         → search_knowledge_base (RAG, pgvector + bge-m3) → ответ по базе знаний
   └─ сложное/действие     → create_ticket (заявка оператору) = эскалация
```

Классификатор даёт **подсказку и сигнал уверенности**, а решение (ответить / найти в базе знаний / завести заявку) принимает LLM-агент. Это ближе к реальным системам, чем жёсткий порог.

## Результаты классификатора

Датасет: [banking77](https://huggingface.co/datasets/PolyAI/banking77) (77 интентов), переведён на русский через LLM.

| Метрика (отложенный тест, 3076) | Значение |
|---|---|
| **macro-F1** | **0.92** |
| accuracy | 0.92 |

Модель: дообученный `DeepPavlov/rubert-base-cased`. Трекинг экспериментов — MLflow.

## Стек

Python, PyTorch, Transformers (RuBERT), scikit-learn, MLflow · OpenAI-совместимый LLM API (qwen3-235b) + эмбеддинги bge-m3 · PostgreSQL + pgvector (Docker) · psycopg · Chainlit (UI).

## Структура

```
main.ipynb           — исследование: EDA, перевод, обучение RuBERT, оценка
src/agent.py         — агент: classify + инструменты + RAG + tool-calling loop
src/rag_ingest.py    — загрузка базы знаний в pgvector
app.py               — Chainlit-интерфейс (чат + видимые вызовы инструментов + кнопки)
db/init.sql          — схема + mock-данные аккаунтов
db/vtb_kb_clean.json — база знаний ВТБ (проверенные источники)
docker-compose.yml   — PostgreSQL + pgvector
```

## Запуск

1. Окружение:
   ```
   python -m venv .venv && .\.venv\Scripts\Activate.ps1
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```
2. `.env` (не коммитится): `MWS_API_KEY`, `MWS_BASE_URL`, `POSTGRES_PASSWORD`.
3. База данных:
   ```
   docker compose up -d
   Get-Content db/init.sql | docker exec -i bank_db psql -U bank_user -d bank
   python src/rag_ingest.py
   ```
4. Интерфейс:
   ```
   chainlit run app.py
   ```

## Ограничения

- База знаний — небольшой учебный срез публичных FAQ ВТБ; часть тем помечена как «направить к источнику». Тарифы/комиссии не включены (в PDF). Перед серьёзным использованием источники нужно верифицировать.
- Модель обучена на переводе banking77 → возможны неточности перевода; для реальной эксплуатации нужен русский доменный датасет.
