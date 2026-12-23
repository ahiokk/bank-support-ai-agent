# Bank support agent

[Read in Russian](README_RU.md)

A customer asks about a card transaction. A RuBERT classifier identifies the request type, and a language model decides whether to look up account data, search the knowledge base or open a support ticket. I built this as a course project using demo accounts and Russian translations of Banking77.

## What changed after I checked the test set

I found 470 translated test messages that also appeared in the original training pool. On the remaining **2,606 messages**, RuBERT reached **90.5% accuracy** and TF-IDF with logistic regression reached **83.9%**. The baseline's macro F1 on this subset was 0.8381.

For comparison, these are the original scores on all 3,076 test messages, including the overlaps.

| Classifier | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.8599 | 0.8669 | 0.8599 | 0.8601 |
| Fine-tuned `DeepPavlov/rubert-base-cased` | 0.9168 | 0.9205 | 0.9167 | 0.9166 |

## How a request reaches the right tool

RuBERT returns a confidence score and one of 77 intents. The agent chooses a tool, runs it and uses the result to draft the reply.

| Tool | Purpose |
| --- | --- |
| `get_account_info`, `get_transactions` | Read demo account and transaction data from PostgreSQL |
| `search_knowledge_base` | Retrieve relevant passages with pgvector |
| `create_ticket` | Refer a request to a human agent |

## Run locally

Use PowerShell. The PyTorch command below targets CUDA 12.4.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set the endpoint and key for an OpenAI-compatible API and the local PostgreSQL password in `.env`. Start the database and load the example records.

```powershell
docker compose up -d
Get-Content db/init.sql | docker exec -i bank_db psql -U bank_user -d bank
```

Run [main.ipynb](main.ipynb) to train the classifier and save it under `pt_save_pretrained/`. The weights exceed GitHub's file size limit. Retrieval also needs a local `db/vtb_kb_clean.json` file, which is not included in the repository. Once you have that file, load the knowledge base and start Chainlit.

```powershell
python src/rag_ingest.py
chainlit run app.py
```

## Reproduce the evaluation

[The baseline notebook](notebooks/tfidf_logreg_baseline.ipynb) trains the TF-IDF classifier. The Parquet files are in `data/`. To recalculate scores and plot the training history from MLflow, run the following commands.

```powershell
python src/evaluate_baseline.py
python src/evaluate_rubert.py
python src/plot_training.py
```

See [reports/generated](reports/generated) for the recorded results. The classifier and tools live in [src/agent.py](src/agent.py), the interface in [app.py](app.py) and the schema in [db/init.sql](db/init.sql).

## Scope

The evaluation measures intent classification on translated examples. It does not measure how well the entire support conversation works with real customers. The knowledge base draws on public materials and would need review before use at a bank.
