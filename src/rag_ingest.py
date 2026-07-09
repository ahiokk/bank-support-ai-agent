"""Загрузка базы знаний ВТБ в pgvector: чанкинг -> эмбеддинг bge-m3 -> вставка.
Запуск: python src/rag_ingest.py (из корня проекта)."""
import os
import json

from dotenv import load_dotenv
from openai import OpenAI
import psycopg

load_dotenv()
client = OpenAI(api_key=os.getenv("MWS_API_KEY"), base_url=os.getenv("MWS_BASE_URL"))
conn = psycopg.connect(dbname="bank", user="bank_user", host="localhost", port=5433,
                       password=os.getenv("POSTGRES_PASSWORD"))

KB_PATH = os.path.join("db", "vtb_kb_clean.json")


def vec(embedding):
    return "[" + ",".join(str(x) for x in embedding) + "]"


def build_rows(kb):
    rows = []
    for it in kb["intents"]:
        q = " ".join(it["questions"])
        rows.append({"intent": it["intent"], "category": it["category"], "question": q,
                     "answer": it["answer"], "url": it["source_url"], "embed_text": f"{q} {it['answer']}"})
    for block in kb.get("pointer_only_topics", []):
        for t in block["topics"]:
            rows.append({"intent": "pointer_only", "category": "Перенаправление", "question": t["topic"],
                         "answer": f"По этому вопросу актуальная инструкция — в приложении ВТБ Онлайн или на сайте: {t['source_url']}",
                         "url": t["source_url"], "embed_text": t["topic"]})
    return rows


def main():
    with open(KB_PATH, encoding="utf-8") as f:
        kb = json.load(f)
    rows = build_rows(kb)
    print(len(rows), "чанков", flush=True)

    embeddings = []
    for r in rows:
        e = client.embeddings.create(model="bge-m3", input=r["embed_text"]).data[0].embedding
        embeddings.append(e)
    dim = len(embeddings[0])
    print("размерность вектора:", dim, flush=True)

    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute("DROP TABLE IF EXISTS knowledge_base")
        cur.execute(f"""CREATE TABLE knowledge_base (
            id SERIAL PRIMARY KEY, intent VARCHAR(80), category VARCHAR(120),
            question TEXT, answer TEXT, source_url TEXT, embedding vector({dim}))""")
        for r, emb in zip(rows, embeddings):
            cur.execute(
                "INSERT INTO knowledge_base (intent, category, question, answer, source_url, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                (r["intent"], r["category"], r["question"], r["answer"], r["url"], vec(emb)))
    conn.commit()
    print("загружено в knowledge_base:", len(rows), flush=True)

    # smoke-тест поиска
    q_emb = client.embeddings.create(model="bge-m3", input="как оспорить операцию по карте").data[0].embedding
    with conn.cursor() as cur:
        cur.execute("SELECT category, answer FROM knowledge_base ORDER BY embedding <=> %s::vector LIMIT 3",
                    (vec(q_emb),))
        print("--- поиск по 'как оспорить операцию по карте' ---", flush=True)
        for cat, ans in cur.fetchall():
            print("-", cat, "::", ans[:80], "...", flush=True)


if __name__ == "__main__":
    main()
