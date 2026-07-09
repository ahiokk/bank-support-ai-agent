"""ИИ-ассистент поддержки банка.

Пайплайн: RuBERT-классификация -> порог уверенности (human-in-the-loop) ->
LLM-агент с инструментами (данные аккаунта в Postgres + RAG по базе знаний ВТБ).
"""
import os
import json

import torch
from dotenv import load_dotenv
from openai import OpenAI
import psycopg
from psycopg.rows import dict_row
from transformers import AutoTokenizer, AutoModelForSequenceClassification

load_dotenv()

LLM_MODEL = "qwen3-235b-instruct"
EMBED_MODEL = "bge-m3"
CONFIDENCE_THRESHOLD = 0.6
BEST_MODEL_PATH = "pt_save_pretrained"

client = OpenAI(api_key=os.getenv("MWS_API_KEY"), base_url=os.getenv("MWS_BASE_URL"))
conn = psycopg.connect(dbname="bank", user="bank_user", host="localhost", port=5433,
                       password=os.getenv("POSTGRES_PASSWORD"), row_factory=dict_row)

# ---------- RuBERT-классификатор ----------
tokenizer = AutoTokenizer.from_pretrained(BEST_MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(BEST_MODEL_PATH)
model.eval()


def classify(text):
    """Текст обращения -> {intent, confidence}."""
    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = model(**tokens).logits
    prob, pred_id = torch.softmax(logits, dim=-1).max(dim=-1)
    return {"intent": model.config.id2label[int(pred_id)], "confidence": float(prob[0])}


# ---------- Инструменты агента ----------
def get_account_info(client_id):
    with conn.cursor() as cur:
        cur.execute("SELECT full_name, balance FROM clients WHERE id = %s", (client_id,))
        return cur.fetchone()


def get_transactions(client_id):
    with conn.cursor() as cur:
        cur.execute("SELECT ts, amount, type, description, status FROM transactions "
                    "WHERE client_id = %s ORDER BY ts DESC", (client_id,))
        return cur.fetchall()


def create_ticket(client_id, intent, priority, description):
    with conn.cursor() as cur:
        cur.execute("INSERT INTO tickets (client_id, intent, priority, description) "
                    "VALUES (%s, %s, %s, %s) RETURNING id",
                    (client_id, intent, priority, description))
        new = cur.fetchone()
    conn.commit()
    return new


def close_request(ticket_id):
    with conn.cursor() as cur:
        cur.execute("UPDATE tickets SET status = 'closed' WHERE id = %s RETURNING id, status", (ticket_id,))
        updated = cur.fetchone()
    conn.commit()
    return updated


def _vec(embedding):
    return "[" + ",".join(str(x) for x in embedding) + "]"


def search_knowledge_base(query, k=3):
    """Векторный поиск по базе знаний ВТБ (pgvector, bge-m3)."""
    q_emb = client.embeddings.create(model=EMBED_MODEL, input=query).data[0].embedding
    with conn.cursor() as cur:
        cur.execute("SELECT answer, source_url, category FROM knowledge_base "
                    "ORDER BY embedding <=> %s::vector LIMIT %s", (_vec(q_emb), k))
        return cur.fetchall()


tool_functions = {
    "get_account_info": get_account_info,
    "get_transactions": get_transactions,
    "create_ticket": create_ticket,
    "close_request": close_request,
    "search_knowledge_base": search_knowledge_base,
}

tools = [
    {"type": "function", "function": {
        "name": "get_account_info",
        "description": "Данные счёта клиента: имя и текущий баланс. Для вопросов про баланс/счёт.",
        "parameters": {"type": "object",
                       "properties": {"client_id": {"type": "integer", "description": "ID клиента"}},
                       "required": ["client_id"]}}},
    {"type": "function", "function": {
        "name": "get_transactions",
        "description": "Последние операции клиента (дата, сумма, тип, описание, статус). Для вопросов про платежи, списания, историю.",
        "parameters": {"type": "object",
                       "properties": {"client_id": {"type": "integer", "description": "ID клиента"}},
                       "required": ["client_id"]}}},
    {"type": "function", "function": {
        "name": "search_knowledge_base",
        "description": "Поиск по базе знаний ВТБ (тарифы, правила, чарджбек, как что-то сделать, что такое X). Использовать для ОБЩИХ вопросов, не привязанных к аккаунту.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "Суть вопроса клиента для поиска"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "create_ticket",
        "description": "Создать заявку оператору. Для сложных вопросов/действий, которые агент не выполняет сам: спор по операции, перевыпуск/разблокировка карты, закрытие счёта, мошенничество.",
        "parameters": {"type": "object", "properties": {
            "client_id": {"type": "integer", "description": "ID клиента"},
            "intent": {"type": "string", "description": "Тема обращения"},
            "priority": {"type": "string", "enum": ["low", "normal", "high"],
                         "description": "high — мошенничество, блокировка, споры"},
            "description": {"type": "string", "description": "Краткое описание сути"}},
            "required": ["client_id", "intent", "priority", "description"]}}},
    {"type": "function", "function": {
        "name": "close_request",
        "description": "Закрыть заявку (пометить решённой) после обработки простого вопроса.",
        "parameters": {"type": "object",
                       "properties": {"ticket_id": {"type": "integer", "description": "ID заявки"}},
                       "required": ["ticket_id"]}}},
]

SYSTEM_PROMPT = """Ты — вежливый ассистент службы поддержки банка. Отвечай на русском, кратко и по делу.

В сообщении тебе дают: client_id клиента, предполагаемую тему (интент) и текст обращения.

Правила:
1. Вопросы про аккаунт (баланс, операции, статус платежа) — получи данные через get_account_info / get_transactions и ответь.
2. Общие вопросы (тарифы, правила, чарджбек, «как сделать X», «что такое Y») — вызови search_knowledge_base и отвечай ТОЛЬКО по найденному тексту. Не выдумывай факты. Если релевантного нет — честно скажи и предложи оператора.
3. Сложные действия, которые сам не выполнишь (спор по операции, перевыпуск/разблокировка карты, закрытие счёта, мошенничество) — заведи заявку через create_ticket с нужным priority и сообщи клиенту.
4. Никогда не выдумывай данные — используй только то, что вернули инструменты.
5. Не проси у клиента client_id — он тебе уже известен.
"""


def run_agent(client_id, text, intent, confidence, on_tool=None):
    """Цикл tool calling. on_tool(name, args, result) — опциональный колбэк для UI."""
    hint = f"Тема (интент классификатора): {intent} (уверенность {confidence:.2f})."
    if confidence < CONFIDENCE_THRESHOLD:
        hint += (" Уверенность низкая — тема определена неточно; опирайся на текст обращения "
                 "и базу знаний, а при сомнении заведи заявку оператору.")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"client_id={client_id}\n{hint}\nОбращение клиента: {text}"},
    ]
    while True:
        response = client.chat.completions.create(model=LLM_MODEL, messages=messages, tools=tools)
        msg = response.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        for tc in msg.tool_calls:
            func = tool_functions[tc.function.name]
            args = json.loads(tc.function.arguments)
            result = func(**args)
            if on_tool:
                on_tool(tc.function.name, args, result)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, default=str, ensure_ascii=False)})


def handle(client_id, text, on_tool=None):
    """Полный пайплайн: classify (intent+confidence как подсказка) -> LLM-агент -> ответ/RAG/заявка."""
    c = classify(text)
    intent, confidence = c["intent"], c["confidence"]
    trace = []

    def _cb(name, args, result):
        trace.append(name)
        if on_tool:
            on_tool(name, args, result)

    answer = run_agent(client_id, text, intent, confidence, on_tool=_cb)
    return {"answer": answer, "intent": intent, "confidence": confidence,
            "escalated": "create_ticket" in trace}
