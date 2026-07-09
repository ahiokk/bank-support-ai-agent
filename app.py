"""Chainlit-интерфейс ИИ-ассистента поддержки банка.

Запуск:  chainlit run app.py
Требует поднятый Postgres (docker compose up -d) и .env с ключами MWS + POSTGRES_PASSWORD.
"""
import chainlit as cl

from src.agent import handle

CLIENTS = {
    1: "Иван Петров", 2: "Мария Смирнова", 3: "Алексей Кузнецов",
    4: "Ольга Соколова", 5: "Дмитрий Волков", 6: "Елена Морозова",
}


@cl.set_starters
async def starters():
    # Быстрые кнопки на приветственном экране (как у бота-помощника ВТБ).
    return [
        cl.Starter(label="💰 Баланс", message="Какой у меня баланс?"),
        cl.Starter(label="📃 Мои операции", message="Покажи мои последние операции"),
        cl.Starter(label="❓ Что такое чарджбек", message="Что такое чарджбек и как его оформить?"),
        cl.Starter(label="⚠️ Оспорить операцию", message="Хочу оспорить операцию, я её не совершал"),
    ]


@cl.on_chat_start
async def on_start():
    cl.user_session.set("client_id", 1)


@cl.on_message
async def on_message(message: cl.Message):
    text = message.content.strip()

    # Смена клиента для демо: "/client 5"
    if text.lower().startswith("/client"):
        try:
            cid = int(text.split()[1])
            cl.user_session.set("client_id", cid)
            await cl.Message(content=f"Готово. Вы вошли как клиент {cid} — {CLIENTS.get(cid, '?')}.").send()
        except (IndexError, ValueError):
            await cl.Message(content="Формат: `/client N` (например, `/client 5`).").send()
        return

    client_id = cl.user_session.get("client_id", 1)

    trace = []

    def on_tool(name, args, result):
        trace.append((name, args, result))

    # Синхронный пайплайн запускаем в потоке, чтобы не блокировать event loop.
    result = await cl.make_async(handle)(client_id, text, on_tool)

    # Показываем работу классификатора как шаг.
    async with cl.Step(name=f"RuBERT → {result['intent']} ({result['confidence']:.2f})", type="tool") as s:
        s.output = (f"интент: {result['intent']}\n"
                    f"уверенность: {result['confidence']:.2f}\n"
                    f"эскалация: {result['escalated']}")

    # Показываем каждый вызванный инструмент (видно, как агент «думает»).
    for name, args, res in trace:
        async with cl.Step(name=f"🔧 {name}", type="tool") as s:
            s.input = str(args)
            s.output = str(res)[:800]

    await cl.Message(content=result["answer"]).send()
