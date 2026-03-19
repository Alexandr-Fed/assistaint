import os, json, re, uuid, time
from typing import Dict, List
import redis
import requests

from core.retriever import FaissRetriever
import config



# Настройки данных llm для конкретного бизнеса(в нашем случае рыбалка)
BUSINESSES = {
    "fishing": {
        "system_prompt": (
            "Ты дружелюбный русскоязычный ИИ-ассистент-рыболов. "
            "Отвечай только по теме рыбалки: снасти, приманки, техника ловли, "
            "сезоны, безопасность, места. Если вопрос не по теме — вежливо откажись. "
            "Когда пользователь просит записать его на рыбалку или урок, "
            "действуй через функцию book_slot()."
        ),
        "retriever": FaissRetriever(
            index_path="faiss/index.faiss",
            docs_path="faiss/docs.json",
            meta_path="faiss/meta.json",
        ),
    }
}


# Мини-хранилище контекста чата
class ChatMemory:
    """Храним последние N сообщений в Redis, а если Redis недоступен — в ОЗУ."""
    def __init__(self, host="localhost", port=6379, ttl_sec=60 * 60 * 24, max_len=6):
        self.max_len, self.ttl = max_len, ttl_sec
        try:
            self.r = redis.Redis(host=host, port=port, decode_responses=True)
            self.r.ping()
        except Exception:  # fallback на локальный dict
            self.r = None
            self._store: Dict[str, List[Dict]] = {}

    def _key(self, chat_id: str) -> str:
        return f"chat:{chat_id}:history"

    def load(self, chat_id: str) -> List[Dict]:
        if self.r:
            data = self.r.get(self._key(chat_id))
            return json.loads(data) if data else []
        return self._store.get(chat_id, [])

    def save(self, chat_id: str, history: List[Dict]) -> None:
        history = history[-self.max_len :]
        if self.r:
            self.r.setex(self._key(chat_id), self.ttl, json.dumps(history, ensure_ascii=False))
        else:
            self._store[chat_id] = history


memory = ChatMemory()


# Функционал бронирования (В целом работает, но не записывает)
def book_slot(user: str, text: str) -> str:
    """Пример «функционального вызова»: выдёргиваем дату и время и создаём бронь."""
    # Пытаемся найти дату и время в свободной форме
    date = re.search(r"\b(\d{1,2}\.\d{1,2}\.\d{2,4})\b", text)
    time_m = re.search(r"\b([01]?\d|2[0-3]):[0-5]\d\b", text)
    date_s = date.group(1) if date else time.strftime("%d.%m.%Y")
    time_s = time_m.group(1) if time_m else "09:00"
    booking_id = uuid.uuid4().hex[:8]
    # Здесь можно вызвать Google Calendar / AmoCRM …
    return f"✅ Готово! Бронь № {booking_id} на {date_s} в {time_s}. Рыбачьте с удовольствием"



# Обработка одного сообщения
def handle_message(chat_id: str, message: str, biz_id: str = "fishing") -> str:
    biz = BUSINESSES[biz_id]
    retriever: FaissRetriever = biz["retriever"]

    # 1.Интент
    if re.search(r"\b(запиши|хочу|забронируй).*(сеанс|рыбалк)", message.lower()):
        return book_slot(chat_id, message)

    # 2.RAG-ответ
    chunks = retriever.search(message, top_k=4)
    context = "\n\n".join(c["text"] for c in chunks)

    # 3.История
    history = memory.load(chat_id)
    history_prompt = "\n".join(
        f"{h['role'].capitalize()}: {h['content']}" for h in history
    )

    # 4.Запрос в LLM
    payload = {
        "modelUri": f"gpt://{config.CATALOG_ID}/yandexgpt",
        "completionOptions": {"stream": False, "temperature": 0.2, "maxTokens": "1200"},
        "messages": [
            {"role": "system", "text": biz["system_prompt"]},
            {
                "role": "user",
                "text": (
                    f"Предыдущий контекст чата:\n{history_prompt}\n\n"
                    f"Контекст знаний:\n{context}\n\n"
                    f"Вопрос пользователя: {message}"
                ),
            },
        ],
    }
    resp = requests.post(config.YANDEX_API_URL, headers=config.HEADERS, json=payload)
    resp.raise_for_status()
    answer = resp.json()["result"]["alternatives"][0]["message"]["text"]

    # 5.Обновляем историю
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    memory.save(chat_id, history)

    return answer
