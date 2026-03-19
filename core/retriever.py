import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class FaissRetriever:
    def __init__(self, index_path="faiss/index.faiss", docs_path="faiss/docs.json", meta_path="faiss/meta.json"):
        self.model = SentenceTransformer("ai-forever/FRIDA")

        # Загружаем индекс
        self.index = faiss.read_index(index_path)

        # Загружаем документы и метаданные
        with open(docs_path, "r", encoding="utf-8") as f:
            self.docs = json.load(f)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadatas = json.load(f)

    def search(self, query, top_k=5):
        # Добавляем префикс — это важно!
        query = f"{query}"
        query_embedding = self.model.encode([query])

        D, I = self.index.search(np.array(query_embedding).astype("float32"), top_k)

        results = []
        for idx in I[0]:
            if idx < len(self.docs):
                results.append({
                    "text": self.docs[idx],
                    "metadata": self.metadatas[idx]
                })
        return results
