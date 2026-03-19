import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from bs4 import BeautifulSoup


def extract_text_from_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "form"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ", strip=True).split())


def chunk_text(text, chunk_size=1000, overlap=100, start_index=True):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap, add_start_index=start_index)
    chunks = text_splitter.split_text(text)
    return chunks

def index_documents():
    # Используем FRIDA вместо англоязычной модели
    model = SentenceTransformer("ai-forever/FRIDA")

    docs = []
    metadatas = []  

    for filename in os.listdir("data"):
        path = os.path.join("data", filename)
        if filename.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        elif filename.endswith(".html"):
            with open(path, "r", encoding="utf-8") as f:
                html = f.read()
                text = extract_text_from_html(html)
        else:
            continue

        chunks = chunk_text(text)
        # ⬇️ Добавляем префикс 'search_document:' к каждому чанк-тексту
        prefixed_chunks = [f"{chunk}" for chunk in chunks]
        docs.extend(prefixed_chunks)
        metadatas.extend(
            [{"source": filename, "chunk_index": i} for i in range(len(chunks))]
        )

    embeddings = model.encode(docs, show_progress_bar=True)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))

    # Сохраняем индекс
    os.makedirs("faiss", exist_ok=True)
    faiss.write_index(index, "faiss/index.faiss")

    # Сохраняем чанки и метаданные
    with open("faiss/docs.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    with open("faiss/meta.json", "w", encoding="utf-8") as f:
        json.dump(metadatas, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    index_documents()
