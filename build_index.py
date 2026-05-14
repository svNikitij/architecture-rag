import os
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Путь к папке с .txt файлами
SOURCE_DIR = "knowledge_base"
CHROMA_DIR = "chroma_index"

# Загружаем модель эмбеддингов
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Настройка разбивки текста
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " "],
)

documents = []

# Обрабатываем каждый .txt файл
for filepath in Path(SOURCE_DIR).glob("*.txt"):
    with open(filepath, "r", encoding="utf-8") as file:
        text = file.read()

    # Создаём Document с метаданными
    chunks = text_splitter.split_text(text)
    for i, chunk in enumerate(chunks):
        documents.append(Document(
            page_content=chunk,
            metadata={
                "source": str(filepath),
                "chunk_id": f"{filepath.stem}_{i}"
            }
        ))

# Создаём векторное хранилище
db = Chroma.from_documents(
    documents,
    embedding=embedding_model,
    persist_directory=CHROMA_DIR
)

db.persist()
print(f"Индекс успешно построен и сохранён в '{CHROMA_DIR}'")

