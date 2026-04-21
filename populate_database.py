import argparse
import os
import shutil
from langchain.document_loaders.pdf import PyPDFDirectoryLoader 
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
from get_embedding_function import get_embedding_function
from langchain.vectorstores.chroma import Chroma

CHROMA_PATH = "chroma"
DATA_PATH = "data"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    args = parser.parse_args()
    if args.reset:
        print("Мэдээллийн санг цэвэрлэсэн.")
        clear_database()

    # шинэчлэх эсвэл үүсгэх
    documents = load_documents()
    chunks = split_documents(documents)
    add_to_chroma(chunks)

def load_documents():
    documents = []

    pdf_loader = PyPDFDirectoryLoader(DATA_PATH)
    try:
        documents.extend(pdf_loader.load())
        print("PDF (text) файлууд уншигдлаа.")
    except Exception as e:
        print("PDF text уншихад алдаа гарлаа:", e)

    for filename in os.listdir(DATA_PATH):
        if filename.endswith(".pdf"):
            file_path = os.path.join(DATA_PATH, filename)
            try:
                loader = UnstructuredPDFLoader(file_path)
                documents.extend(loader.load())
                print(f"{filename} OCR PDF уншигдлаа.")
            except Exception:
                pass

    for filename in os.listdir(DATA_PATH):
        if filename.endswith(".docx"):
            file_path = os.path.join(DATA_PATH, filename)
            loader = Docx2txtLoader(file_path)
            documents.extend(loader.load())
            print(f"{filename} DOCX уншигдлаа.")

    return documents
    

def split_documents(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        length_function=len,
        is_separator_regex=False,
    )
    return text_splitter.split_documents(documents)

def add_to_chroma(chunks: list[Document]):
    # Одоо байгаа мэдээллийн санг ачааллуулах.
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )

    # Хуудас тооцооллох.
    chunks_with_ids = calculate_chunk_ids(chunks)

    # Материал нэмэх эсвэл шинэчлэх.
    existing_items = db.get(include=[]) 
    existing_ids = set(existing_items["ids"])
    print(f"Мэдээллийн сан дахь одоо байгаа материалын тоо: {len(existing_ids)}")

    # Зөвхөн өгөгдлийн санд байхгүйг нь нэмэх.
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f"Шинээр нэмсэн материал: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
        db.persist()
    else:
        print("Шинээр нэмэх материал алга")


def calculate_chunk_ids(chunks):

    # Иймэрхүү байдлаар эх сурвалжаа гаргана "data/monopoly.pdf:6:2"
    # Page Source : Page Number : Chunk Index

    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        # Metadata нэмэх.
        chunk.metadata["id"] = chunk_id

    return chunks

def clear_database():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)


if __name__ == "__main__":
    main()