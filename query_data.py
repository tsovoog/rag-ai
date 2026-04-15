import argparse
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM  # Шинэчлэгдсэн сан

from get_embedding_function import get_embedding_function

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    # CLI (Command Line Interface) үүсгэх
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)

def query_rag(query_text: str):
    # Мэдээллийн санг бэлдэх
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Өгөгдлийн сангаас хайлт хийх (Хамгийн ойр 5 хэсгийг авна)
    results = db.similarity_search_with_score(query_text, k=5)

    # Олдсон хэсгүүдийг нэгтгэж контекст үүсгэх
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # LLM Моделийг дуудах (OllamaLLM ашиглав)
    model = OllamaLLM(model="mistral")
    response_text = model.invoke(prompt)

    # Эх сурвалжуудыг цуглуулах (PDF-ийн нэр болон хуудас)
    sources = [doc.metadata.get("id", None) for doc, _score in results]
    formatted_response = f"Хариулт: {response_text}\n\nЭх сурвалж: {sources}"
    
    print(formatted_response)
    return response_text

if __name__ == "__main__":
    main()