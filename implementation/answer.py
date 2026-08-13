import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

load_dotenv(override=True)

DB_NAME = str(Path(__file__).parent.parent / "vector_db")

# Has to be same as ingest embedding model
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")

gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
mistral_url = "https://api.mistral.ai/v1"


gemini = OpenAI(base_url=gemini_url, api_key=os.getenv("GEMINI_API_KEY"))
# mistral = OpenAI(base_url=mistral_url, api_key=os.getenv("MISTRAL_API_KEY"))

gemini_model_name = "gemini-3.5-flash"
# mistral_model_name = "mistral-medium-latest"



RETRIEVAL_K = 10  # How many chunks to retrieve

SYSTEM_PROMPT = """You are a knowledgeable assistant representing ShieldAI Insurance Solutions.
Answer the user's question using ONLY the provided context.
If the answer is not in the context, say "I don't have enough information to answer that."
Be accurate, concise, and complete.

Context:
{context}
"""

# Load vectorstore from disk
vectorstore = Chroma(
    persist_directory=DB_NAME,
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever()


def fetch_context(question: str):
    """
    Retrieve top-k relevant chunks from Chroma for a given question.
    """
    
    # Embed question and find closest chunk vectors
    docs = retriever.invoke(question, k=RETRIEVAL_K)
    
    return docs

def rewrite_query(question: str) -> str:
    """
    Using Gemini to rewrite the question into a more specific search query.
    """

    prompt = f"""Rewrite this question into a short, specific search query for a knowledge base.
Focus on key names, products, numbers, and facts. Keep it under 15 words.

Question: {question}
Rewritten query:"""
    
    response = gemini.chat.completions.create(
        model=gemini_model_name,
        messages=[{"role": "user", "content": prompt}]
    )
    rewritten = response.choices[0].message.content.strip()
    
    print(f"Original: {question}")
    print(f"Rewritten: {rewritten}")
    
    return rewritten

def answer_question(question: str):
    """
    Full RAG pipeline: rewrite -> retrieve -> generate answer.
    Returns (answer_string, list_of_retrieved_docs).
    """

    rewritten = rewrite_query(question)

    docs = fetch_context(rewritten)

    context = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )
    
    prompt = SYSTEM_PROMPT.format(context=context) + f"\n\nQuestion: {question}"
    
    # response = mistral.chat.completions.create(
    #     model=mistral_model_name,
    #     messages=[{"role": "user", "content": prompt}]
    # ) 
    response = gemini.chat.completions.create(
        model=gemini_model_name,
        messages=[{"role": "user", "content": prompt}]
    )
    answer = response.choices[0].message.content
    
    return answer, docs

if __name__ == "__main__":
    # Test question
    q = "What products does ShieldAI offer?"
    
    # Run RAG pipeline
    answer, docs = answer_question(q)
    
    # Print results
    print(f"\n{'_'*7}")
    print(f"Q: {q}")
    print(f"\n{'_'*7}")
    print(f"A: {answer}")
    print(f"\nRetrieved {len(docs)} chunks:")
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'unknown')
        preview = doc.page_content[:70].replace('\n', ' ')
        print(f"  {i}. [{source}] {preview}...")
    print(f"{'_'*7}\n")