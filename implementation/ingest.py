import os
import glob
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv


load_dotenv(override=True)

DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / "knowledge-base")

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")

def fetch_documents():
    """Load all markdown documents from knowledge-base folder."""

    documents = []
    
# Walk through all folders
    for folder in glob.glob(os.path.join(KNOWLEDGE_BASE, "*")):
        doc_type = os.path.basename(folder)  # "company", "products", or "contracts"
        
        # Find all .md files in this folder and its subfolders
        for file in glob.glob(os.path.join(folder, "**/*.md"), recursive=True):
            loader = TextLoader(file, encoding="utf-8")
            docs = loader.load()
            
            # Tag each document with metadata
            for doc in docs:
                doc.metadata["doc_type"] = doc_type
                doc.metadata["source"] = file
                documents.append(doc)
    
    return documents

def create_chunks(documents):
    """Split documents into overlapping chunks."""

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # Each chunk ~500 characters
        chunk_overlap=100,   # 100 chars overlap between chunks
        length_function=len, # Count characters instead of tokens using tokenizer (simpler)
        separators=["\n\n", "\n", ". ", " ", ""]  # Split at paragraph -> line -> sentence -> word
    )

    # Splitting each docuemnt into chunks keeping original metadata
    chunks = text_splitter.split_documents(documents) 
    return chunks

def create_embeddings(chunks):
    """Store chunks in Chroma with BGE embeddings."""

    # Delete old DB if it exists to fresh start each time
    if os.path.exists(DB_NAME):
        Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()   

    # Create vectorstore from chunks
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_NAME
    )
    
    collection = vectorstore._collection

    count = collection.count()
    sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]

    print(f"Stored {count} vectors with {len(sample_embedding)} dimensions")
    
    return vectorstore

if __name__ == "__main__":
    # Step 1: Load all .md files
    docs = fetch_documents()
    print(f"Loaded {len(docs)} documents")
    
    # Step 2: Split into chunks
    chunks = create_chunks(docs)
    print(f"Created {len(chunks)} chunks")
    
    # Step 3: Store as vectors
    create_embeddings(chunks)
    print("Ingestion complete!")