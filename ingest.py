import os
import json
import glob
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from config import embeddings, CHROMA_PATH, COLLECTION_NAME

DATA_DIR = "data"

def ingest_documents():
    """Reads documents from the data directory, chunks them, and loads into ChromaDB."""
    print(f"Loading documents from {DATA_DIR}...")
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created {DATA_DIR} directory. Please add .txt or .pdf files and run again.")
        return

    TRACKER_FILE = os.path.join(DATA_DIR, ".processed_files.json")
    if os.path.exists(TRACKER_FILE):
        with open(TRACKER_FILE, "r") as f:
            processed_files = json.load(f)
    else:
        processed_files = {}

    pdf_files = glob.glob(os.path.join(DATA_DIR, "**/*.pdf"), recursive=True)
    txt_files = glob.glob(os.path.join(DATA_DIR, "**/*.txt"), recursive=True)
    all_files = pdf_files + txt_files
    
    docs = []
    new_processed_files = processed_files.copy()
    
    for file_path in all_files:
        mtime = os.path.getmtime(file_path)
        # check if file is new or modified
        if file_path not in processed_files or processed_files[file_path] < mtime:
            print(f"Processing new/modified file: {file_path}")
            if file_path.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            else:
                loader = TextLoader(file_path, encoding='utf-8')
            
            try:
                docs.extend(loader.load())
                new_processed_files[file_path] = mtime
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

    if not docs:
        print("No new documents to ingest. Everything is up to date.")
        return

    print(f"Loaded {len(docs)} new documents. Chunking...")

    #  split the documents
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True
    )
    doc_splits = text_splitter.split_documents(docs)
    
    print(f"Created {len(doc_splits)} document chunks. Storing in ChromaDB vectordb at {CHROMA_PATH}...")

    # load into Chroma
    vectorstore = Chroma.from_documents(
        documents=doc_splits,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
    )
    
    # Save updated tracker
    with open(TRACKER_FILE, "w") as f:
        json.dump(new_processed_files, f)
        
    print("Ingestion and split completed!")

if __name__ == "__main__":
    ingest_documents()

