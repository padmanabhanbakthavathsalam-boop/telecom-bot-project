import os
import sqlite3
import lancedb
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import LanceDB

os.environ["LANGCHAIN_TRACING_V2"] = "false"

# -----------------------------
# CONFIG
# -----------------------------
PDF_FILES = {
    "company": "company_policies.pdf",
    "recipes": "receipes.pdf",
    "faq": "tech_fags.pdf"
}

DB_PATH = "documents.db"
LANCEDB_PATH = "./lancedb"

# -----------------------------
# STEP 1: LOAD DOCUMENTS
# -----------------------------
def load_documents():
    print("🔄 Loading documents...")

    docs = []
    for category, file in PDF_FILES.items():
        print(f"   → Loading {file} ({category})")

        loader = PyPDFLoader(file)
        documents = loader.load()

        for doc in documents:
            doc.metadata["category"] = category

        docs.extend(documents)

    print(f"✅ Loaded {len(docs)} documents\n")
    return docs


# -----------------------------
# STEP 2: CHUNKING
# -----------------------------
def split_documents(documents):
    print("🔄 Splitting documents into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    print(f"✅ Created {len(chunks)} chunks\n")
    return chunks


# -----------------------------
# STEP 3: STORE IN SQLITE
# -----------------------------
def store_sqlite(documents):
    print("🔄 Storing documents in SQLite...")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            content TEXT
        )
    """)

    for doc in documents:
        cursor.execute(
            "INSERT INTO documents (category, content) VALUES (?, ?)",
            (doc.metadata.get("category"), doc.page_content)
        )

    conn.commit()
    conn.close()

    print("✅ Stored in SQLite\n")


# -----------------------------
# STEP 4: EMBEDDINGS
# -----------------------------
print("🔄 Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("✅ Embedding model loaded\n")


# -----------------------------
# STEP 5: STORE IN LANCEDB
# -----------------------------
def store_lancedb(chunks):
    print("🔄 Storing chunks in LanceDB...")

    db = lancedb.connect(LANCEDB_PATH)

    vectorstore = LanceDB.from_documents(
        chunks,
        embeddings,
        connection=db,
        table_name="rag_table"
    )

    print("✅ Stored in LanceDB\n")
    return vectorstore


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    print("🚀 Starting RAG Pipeline...\n")

    start_time = time.time()

    docs = load_documents()
    chunks = split_documents(docs)
    store_sqlite(docs)
    vectorstore = store_lancedb(chunks)

    end_time = time.time()

    print("🎉 Pipeline Completed Successfully!")
    print(f"⏱ Total Time: {round(end_time - start_time, 2)} seconds\n")

    print("📊 Summary:")
    print(f"   → Documents Loaded: {len(docs)}")
    print(f"   → Chunks Created: {len(chunks)}")
    print("   → Stored in SQLite + LanceDB")

    print("\n✅ Program finished. Exiting...")


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    main()