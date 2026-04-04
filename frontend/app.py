from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from langchain_community.embeddings import HuggingFaceEmbeddings
import warnings, re

warnings.filterwarnings("ignore")

# Load embedding model ONCE (fast)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

sentence_model = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# 1. Load PDF
# -----------------------------
def load_pdf(file_path):
    print("📄 Loading PDF...")
    loader = PyPDFLoader("backend/data/sample.pdf")
    return loader.load()


# -----------------------------
# 2. Split text
# -----------------------------
def split_docs_fn(docs):
    print("✂ Splitting text...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    return splitter.split_documents(docs)


# -----------------------------
# 3. Create Vector Store
# -----------------------------
def create_vectorstore(split_docs):
    print("🧠 Creating FREE vectorstore...")

    texts = [doc.page_content for doc in split_docs]

    db = FAISS.from_texts(
        texts=texts,
        embedding=embedding_model,
        metadatas=[doc.metadata for doc in split_docs]
    )
    print("✅ Vector DB Ready!")
    return db


# -----------------------------
# CLEAN QUERY
# -----------------------------
def clean_query(q):
    q = q.lower()
    q = re.sub(r"[^a-zA-Z0-9\s]", "", q)
    return q


# -----------------------------
# 4. ADVANCED SEARCH FUNCTION
# -----------------------------
def ask_question(db, query):
    query = clean_query(query)

    # vector
    query_vec = sentence_model.encode(query)

    # Better search (MMR = removes duplicates)
    docs = db.max_marginal_relevance_search(query, k=5)

    print("\n✨ ---- TOP MATCHES ----")
    if not docs:
        print("❌ No relevant answer found.")
        return

    for d in docs:
        print("\n📌 Result:")
        print(d.page_content[:350])
        print("------------------------")


# -----------------------------
# MAIN
# -----------------------------
file_path = "backend/data/sample.pdf"

docs = load_pdf("backend/data/sample.pdf")
split_docs = split_docs_fn(docs)
db = create_vectorstore(split_docs)

print("\n🤖 Chatbot ready! Type your questions.")

while True:
    q = input("\nAsk a question (or 'exit'): ")

    if q.lower().strip() == "exit":
        print("👋 Exiting chatbot...")
        break

    ask_question(db, q)