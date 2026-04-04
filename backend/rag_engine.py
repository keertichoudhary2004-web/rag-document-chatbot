from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer

class MedicalRAG:
    def __init__(self):
        self.embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_db = None

    def load_multiple_pdfs(self, folder):
        from os import listdir, path
        all_docs = []
        for file in listdir(folder):
            if file.endswith(".pdf"):
                loader = PyPDFLoader(path.join(folder, file))
                all_docs.extend(loader.load())
        return all_docs

    def split_docs(self, docs):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        return splitter.split_documents(docs)

    def create_vectorstore(self, chunks):
        texts = [c.page_content for c in chunks]
        metadatas = [c.metadata for c in chunks]
        self.vector_db = FAISS.from_texts(texts, embedding=self.embedder, metadatas=metadatas)

    def answer(self, query):
        if not self.vector_db:
            return "Vector DB missing. Load PDFs first."
        model = SentenceTransformer("all-MiniLM-L6-v2")
        query_vec = model.encode(query)
        docs = self.vector_db.similarity_search_by_vector(query_vec, k=4)
        answer = "\n\n".join([f"📌 Evidence:\n{d.page_content[:400]}" for d in docs])
        return f"### ✅ Best Medical Suggestion (Safe)\n**Q:** {query}\n\n{answer}\n\n⚠️ Always consult a doctor for final diagnosis."