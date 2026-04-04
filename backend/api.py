from flask import Flask, request, jsonify
from rag_engine import MedicalRAG

app = Flask(__name__)
rag = MedicalRAG()

@app.route("/load_pdfs", methods=["POST"])
def load_pdfs():
    folder = request.json["folder"]
    docs = rag.load_multiple_pdfs(folder)
    chunks = rag.split_docs(docs)
    rag.create_vectorstore(chunks)
    return {"message": "PDFs Loaded Successfully!"}

@app.route("/ask", methods=["POST"])
def ask():
    query = request.json["query"]
    answer = rag.answer(query)
    return {"answer": answer}

app.run(port=5000)