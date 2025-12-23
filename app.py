from flask import Flask, render_template, request
import cohere
import sqlite3
import pickle
import numpy as np
import os

# ----------------------------
# 1. Flask App
# ----------------------------
app = Flask(__name__)

# ----------------------------
# 2. Cohere Client
# ----------------------------
co = cohere.Client("gforE6QEmj8o7aoWQkaITwrZUQGqLKfpq44YPN0I")  
def create_database():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT,
            embedding BLOB
        )
    """)
    conn.commit()
    conn.close()

# ----------------------------
# 4. Load Documents from Folder
# ----------------------------
def load_documents_from_folder():
    docs = []
    for file in os.listdir("documents"):
        with open(f"documents/{file}", "r", encoding="utf-8") as f:
            docs.append(f.read())
    return docs

# ----------------------------
# 5. Generate Embeddings
# ----------------------------
def get_embeddings(texts, input_type="search_document"):
    response = co.embed(
        texts=texts,
        model="embed-english-v3.0",
        input_type=input_type
    )
    return response.embeddings

# ----------------------------
# 6. Store Documents & Embeddings
# ----------------------------
def store_documents(docs, embeddings):
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    for doc, emb in zip(docs, embeddings):
        cursor.execute(
            "INSERT INTO documents (content, embedding) VALUES (?, ?)",
            (doc, pickle.dumps(emb))
        )
    conn.commit()
    conn.close()

# ----------------------------
# 7. Load Documents & Embeddings from DB
# ----------------------------
def load_documents_from_db():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute("SELECT content, embedding FROM documents")
    rows = cursor.fetchall()
    conn.close()

    documents = []
    embeddings = []

    for content, emb in rows:
        documents.append(content)
        embeddings.append(pickle.loads(emb))

    return documents, embeddings

# ----------------------------
# 8. Query Embedding
# ----------------------------
def get_query_embedding(query):
    response = co.embed(
        texts=[query],
        model="embed-english-v3.0",
        input_type="search_query"
    )
    return response.embeddings[0]

# ----------------------------
# 9. Cosine Similarity
# ----------------------------
def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# ----------------------------
# 10. Semantic Search
# ----------------------------
def semantic_search(query, top_k=3):
    query_emb = get_query_embedding(query)
    documents, doc_embeddings = load_documents_from_db()
    scores = []
    for doc, emb in zip(documents, doc_embeddings):
        score = cosine_similarity(query_emb, emb)
        scores.append((score, doc))
    scores.sort(reverse=True, key=lambda x: x[0])
    return scores[:top_k]

# ----------------------------
# 11. Flask Routes
# ----------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    results = None
    if request.method == "POST":
        query = request.form["query"]
        results = semantic_search(query)
    return render_template("index.html", results=results)

# ----------------------------
# 12. Main Execution
# ----------------------------
if __name__ == "__main__":
    create_database()
    
    # Check if DB is empty, if yes, load documents from folder
    docs, _ = load_documents_from_db()
    if not docs:
        folder_docs = load_documents_from_folder()
        embeddings = get_embeddings(folder_docs)
        store_documents(folder_docs, embeddings)
        print("✅ Documents loaded and stored with embeddings.")

    app.run(debug=True)
