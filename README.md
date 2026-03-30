# 🎓 AI Course Planning Assistant (RAG-based)

This project implements a **Retrieval-Augmented Generation (RAG)** system that helps students determine course eligibility based on prerequisites and academic rules.

---

## 🚀 Features

- Semantic search using FAISS  
- Course prerequisite reasoning  
- Structured outputs with citations  
- Interactive + evaluation mode  

---

## 🧠 How It Works

1. Load course documents  
2. Split into chunks  
3. Generate embeddings  
4. Store in FAISS  
5. Retrieve relevant documents  
6. Extract prerequisites and evaluate eligibility  

---

## 📂 Project Structure

ai-course-planner-rag/
├── app.py
├── data/
├── requirements.txt
└── README.md

---
## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## ▶️ Run

```bash
python app.py
```

💬 Modes
Mode 1 → Single query
Mode 2 → Run evaluation (25 queries)

📊 Evaluation
25 queries tested
Covers prerequisite, multi-hop, program, and edge cases

🧪 Technologies
Python
LangChain
FAISS
Sentence Transformers

📚 Sources

MIT Catalog – https://catalog.mit.edu/

Stanford Bulletin – https://bulletin.stanford.edu/

CMU Academics – https://www.cmu.edu/academics/

👩‍💻 Author

Mahak Pare
