# 🎓 AI Course Planning Assistant (RAG-based)

This project implements a **Retrieval-Augmented Generation (RAG)** system that helps students determine course eligibility based on prerequisites and academic rules. It leverages Google Gemini 2.5 Flash and a FAISS vector database to evaluate course sequences and trace complex prerequisite paths.

---

## 🚀 Features

- **Semantic Search**: Powered by FAISS and HuggingFace Embeddings (`all-MiniLM-L6-v2`) to locate relevant course descriptions and academic policies.
- **LLM Reasoning**: Uses Google Gemini 2.5 Flash to logically check eligibility and trace multi-hop prerequisite chains.
- **API Resilience**: Integrated retry wrapper (`ask_question_safe`) with exponential backoff to handle rate limits and request quotas gracefully.
- **Dynamic Citations**: Provides references to the source files (e.g., `cs101.txt`) from which the knowledge was retrieved.
- **Two Runtime Modes**: Supports single query interactive mode and a 25-query evaluation suite.

---

## 🧠 How It Works

1. **Document Loading**: Scans the `data/` directory, loading course details and academic policies.
2. **Metadata Injection**: Enriches document tags with their filename `source` and upper-case `course` codes for precise citations.
3. **Text Chunking**: Splits texts with overlapping boundaries (`chunk_size=300`, `chunk_overlap=50`) to keep contextual sentences intact.
4. **Vector Database Store**: Generates semantic embeddings and indexes them using a FAISS vector database.
5. **Contextual Retrieval**: Queries fetch the top 8 most relevant text chunks.
6. **LLM Chain Inference**: Formulates prompts enclosing the context rules and forwards them to Gemini 2.5 Flash using LangChain Expression Language (LCEL).

---

## 📂 Project Structure

```text
ai-course-planner-rag/
├── app.py                  # Main entrypoint containing the RAG logic
├── data/                    # Knowledge base containing course/policy text files
├── requirements.txt         # Project dependencies
├── .env.example             # Template for API credentials
├── .gitignore               # Ignored cache, local indices, and credential files
└── README.md                # Project documentation
```

---

## ⚙️ Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory and add your Google Gemini API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Run the Assistant
```bash
python app.py
```

---

## 💬 Execution Modes

* **Mode 1 (Single Query)**: Allows entering an interactive question (e.g., *"What is required before taking ML401?"*).
* **Mode 2 (Run Evaluation)**: Runs a test suite of 25 standardized queries testing eligibility rules, multi-hop paths, general requirements, and edge cases. Includes standard sleep intervals to respect API rate limits.

---

## 🧪 Technologies

- **Python**
- **LangChain & LCEL**
- **Google Gemini 2.5 Flash (via `langchain-google-genai`)**
- **FAISS (CPU)**
- **Sentence Transformers (HuggingFace Embeddings)**
- **Python Dotenv**

---

## 📚 Data Sources
Academic information is inspired by catalogs from:
* [MIT Catalog](https://catalog.mit.edu/)
* [Stanford Bulletin](https://bulletin.stanford.edu/)
* [CMU Academics](https://www.cmu.edu/academics/)

---

## 👩‍💻 Author
**Mahak Pare**
