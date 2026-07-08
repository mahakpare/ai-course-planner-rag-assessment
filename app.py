import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Step 1: Load documents
def load_and_process_documents(data_folder="data"):
    print("Loading documents...")
    documents = []
    
    if not os.path.exists(data_folder):
        print(f"Error: Data folder '{data_folder}' not found.")
        return []

    for file in os.listdir(data_folder):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(data_folder, file))
            # Load and tag with course name based on filename if possible
            docs = loader.load()
            for doc in docs:
                # E.g., 'cs101.txt' -> 'CS101'
                course_code = file.replace(".txt", "").upper()
                doc.metadata["course"] = course_code
                doc.metadata["source"] = file
            documents.extend(docs)
            
    # Step 2: Split into chunks
    text_splitter = CharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    
    print(f"Total documents loaded: {len(documents)}")
    print(f"Total chunks created: {len(chunks)}")
    return chunks

# Step 3: Setup Vector Store
def setup_vectorstore(chunks):
    print("Creating vector database...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("Vector database created successfully!\n")
    return vectorstore

# Step 4: Setup RAG Pipeline
def setup_rag_pipeline(vectorstore):
    # Initialize the LLM
    if "GOOGLE_API_KEY" not in os.environ:
        print("WARNING: GOOGLE_API_KEY environment variable not found.")
        print("Please create a .env file and add your key: GOOGLE_API_KEY=your_key_here")
        return None

    # Using Gemini 2.5 Flash - confirmed available on free tier
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.2)

    # Create the prompt template
    system_prompt = (
        "You are an academic advising assistant helping students plan their courses. "
        "Use ONLY the provided context documents to answer questions. "
        "Each document has a 'Prerequisites:' section listing required courses. "
        "\n\nRules:"
        "\n- To check eligibility: find the target course's Prerequisites section and compare with what the student has completed."
        "\n- For multi-hop questions (e.g. 'full path' or 'can I reach'), trace the prerequisite chain across multiple documents."
        "\n- For 'what is required before X': list all courses in the Prerequisites section of course X."
        "\n- If the context does not contain the answer, say exactly: I don't know."
        "\n- Never invent prerequisites. Only state what is explicitly written in the documents."
        "\n\nContext Documents:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])

    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Build the RAG chain manually using LCEL (works with all LangChain versions)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever

# Step 5: Query Function
def ask_question(rag_chain_tuple, query):
    if rag_chain_tuple is None:
        return "RAG Chain is not initialized. Please check your API key."

    rag_chain, retriever = rag_chain_tuple

    print("\nThinking... (querying Gemini)")
    answer = rag_chain.invoke(query)

    # Retrieve source docs separately for citations
    source_docs = retriever.invoke(query)
    sources = set()
    for doc in source_docs:
        if "source" in doc.metadata:
            sources.add(doc.metadata["source"])

    citations_text = ", ".join(sources) if sources else "None"

    return f"""
Answer:
{answer}

Sources:
{citations_text}
"""

def ask_question_safe(rag_chain_tuple, query, retries=3):
    """Wrapper around ask_question with retry logic for rate limit errors."""
    for attempt in range(retries):
        try:
            return ask_question(rag_chain_tuple, query)
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower() or "rate" in err.lower() or "expired" in err.lower():
                wait = (attempt + 1) * 10  # 10s, 20s, 30s
                print(f"  [Rate limit hit. Waiting {wait}s before retry {attempt+1}/{retries}...]")
                time.sleep(wait)
            else:
                return f"""
Answer:
Error: {e}

Sources:
None
"""
    return """
Answer:
Failed after multiple retries (rate limit). Try again later.

Sources:
None
"""

def run_evaluation(rag_chain_tuple):
    test_queries = [
        "Can I take CS301 if I completed CS101?",
        "Can I take CS201 after CS101?",
        "Can I take CS401 if I completed CS301 and MATH201?",
        "Can I take ML301 if I completed CS401?",
        "Can I take AI201 if I completed AI101?",
        "Can I take CS404 after CS201?",
        "Can I take DB401 after CS301?",
        "Can I take ML401 after ML301?",
        "Can I take CS405 after CS201?",
        "Can I take AI101 without CS101?",

        "What do I need before taking ML401?",
        "Can I reach ML401 starting from CS101?",
        "What is the full path to take ML301?",
        "What courses are required before CS401?",
        "Can I take ML401 after CS301?",

        "What are requirements for Advanced Computer Science program?",
        "Do I need ML301 for graduation?",
        "What courses are required in the program?",
        "What is minimum GPA requirement?",
        "How many credits are required for degree?",

        "Who teaches CS301?",
        "What is the timing of ML301 classes?",
        "Can professor override prerequisites?",
        "Is CS301 available in summer?",
        "What is the fee for CS401?"
    ]

    print("\n===== EVALUATION RESULTS =====\n")
    print("Note: A 3-second delay is added between queries to respect API rate limits.\n")

    for i, q in enumerate(test_queries):
        print(f"\nQuery {i+1}/{len(test_queries)}: {q}")
        result = ask_question_safe(rag_chain_tuple, q)
        print(result)
        print("-" * 50)
        if i < len(test_queries) - 1:  # No delay after the last query
            time.sleep(5)

if __name__ == "__main__":
    chunks = load_and_process_documents()
    if chunks:
        vectorstore = setup_vectorstore(chunks)
        rag_chain_tuple = setup_rag_pipeline(vectorstore)

        if rag_chain_tuple:
            mode = input("Enter mode (1 = single query, 2 = evaluation): ")

            if mode == "1":
                query = input("Enter your question: ")
                answer = ask_question(rag_chain_tuple, query)
                print("\nFinal Answer:\n", answer)

            elif mode == "2":
                run_evaluation(rag_chain_tuple)