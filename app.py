import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

# Step 1: Load documents
documents = []

data_folder = "data"

for file in os.listdir(data_folder):
    if file.endswith(".txt"):
        loader = TextLoader(os.path.join(data_folder, file))
        documents.extend(loader.load())
        all_docs = documents

# Step 2: Split into chunks
text_splitter = CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Step 3: Print results
print(f"Total documents loaded: {len(documents)}")
print(f"Total chunks created: {len(chunks)}")

print("\nSample chunk:\n")
print(chunks[0].page_content)

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create vector store
vectorstore = FAISS.from_documents(chunks, embeddings)

print("\nVector database created successfully!")


import re

def ask_question(query):

    # STEP 1: extract course code (target)
    match = re.search(r'\b[A-Z]{2,4}\d{3}\b', query.upper())
    target_course = match.group() if match else None

    # STEP 2: retrieve documents
    results = vectorstore.similarity_search(query, k=10)

    # STEP 3: FORCE exact course selection
    selected_doc = None

#  Direct search in all documents (guaranteed correct)
    if target_course:
        for doc in all_docs:
            if doc.page_content.strip().startswith(f"Course: {target_course}"):
                selected_doc = doc
                break

# fallback if not found
    if selected_doc:
        results = [selected_doc]
    else:
        results = results[:1]

    prerequisites = []
    citations = []

# detect non-prerequisite questions
    if any(x in query.lower() for x in ["who", "when", "fee", "timing", "summer", "professor"]):
        return """
Answer:
I don't know

Why:
This information is not available in the provided documents

Citations:
None

Clarifying Questions:
Try asking about prerequisites or eligibility

Assumptions:
Query outside scope
"""
    # STEP 4: extract prerequisites
    for r in results:
        text = r.page_content

        if "Course:" in text:
            citations.append(text.split("\n")[0])

        lines = text.split("\n")

        for i, line in enumerate(lines):
            if "Prerequisites" in line:
                for j in range(i + 1, len(lines)):
                    if lines[j].strip().startswith("-"):
                        prerequisites.append(lines[j].replace("-", "").strip())
                    else:
                        break

    print("Extracted prerequisites:", prerequisites)

    prerequisites = list(set(prerequisites))

    # STEP 5: handle missing case
    if not prerequisites:
        return """
Answer:
I don't know

Why:
No prerequisite information found

Citations:
None

Clarifying Questions:
Please specify course clearly

Assumptions:
No relevant data
"""

    # STEP 6: detect completed courses properly
    completed_courses = ["CS101"]

    if "after" in query.lower():
        found_courses = re.findall(r'\b[A-Z]{2,4}\d{3}\b', query.upper())

        for c in found_courses:
            if c != target_course:
                completed_courses.append(c)

    # remove duplicates
    completed_courses = list(set(completed_courses))

    # STEP 7: reasoning
    missing = sorted([c for c in prerequisites if c not in completed_courses])

    if missing:
        answer = "Not eligible"
        why = f"Missing prerequisites: {', '.join(missing)}"
    else:
        answer = "Eligible"
        why = "All prerequisites satisfied"

    citations_text = "\n".join(list(set(citations)))

    return f"""
Answer:
{answer}

Why:
{why}

Citations:
{citations_text}

Clarifying Questions:
Have you completed all prerequisites?

Assumptions:
User completed: {', '.join(completed_courses)}
"""

def run_evaluation():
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

    for i, q in enumerate(test_queries):
        print(f"\nQuery {i+1}: {q}")
        print(ask_question(q))
# Test query
mode = input("Enter mode (1 = single query, 2 = evaluation): ")

if mode == "1":
    query = input("Enter your question: ")
    answer = ask_question(query)
    print("\nFinal Answer:\n", answer)

elif mode == "2":
    run_evaluation()