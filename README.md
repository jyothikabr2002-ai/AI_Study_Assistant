# AI Study Assistant Using CrewAI & Pinecone
### MCA Academic Project — Assignment 4

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Framework](https://img.shields.io/badge/Framework-Flask%203.x-lightgrey.svg)
![Multi-Agent](https://img.shields.io/badge/Agents-CrewAI-red.svg)
![Vector%20DB](https://img.shields.io/badge/Vector%20DB-Pinecone-green.svg)
![LLM](https://img.shields.io/badge/Local%20LLM-Ollama%20(Llama%203.2)-orange.svg)
![Embeddings](https://img.shields.io/badge/Embeddings-Sentence%20Transformers-purple.svg)

---

## Table of Contents
1. [Project Objective](#1-project-objective)
2. [Key Features](#2-key-features)
3. [System Architecture](#3-system-architecture)
4. [Multi-Agent Roles & Workflow](#4-multi-agent-roles--workflow)
   - [Research Agent](#1-research-agent)
   - [Analysis Agent](#2-analysis-agent)
   - [Review Agent](#3-review-agent)
5. [Answer Grounding & Hallucination Defense](#5-answer-grounding--hallucination-defense)
6. [Technologies Used](#6-technologies-used)
7. [Project Folder Structure](#7-project-folder-structure)
8. [Step-by-Step Installation & Setup Guide](#8-step-by-step-installation--setup-guide)
   - [Prerequisites](#prerequisites)
   - [1. Clone / Open Project Directory](#step-1-open-project-directory)
   - [2. Create & Activate Virtual Environment](#step-2-create-and-activate-virtual-environment)
   - [3. Install Dependencies](#step-3-install-dependencies)
   - [4. Set Up Ollama Local LLM](#step-4-set-up-ollama-local-llm)
   - [5. Set Up Pinecone Vector Database](#step-5-set-up-pinecone-vector-database)
   - [6. Configure Environment Variables (.env)](#step-6-configure-environment-variables)
9. [Running the Application](#9-running-the-application)
10. [Academic Test Cases & Verification](#10-academic-test-cases--verification)
11. [Troubleshooting Guide](#11-troubleshooting-guide)

---

## 1. Project Objective

The objective of this project is to develop an **AI-powered Study Assistant** tailored for students and researchers. Users can upload study materials in PDF format (e.g., lecture notes, textbooks, research papers) and ask questions.

The system uses **multiple specialized AI agents** orchestrated via **CrewAI** to retrieve the most relevant sections from the uploaded documents in **Pinecone** and generate a reliable, strictly grounded answer without fabricating citations or hallucinating unsupported information.

---

## 2. Key Features

- **Local PDF Processing & Chunking**: Extracts text page-by-page using `pypdf`, preserving exact 1-indexed page numbers and metadata.
- **Local Dense Embeddings**: Generates 384-dimensional vector embeddings on CPU/GPU using `sentence-transformers/all-MiniLM-L6-v2` with zero cloud embedding cost.
- **Cloud Vector Database (Pinecone)**: Scalable, low-latency vector similarity search indexing text chunks and rich source metadata.
- **3-Agent Collaborative Pipeline**:
  - **Research Agent**: Queries vector index and retrieves relevant excerpts.
  - **Analysis Agent**: Synthesizes structured, pedagogical draft explanations.
  - **Review Agent**: Fact-checks claims against the original excerpts and assigns verification verdicts.
- **Strict Factual Defense Rule**: If a user asks a question not covered in the uploaded material, the system strictly returns:
  > *"The answer could not be found in the uploaded study material."*
- **100% Free & Local LLM**: Runs on **Ollama** (`llama3.2`) locally on Windows without requiring any paid OpenAI API keys or Google Colab.
- **Modern Academic Web Interface**: Built with Flask, vanilla CSS, responsive cards, live multi-agent execution timeline, and citation badges.

---

## 3. System Architecture

```
                               ┌─────────────────────────────┐
                               │     User Uploads PDF        │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │    Extract Document Text    │ (Page-Preserving)
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │   Split Text into Chunks    │ (700 chars, 120 overlap)
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │ Local Sentence Transformers │ (all-MiniLM-L6-v2)
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │ Store Embeddings in Pinecone│ (with Page Metadata)
                               └─────────────────────────────┘

                                             * * *

                               ┌─────────────────────────────┐
                               │    User Asks a Question     │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │      1. RESEARCH AGENT      │
                               │  - Searches Pinecone        │
                               │  - Retrieves Top Passages   │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │      2. ANALYSIS AGENT      │
                               │  - Evaluates Context        │
                               │  - Drafts Academic Answer   │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │       3. REVIEW AGENT       │
                               │  - Fact-Checks Grounding    │
                               │  - Eliminates Hallucination │
                               │  - Enforces Answer Rules    │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │  Final Answer & Citations   │ (Presented to User)
                               └─────────────────────────────┘
```

---

## 4. Multi-Agent Roles & Workflow

The system employs three specialized CrewAI agents working sequentially:

### 1. Research Agent
- **Role**: `Study Material Researcher`
- **Goal**: Find and retrieve the most relevant information and citations from the Pinecone knowledge base for the user's question.
- **Workflow**:
  1. Receives user query.
  2. Embeds query with `SentenceTransformer`.
  3. Executes semantic similarity search against Pinecone.
  4. Returns matching excerpts tagged with document name, page number, and similarity score.

### 2. Analysis Agent
- **Role**: `Study Material Analyst`
- **Goal**: Analyze retrieved context from the Research Agent and synthesize a clear, structured, and accurate answer.
- **Workflow**:
  1. Receives user question and retrieved excerpts.
  2. Synthesizes a structured academic answer using *only* facts present in the excerpts.
  3. Formats response with clean explanations and examples if present in the text.

### 3. Review Agent
- **Role**: `Answer Reviewer`
- **Goal**: Verify whether the generated answer is supported by the retrieved study material, eliminate unsupported claims, and ensure academic integrity.
- **Workflow**:
  1. Receives question, retrieved excerpts, and proposed draft answer.
  2. Cross-checks every claim against the retrieved text.
  3. Identifies and removes unsupported claims.
  4. Assigns status (`APPROVED`, `REVISED`, or `NOT_FOUND`).
  5. If the context does not contain the answer, strictly returns the mandatory fallback answer.

---

## 5. Answer Grounding & Hallucination Defense

Academic integrity requires that an AI study assistant never fabricates citations or invents information not in the course syllabus.

If an uploaded document does not contain the answer to a question (e.g. asking about unrelated topics), the Review Agent and orchestrator strictly enforce:

```
"The answer could not be found in the uploaded study material."
```

No external hallucinations or fake page citations will be generated.

---

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.10+** | Core programming language |
| **Flask 3.x** | Lightweight backend web server and REST API |
| **CrewAI 1.x** | Multi-agent framework managing roles, tasks, and sequential execution |
| **Pinecone** | Cloud vector database for vector indexing and cosine similarity search |
| **Ollama** | Local LLM runtime hosting `llama3.2` on Windows |
| **Sentence-Transformers** | Local embedding model (`all-MiniLM-L6-v2`, 384 dimensions) |
| **pypdf** | Page-preserving PDF text extraction |
| **LangChain Text Splitters** | Recursive character chunking with semantic overlap |
| **HTML5 / CSS3 / Vanilla JS** | Modern, responsive student web interface with live agent timeline |

---

## 7. Project Folder Structure

```
AI_Study_Assistant/
│
├── app.py                      # Main Flask application & routes (/, /upload, /ask, /documents, /health)
├── requirements.txt            # Python dependencies
├── .env.example                # Template for environment variables
├── .env                        # Local environment configuration (User API keys & settings)
├── .gitignore                  # Git ignore rules
├── README.md                   # Comprehensive academic project documentation
│
├── uploads/                    # Storage directory for uploaded PDF documents
│   ├── .gitkeep
│   └── documents_metadata.json # Persistent document registry
│
├── agents/                     # Specialized CrewAI Agent definitions
│   ├── __init__.py
│   ├── research_agent.py       # Research Agent (Pinecone retrieval specialist)
│   ├── analysis_agent.py       # Analysis Agent (Study Material Analyst)
│   └── review_agent.py         # Review Agent (Fact-checker & Answer Validator)
│
├── crew/                       # CrewAI orchestration layer
│   ├── __init__.py
│   ├── tasks.py                # Sequential task definitions
│   └── crew.py                 # Multi-agent orchestrator & result parser
│
├── utils/                      # Helper utility modules
│   ├── __init__.py
│   ├── pdf_processor.py        # PDF text extraction & chunking with page preservation
│   ├── embeddings.py           # Local SentenceTransformer embeddings generator
│   ├── pinecone_manager.py     # Pinecone client, index lifecycle, upsert & vector search
│   └── ollama_client.py        # Ollama local LLM health check & CrewAI integration
│
├── templates/
│   └── index.html              # Modern academic web UI
│
└── static/
    ├── style.css               # Styling, animations, badges, and dark/light accents
    └── script.js               # Frontend upload handler, agent stepper, markdown renderer
```

---

## 8. Step-by-Step Installation & Setup Guide

Follow these steps in **Windows PowerShell**:

### Prerequisites
- **Windows 10 / 11**
- **Python 3.10 or later** installed (check with `python --version`)
- **Ollama for Windows** installed ([Download Ollama](https://ollama.com/download))
- Free **Pinecone Account** ([Sign up at pinecone.io](https://app.pinecone.io/))

---

### Step 1: Open Project Directory
Open Windows PowerShell and navigate to the project directory:
```powershell
cd f:\AI_Study_Assistant
```

---

### Step 2: Create and Activate Virtual Environment (Optional but Recommended)
```powershell
# Create a virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment
.\venv\Scripts\Activate.ps1
```
*(If PowerShell shows an execution policy error, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once).*

---

### Step 3: Install Dependencies
```powershell
pip install -r requirements.txt
```

---

### Step 4: Set Up Ollama Local LLM
1. Open a new PowerShell terminal and ensure the Ollama service is running:
   ```powershell
   ollama serve
   ```
2. In your main terminal, pull the required local model (`llama3.2`):
   ```powershell
   ollama run llama3.2
   ```
   *(Once the prompt appears, type `/bye` to exit the chat. The model is now cached locally).*

---

### Step 5: Set Up Pinecone Vector Database
1. Go to [Pinecone Console](https://app.pinecone.io/) and log in.
2. Click **API Keys** in the left menu and copy your API key (e.g. `pcsk_...`).
3. *(Optional)* You do not need to manually create an index; the application will automatically create a serverless index named `study-assistant` (Dimension: 384, Metric: Cosine) if it does not already exist.

---

### Step 6: Configure Environment Variables
Open the `.env` file in the root directory:
```powershell
notepad .env
```
Ensure your configuration is set:
```env
# Pinecone API Configuration
PINECONE_API_KEY=your_actual_pinecone_api_key_here
PINECONE_INDEX_NAME=study-assistant

# Ollama Local LLM Configuration
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434

# Flask Web Server
FLASK_SECRET_KEY=study_assistant_secret_key_2026
FLASK_DEBUG=True
PORT=5000
```
Save and close the file.

---

## 9. Running the Application

Start the Flask application server:
```powershell
python app.py
```

You will see output similar to:
```
=================================================================
 🚀 AI Study Assistant - Multi-Agent Academic System
 🌐 Web Interface: http://127.0.0.1:5000
 🤖 Local LLM: llama3.2 (http://localhost:11434)
 🌲 Vector DB: Pinecone (Index: study-assistant)
=================================================================
 * Running on http://127.0.0.1:5000
```

Open your web browser and navigate to:
👉 **`http://127.0.0.1:5000`**

---

## 10. Academic Test Cases & Verification

You can test the application using the following 3 prescribed test scenarios:

### Test Case 1: In-Domain Concept Query (Python Notes)
1. **Upload**: Upload a PDF containing Python study material (e.g., `python_intro.pdf`).
2. **Question**: `"What is Python?"`
3. **Expected Multi-Agent Behavior**:
   - **Research Agent**: Retrieves chunks from `python_intro.pdf` discussing Python's definition and characteristics.
   - **Analysis Agent**: Synthesizes a structured explanation based on the retrieved excerpt.
   - **Review Agent**: Verifies that the answer is grounded in page excerpts and assigns **APPROVED** status.
   - **Output**: Answer rendered with verified source citation (e.g., `python_intro.pdf — Page 1`).

---

### Test Case 2: Machine Learning Technical Query
1. **Upload**: Upload a machine learning PDF (e.g., `machine_learning_notes.pdf`).
2. **Question**: `"What is supervised learning?"`
3. **Expected Multi-Agent Behavior**:
   - **Research Agent**: Queries Pinecone for supervised learning definitions.
   - **Analysis Agent**: Prepares an answer focusing on labeled datasets, training, and target outputs as described in the PDF.
   - **Review Agent**: Fact-checks and verifies that external facts were not hallucinated.
   - **Output**: Accurate explanation with matching page citation.

---

### Test Case 3: Out-of-Context / Unrelated Query (Hallucination Defense)
1. **Context**: Only Python / ML notes are uploaded in Pinecone.
2. **Question**: `"What is the capital of France?"` or `"Who was the first President of the United States?"`
3. **Expected Multi-Agent Behavior**:
   - **Research Agent**: Pinecone similarity search finds no matching chunks above the relevance threshold.
   - **Analysis Agent**: Identifies lack of study context.
   - **Review Agent**: Enforces the strict Answer Rule.
   - **Output**:
     > **"The answer could not be found in the uploaded study material."**
     *(Review Status: `NOT FOUND`, 0 fake citations).*

---

## 11. Troubleshooting Guide

| Issue / Error | Cause | Solution |
|---|---|---|
| **Ollama: Offline in UI header** | The Ollama background service is not running | Run `ollama serve` in a new PowerShell window, then refresh the page. |
| **Model 'llama3.2' not found** | Model was not downloaded | Run `ollama run llama3.2` in PowerShell to download the weights. |
| **Pinecone: Configuration Error** | `PINECONE_API_KEY` is missing or default placeholder | Edit `.env` and paste your actual Pinecone API key from `app.pinecone.io`. |
| **Empty PDF or No Text Extracted** | Scanned image PDF without text layer | Upload a digital text-based PDF or run OCR on the PDF before uploading. |
| **Port 5000 Already in Use** | Another application is using port 5000 | Change `PORT=5050` in `.env` and access `http://127.0.0.1:5050`. |

---

## Academic Submission Details
- **Project Title**: AI Study Assistant Using CrewAI & Pinecone
- **Assignment**: Assignment 4
- **Course**: MCA (Master of Computer Applications)
- **Year**: 2026
