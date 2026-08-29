"""
AI Study Assistant - Flask Web Application
Main entry point serving the academic interface, handling document uploads,
generating vector embeddings, and running the 3-Agent CrewAI pipeline.
"""

import os
import json
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from utils.pdf_processor import PDFProcessor, PDFProcessingError
from utils.embeddings import embeddings_manager
from utils.pinecone_manager import pinecone_manager, PineconeConfigurationError
from utils.ollama_client import ollama_client
from crew.crew import StudyAssistantCrew

# Load environment configuration
load_dotenv()

# Initialize Flask App
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "study_assistant_default_secret_2026")

# Configuration Constants
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
METADATA_FILE = os.path.join(UPLOAD_FOLDER, "documents_metadata.json")
ALLOWED_EXTENSIONS = {"pdf"}
MAX_CONTENT_LENGTH = 32 * 1024 * 1024  # 32 MB max file size

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize PDF Processor
pdf_processor = PDFProcessor(chunk_size=700, chunk_overlap=120)


# ==============================================================================
# Helper Functions
# ==============================================================================

def allowed_file(filename: str) -> bool:
    """Checks if the uploaded file has a permitted PDF extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_documents_metadata() -> list:
    """Loads uploaded document registry from persistent JSON file."""
    if not os.path.exists(METADATA_FILE):
        return []
    try:
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_documents_metadata(docs: list):
    """Saves uploaded document registry to JSON file."""
    try:
        with open(METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(docs, f, indent=2)
    except Exception as e:
        print(f"[Storage] Failed to save document metadata: {e}")


# ==============================================================================
# Routes
# ==============================================================================

@app.route("/")
def index():
    """Renders the main Study Assistant interface."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Returns system diagnostic status for Ollama and Pinecone."""
    ollama_status = ollama_client.check_ollama_status()
    pinecone_status = pinecone_manager.check_connection()

    return jsonify({
        "status": "healthy" if (ollama_status.get("running") and pinecone_status.get("connected")) else "degraded",
        "ollama": ollama_status,
        "pinecone": pinecone_status,
        "timestamp": datetime.now().isoformat()
    })


@app.route("/documents", methods=["GET"])
def get_documents():
    """Returns list of all uploaded study materials."""
    docs = load_documents_metadata()
    return jsonify({"success": True, "documents": docs})


@app.route("/upload", methods=["POST"])
def upload_pdf():
    """
    Handles PDF upload, extracts page-indexed text, generates local embeddings,
    and stores them into the Pinecone vector database.
    """
    # 1. Validate file presence
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in the upload request."}), 400

    file = request.files["file"]

    if not file or file.filename.strip() == "":
        return jsonify({"success": False, "error": "No file selected for upload."}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Invalid file type. Only PDF documents (.pdf) are allowed."}), 400

    original_name = file.filename
    safe_name = secure_filename(original_name)
    if not safe_name:
        safe_name = f"document_{int(time.time())}.pdf"

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)

    try:
        # Save file to disk
        file.save(file_path)

        # 2. Extract text and split into chunks with page numbers
        chunks, stats = pdf_processor.process_and_chunk_pdf(file_path, document_name=original_name)

        # 3. Generate dense vector embeddings locally (all-MiniLM-L6-v2)
        chunk_texts = [c["text"] for c in chunks]
        embeddings = embeddings_manager.generate_embeddings(chunk_texts)

        # 4. Upsert vectors and metadata into Pinecone
        upserted_count = pinecone_manager.upsert_document_chunks(chunks, embeddings)

        # 5. Update local documents metadata registry
        docs = load_documents_metadata()
        # Remove previous entry with same name if exists
        docs = [d for d in docs if d.get("document_name") != original_name]

        doc_entry = {
            "document_name": original_name,
            "filename": safe_name,
            "total_pages": stats["total_pages"],
            "total_chunks": len(chunks),
            "file_size": stats["file_size_bytes"],
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        docs.append(doc_entry)
        save_documents_metadata(docs)

        return jsonify({
            "success": True,
            "message": f"Successfully processed '{original_name}': {stats['total_pages']} pages, {len(chunks)} chunks indexed into Pinecone.",
            "document": doc_entry,
            "upserted_vectors": upserted_count
        }), 200

    except PDFProcessingError as pe:
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({"success": False, "error": f"PDF Processing Error: {str(pe)}"}), 400

    except PineconeConfigurationError as pce:
        return jsonify({
            "success": False,
            "error": f"Pinecone Configuration Error: {str(pce)}"
        }), 500

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"An unexpected error occurred during processing: {str(e)}"
        }), 500


@app.route("/documents/<path:doc_name>", methods=["DELETE"])
def delete_document(doc_name: str):
    """Deletes vectors for a specific document from Pinecone and removes local file."""
    try:
        # Delete from Pinecone
        pinecone_manager.delete_document(doc_name)

        # Update metadata registry
        docs = load_documents_metadata()
        target = next((d for d in docs if d.get("document_name") == doc_name), None)
        docs = [d for d in docs if d.get("document_name") != doc_name]
        save_documents_metadata(docs)

        # Delete physical file
        if target and target.get("filename"):
            target_path = os.path.join(app.config["UPLOAD_FOLDER"], target["filename"])
            if os.path.exists(target_path):
                os.remove(target_path)

        return jsonify({"success": True, "message": f"Document '{doc_name}' deleted successfully."})

    except Exception as e:
        return jsonify({"success": False, "error": f"Failed to delete document: {str(e)}"}), 500


@app.route("/ask", methods=["POST"])
def ask_question():
    """
    Executes the 3-Agent CrewAI workflow:
    1. Research Agent searches Pinecone and retrieves relevant chunks.
    2. Analysis Agent drafts a structured answer based on retrieved context.
    3. Review Agent verifies factual support and asserts Answer Rules.
    """
    data = request.get_json() or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"success": False, "error": "Question cannot be empty."}), 400

    # 1. Pre-flight check: Ollama LLM
    ollama_health = ollama_client.check_ollama_status()
    if not ollama_health.get("running"):
        return jsonify({
            "success": False,
            "error": "Ollama local LLM is not running. Please open your PowerShell terminal and start Ollama using 'ollama serve'."
        }), 503

    if not ollama_health.get("model_available"):
        model_name = ollama_health.get("current_model", "llama3.2")
        return jsonify({
            "success": False,
            "error": f"The configured Ollama model '{model_name}' is not pulled yet. Please run 'ollama run {model_name}' in your terminal."
        }), 503

    # 2. Pre-flight check: Pinecone Vector Database
    pinecone_health = pinecone_manager.check_connection()
    if not pinecone_health.get("connected"):
        return jsonify({
            "success": False,
            "error": f"Pinecone connection failed: {pinecone_health.get('message')}. Please check your PINECONE_API_KEY in the .env file."
        }), 503

    try:
        # 3. Instantiate and run CrewAI multi-agent pipeline
        crew_runner = StudyAssistantCrew()
        result = crew_runner.process_question(question)

        return jsonify({
            "success": True,
            "question": result["question"],
            "answer": result["answer"],
            "review_status": result["review_status"],
            "review_summary": result["review_summary"],
            "sources": result["sources"],
            "agent_logs": result["agent_logs"]
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Multi-Agent Execution Error: {str(e)}"
        }), 500


# ==============================================================================
# Error Handlers
# ==============================================================================

@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"success": False, "error": "File size exceeds the 32MB limit."}), 413


@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Requested resource not found."}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "error": "Internal server error occurred."}), 500


# ==============================================================================
# Application Runner
# ==============================================================================

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug_mode = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1", "yes")

    print("\n" + "=" * 65)
    print(" 🚀 AI Study Assistant - Multi-Agent Academic System")
    print(f" 🌐 Web Interface: http://127.0.0.1:{port}")
    print(f" 🤖 Local LLM: {os.getenv('OLLAMA_MODEL', 'llama3.2')} ({os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')})")
    print(f" 🌲 Vector DB: Pinecone (Index: {os.getenv('PINECONE_INDEX_NAME', 'study-assistant')})")
    print("=" * 65 + "\n")

    app.run(host="0.0.0.0", port=port, debug=debug_mode)
