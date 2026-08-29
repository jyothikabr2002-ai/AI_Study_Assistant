"""
Test Suite for AI Study Assistant
Validates components: PDF processing, embeddings, Ollama integration,
multi-agent tasks, and Flask endpoints.
"""

import os
import unittest
import numpy as np
from pypdf import PdfReader

from utils.pdf_processor import PDFProcessor, PDFProcessingError
from utils.embeddings import embeddings_manager
from utils.ollama_client import ollama_client
from utils.pinecone_manager import PineconeManager
from agents.research_agent import create_research_agent
from agents.analysis_agent import create_analysis_agent
from agents.review_agent import create_review_agent
from crew.tasks import create_research_task, create_analysis_task, create_review_task
from crew.crew import StudyAssistantCrew
from app import app


class TestAIStudyAssistant(unittest.TestCase):
    """Unit tests for AI Study Assistant."""

    @classmethod
    def setUpClass(cls):
        cls.pdf_processor = PDFProcessor(chunk_size=500, chunk_overlap=80)
        cls.sample_pdf = os.path.join(os.path.dirname(__file__), "uploads", "sample_study_material.pdf")
        cls.client = app.test_client()

    def test_01_pdf_processing_and_pages(self):
        """Verify PDF text extraction preserves pages and chunks properly."""
        self.assertTrue(os.path.exists(self.sample_pdf), "Sample PDF should exist.")
        chunks, stats = self.pdf_processor.process_and_chunk_pdf(self.sample_pdf)
        
        self.assertGreaterEqual(stats["total_pages"], 2)
        self.assertGreaterEqual(len(chunks), 2)
        
        # Check first chunk metadata
        p1_chunk = next(c for c in chunks if c["metadata"]["page_number"] == 1)
        self.assertIn("Python", p1_chunk["text"])
        self.assertEqual(p1_chunk["metadata"]["document_name"], "sample_study_material.pdf")
        
        # Check second chunk metadata
        p2_chunk = next(c for c in chunks if c["metadata"]["page_number"] == 2)
        self.assertIn("Supervised", p2_chunk["text"])
        self.assertEqual(p2_chunk["metadata"]["page_number"], 2)

    def test_02_embeddings_generation(self):
        """Verify SentenceTransformer embeddings output 384-dimensional vectors."""
        texts = ["What is Python?", "Supervised learning uses labeled data."]
        embs = embeddings_manager.generate_embeddings(texts)
        
        self.assertEqual(len(embs), 2)
        self.assertEqual(len(embs[0]), 384)
        self.assertEqual(len(embs[1]), 384)

        # Verify cosine similarity is higher for similar semantics
        q_emb = np.array(embeddings_manager.generate_query_embedding("Tell me about Python programming language"))
        p1_emb = np.array(embs[0])
        p2_emb = np.array(embs[1])

        sim_python = np.dot(q_emb, p1_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(p1_emb))
        sim_ml = np.dot(q_emb, p2_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(p2_emb))

        self.assertGreater(sim_python, sim_ml, "Query about Python should be more similar to Python text.")

    def test_03_ollama_connectivity(self):
        """Verify Ollama client health check."""
        status = ollama_client.check_ollama_status()
        self.assertIn("running", status)
        self.assertTrue(status["running"], "Ollama should be running locally.")
        self.assertTrue(status["model_available"], f"Model {status.get('current_model')} should be available.")

    def test_04_agent_creation(self):
        """Verify Research, Analysis, and Review agents are initialized with proper roles."""
        research_agent = create_research_agent()
        analysis_agent = create_analysis_agent()
        review_agent = create_review_agent()

        self.assertEqual(research_agent.role, "Study Material Researcher")
        self.assertEqual(analysis_agent.role, "Study Material Analyst")
        self.assertEqual(review_agent.role, "Answer Reviewer")

        # Verify Research Agent has search tool attached
        self.assertTrue(len(research_agent.tools) > 0)
        self.assertEqual(research_agent.tools[0].name, "search_study_materials")

    def test_05_review_parsing_and_fallback_rule(self):
        """Verify that StudyAssistantCrew enforces the strict Answer Rule for out-of-context queries."""
        crew_runner = StudyAssistantCrew()

        # Test Case 3: When no context / empty sources are provided
        parsed_out_of_context = crew_runner._parse_review_output(
            text="The answer could not be found in the uploaded study material.",
            sources=[]
        )
        self.assertEqual(parsed_out_of_context["review_status"], "NOT_FOUND")
        self.assertEqual(
            parsed_out_of_context["answer"],
            "The answer could not be found in the uploaded study material."
        )

        # Test valid review output parsing
        valid_llm_output = (
            "### Review Status: APPROVED\n\n"
            "### Final Answer:\n"
            "Python is a high-level interpreted programming language created by Guido van Rossum.\n\n"
            "### Review Summary:\n"
            "Verified against sample_study_material.pdf, Page 1."
        )
        parsed_valid = crew_runner._parse_review_output(valid_llm_output, sources=[{"doc": "test", "page": 1}])
        self.assertEqual(parsed_valid["review_status"], "APPROVED")
        self.assertIn("Python is a high-level", parsed_valid["answer"])

    def test_06_flask_routes(self):
        """Verify Flask web server routes."""
        # GET /
        resp_index = self.client.get("/")
        self.assertEqual(resp_index.status_code, 200)
        self.assertIn(b"AI Study Assistant", resp_index.data)

        # GET /health
        resp_health = self.client.get("/health")
        self.assertEqual(resp_health.status_code, 200)
        data = resp_health.get_json()
        self.assertIn("ollama", data)
        self.assertIn("pinecone", data)

        # GET /documents
        resp_docs = self.client.get("/documents")
        self.assertEqual(resp_docs.status_code, 200)
        self.assertIn("documents", resp_docs.get_json())


if __name__ == "__main__":
    unittest.main()
