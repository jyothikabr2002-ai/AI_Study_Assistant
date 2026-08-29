"""
Study Assistant Crew Orchestrator
Coordinates the Research Agent, Analysis Agent, and Review Agent in a sequential multi-agent workflow.
"""

import re
from typing import Dict, Any, List, Optional
from crewai import Crew, Process
from agents.research_agent import create_research_agent
from agents.analysis_agent import create_analysis_agent
from agents.review_agent import create_review_agent
from crew.tasks import create_research_task, create_analysis_task, create_review_task
from utils.embeddings import embeddings_manager
from utils.pinecone_manager import pinecone_manager
from utils.ollama_client import ollama_client


class StudyAssistantCrew:
    """Orchestrates multi-agent research, analysis, and factual review for study questions."""

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the Crew orchestrator.

        Args:
            model_name: Optional override for Ollama model.
        """
        self.model_name = model_name
        self.llm = ollama_client.get_crewai_llm(model_name=model_name)

    def process_question(self, question: str) -> Dict[str, Any]:
        """
        Runs the full 3-agent pipeline for a user question.

        Args:
            question: The academic question asked by the user.

        Returns:
            Dictionary containing:
                - question (str)
                - answer (str)
                - review_status (str: APPROVED | REVISED | NOT_FOUND)
                - review_summary (str)
                - sources (list of dicts with doc name, page, score, snippet)
                - agent_logs (dict with details from each agent)
        """
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        # Step 1: Pre-query Pinecone retrieval check
        query_vector = embeddings_manager.generate_query_embedding(question)
        raw_matches = pinecone_manager.query_similar_chunks(
            query_vector=query_vector,
            top_k=4,
            min_score=0.22
        )

        sources = []
        for m in raw_matches:
            sources.append({
                "document_name": m["document_name"],
                "page_number": m["page_number"],
                "score": m["score"],
                "snippet": m["text"][:300] + ("..." if len(m["text"]) > 300 else "")
            })

        # If zero relevant chunks are found in Pinecone knowledge base, enforce the Answer Rule immediately
        if not raw_matches:
            return {
                "question": question,
                "answer": "The answer could not be found in the uploaded study material.",
                "review_status": "NOT_FOUND",
                "review_summary": "Research Agent found no matching excerpts in Pinecone index above similarity threshold.",
                "sources": [],
                "agent_logs": {
                    "research_agent": {
                        "role": "Study Material Researcher",
                        "status": "Completed",
                        "summary": f"Queried Pinecone index for '{question}'. Found 0 matching excerpts above threshold (0.22)."
                    },
                    "analysis_agent": {
                        "role": "Study Material Analyst",
                        "status": "Skipped",
                        "summary": "No relevant context available to synthesize an answer."
                    },
                    "review_agent": {
                        "role": "Answer Reviewer",
                        "status": "Enforced Answer Rule",
                        "summary": "Asserted rule: 'The answer could not be found in the uploaded study material.'"
                    }
                }
            }

        # Step 2: Initialize Agents
        research_agent = create_research_agent(llm=self.llm)
        analysis_agent = create_analysis_agent(llm=self.llm)
        review_agent = create_review_agent(llm=self.llm)

        # Step 3: Define Sequential Tasks
        research_task = create_research_task(research_agent, question)
        analysis_task = create_analysis_task(analysis_agent, question, research_task)
        review_task = create_review_task(review_agent, question, research_task, analysis_task)

        # Step 4: Assemble Crew
        crew = Crew(
            agents=[research_agent, analysis_agent, review_agent],
            tasks=[research_task, analysis_task, review_task],
            process=Process.sequential,
            verbose=True
        )

        # Step 5: Execute Multi-Agent Workflow
        result = crew.kickoff()
        raw_output = str(result.raw if hasattr(result, 'raw') else result)

        # Step 6: Parse structured output from the Review Agent
        parsed_data = self._parse_review_output(raw_output, sources)

        # Step 7: Build comprehensive agent logs
        agent_logs = {
            "research_agent": {
                "role": "Study Material Researcher",
                "status": "Success",
                "summary": f"Retrieved {len(sources)} relevant excerpts from Pinecone with page numbers and citations."
            },
            "analysis_agent": {
                "role": "Study Material Analyst",
                "status": "Success",
                "summary": "Analyzed retrieved excerpts and synthesized structured academic explanation."
            },
            "review_agent": {
                "role": "Answer Reviewer",
                "status": f"Verified ({parsed_data['review_status']})",
                "summary": parsed_data.get("review_summary", "Verified answer grounding against retrieved sources.")
            }
        }

        return {
            "question": question,
            "answer": parsed_data["answer"],
            "review_status": parsed_data["review_status"],
            "review_summary": parsed_data["review_summary"],
            "sources": sources,
            "agent_logs": agent_logs
        }

    def _parse_review_output(self, text: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extracts the Review Status, Final Answer, and Review Summary from the LLM output.
        """
        review_status = "APPROVED"
        final_answer = text
        review_summary = "Answer verified and supported by uploaded study materials."

        # Detect NOT_FOUND conditions
        not_found_phrases = [
            "could not be found in the uploaded study material",
            "cannot be found in the uploaded study material",
            "not found in the uploaded study material",
            "no relevant study material",
            "not covered in the uploaded"
        ]

        if any(phrase in text.lower() for phrase in not_found_phrases) or not sources:
            return {
                "review_status": "NOT_FOUND",
                "answer": "The answer could not be found in the uploaded study material.",
                "review_summary": "The requested information is not present in the uploaded documents."
            }

        # Extract Review Status
        status_match = re.search(r'###\s*Review Status:?\s*\[?([A-Za-z_]+)\]?', text, re.IGNORECASE)
        if status_match:
            status_candidate = status_match.group(1).upper()
            if status_candidate in ("APPROVED", "REVISED", "NOT_FOUND"):
                review_status = status_candidate

        # Extract Final Answer
        answer_match = re.search(r'###\s*Final Answer:?\s*([\s\S]*?)(?=###\s*Review Summary|\Z)', text, re.IGNORECASE)
        if answer_match:
            final_answer = answer_match.group(1).strip()

        # Extract Review Summary
        summary_match = re.search(r'###\s*Review Summary:?\s*([\s\S]*?)\Z', text, re.IGNORECASE)
        if summary_match:
            review_summary = summary_match.group(1).strip()

        # If regex did not isolate answer cleanly, clean headers
        if not answer_match and "###" in final_answer:
            cleaned = re.sub(r'###\s*Review Status:?.*?\n', '', final_answer, flags=re.IGNORECASE)
            cleaned = re.sub(r'###\s*Final Answer:?', '', cleaned, flags=re.IGNORECASE)
            final_answer = cleaned.strip()

        return {
            "review_status": review_status,
            "answer": final_answer or text,
            "review_summary": review_summary
        }
