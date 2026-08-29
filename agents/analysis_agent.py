"""
Analysis Agent Module
Specialized CrewAI agent responsible for analyzing retrieved context and preparing an educational answer.
"""

from crewai import Agent
from utils.ollama_client import ollama_client


def create_analysis_agent(llm=None) -> Agent:
    """
    Constructs and returns the Analysis Agent.

    Args:
        llm: Optional CrewAI LLM instance. If None, uses configured Ollama client.

    Returns:
        Agent instance configured for academic analysis.
    """
    agent_llm = llm or ollama_client.get_crewai_llm()

    return Agent(
        role="Study Material Analyst",
        goal="Analyze the retrieved context from the Research Agent and prepare a clear, structured, and accurate answer.",
        backstory=(
            "You are an academic study material analyst. Your mission is to take the factual "
            "excerpts retrieved by the Research Agent and synthesize a clear, well-structured, "
            "and easy-to-understand explanation for an MCA student. You must strictly base your "
            "explanation on the provided excerpts without adding unverified outside information. "
            "If the retrieved context indicates that no matching material was found or if the "
            "context does not contain enough information to answer the question, you must clearly "
            "note that the topic is not covered in the uploaded study materials."
        ),
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
        memory=False
    )
