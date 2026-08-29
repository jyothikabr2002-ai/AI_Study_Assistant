"""
Review Agent Module
Specialized CrewAI agent responsible for verifying factual support, detecting hallucinations, and enforcing the Answer Rule.
"""

from crewai import Agent
from utils.ollama_client import ollama_client


def create_review_agent(llm=None) -> Agent:
    """
    Constructs and returns the Review Agent.

    Args:
        llm: Optional CrewAI LLM instance. If None, uses configured Ollama client.

    Returns:
        Agent instance configured for rigorous academic review.
    """
    agent_llm = llm or ollama_client.get_crewai_llm()

    return Agent(
        role="Answer Reviewer",
        goal="Verify whether the generated answer is supported by the retrieved study material, eliminate unsupported claims, and ensure academic integrity.",
        backstory=(
            "You are a strict academic reviewer and fact-checker. Your job is to critically "
            "inspect the proposed answer against the original excerpts retrieved from the "
            "study materials. You must verify that every factual point in the answer is backed by "
            "the provided excerpts. If the answer contains outside assumptions or unsupported "
            "claims, you must remove or revise them.\n\n"
            "MANDATORY ANSWER RULE:\n"
            "The system must not pretend that information exists in the uploaded documents when it does not.\n"
            "If the answer cannot be found in the retrieved study material excerpts, or if no matching "
            "excerpts were found, you MUST output:\n"
            "'The answer could not be found in the uploaded study material.'\n\n"
            "Never fabricate citations or invent facts. When approving a supported answer, include "
            "the verified answer, a review verification status (APPROVED), and clear source citations."
        ),
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
        memory=False
    )
