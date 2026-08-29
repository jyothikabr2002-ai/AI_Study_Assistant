"""
Research Agent Module
Specialized CrewAI agent responsible for semantic retrieval from Pinecone knowledge base.
"""

from typing import Optional, List, Dict, Any
from crewai import Agent
from crewai.tools import tool
from utils.embeddings import embeddings_manager
from utils.pinecone_manager import pinecone_manager
from utils.ollama_client import ollama_client


def create_pinecone_search_tool(top_k: int = 5, min_score: float = 0.20):
    """
    Creates a CrewAI-compatible tool for searching the Pinecone vector database.
    """
    @tool("search_study_materials")
    def search_study_materials(query: str) -> str:
        """
        Search the uploaded study materials in the Pinecone vector database.
        Input should be a search query string or the user's question.
        Returns relevant text excerpts along with document names and page numbers.
        """
        try:
            # 1. Generate query embedding using local SentenceTransformer
            query_vector = embeddings_manager.generate_query_embedding(query)

            # 2. Query Pinecone
            matches = pinecone_manager.query_similar_chunks(
                query_vector=query_vector,
                top_k=top_k,
                min_score=min_score
            )

            if not matches:
                return (
                    "SEARCH_RESULT: NO_MATCHES_FOUND\n"
                    "No relevant passages were found in the uploaded study materials "
                    f"for the query: '{query}'."
                )

            # 3. Format retrieved excerpts with clear source metadata
            formatted_chunks = []
            formatted_chunks.append(f"SEARCH_RESULT: FOUND_{len(matches)}_PASSAGES\n")

            for idx, match in enumerate(matches, 1):
                doc = match["document_name"]
                page = match["page_number"]
                score = match["score"]
                text = match["text"]

                formatted_chunks.append(
                    f"--- Excerpt #{idx} ---\n"
                    f"Document: {doc}\n"
                    f"Page: {page}\n"
                    f"Relevance Score: {score}\n"
                    f"Content:\n{text}\n"
                )

            return "\n".join(formatted_chunks)

        except Exception as e:
            return f"SEARCH_ERROR: Failed to search study materials due to: {str(e)}"

    return search_study_materials


def create_research_agent(llm=None) -> Agent:
    """
    Constructs and returns the Research Agent.

    Args:
        llm: Optional CrewAI LLM instance. If None, uses configured Ollama client.

    Returns:
        Agent instance configured for research.
    """
    agent_llm = llm or ollama_client.get_crewai_llm()
    search_tool = create_pinecone_search_tool()

    return Agent(
        role="Study Material Researcher",
        goal="Find and retrieve the most relevant information and citations from the Pinecone knowledge base for the user's question.",
        backstory=(
            "You are an expert academic research librarian. Your sole job is to search the "
            "Pinecone knowledge base to find exact factual excerpts, definitions, and explanations "
            "from the uploaded study materials. You always execute your search tool with the user's "
            "question to gather the factual context. You present the raw retrieved passages clearly "
            "with their document names and page numbers. If no relevant information is found, you "
            "explicitly state that no matching material was found in the knowledge base."
        ),
        tools=[search_tool],
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
        memory=False
    )
