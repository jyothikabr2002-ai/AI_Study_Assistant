"""
Tasks Module
Defines CrewAI Tasks for the Research Agent, Analysis Agent, and Review Agent.
"""

from crewai import Task, Agent


def create_research_task(agent: Agent, question: str) -> Task:
    """
    Creates the Research Task to query Pinecone and retrieve relevant excerpts.
    """
    return Task(
        description=(
            f"1. Use the 'search_study_materials' tool to search the Pinecone vector database "
            f"for relevant excerpts regarding the user's question: '{question}'.\n"
            f"2. Carefully extract all matching passages, preserving the exact document name and page number for each.\n"
            f"3. Return the complete retrieved context and sources.\n"
            f"4. If no relevant chunks or low-similarity matches are found, explicitly output: "
            f"'NO_RELEVANT_CONTEXT_FOUND: No relevant study material could be retrieved for this question.'"
        ),
        expected_output=(
            "A structured compilation of retrieved excerpts with document names, page numbers, and relevance scores, "
            "or an explicit notice that no matching study material was found."
        ),
        agent=agent
    )


def create_analysis_task(agent: Agent, question: str, context_task: Task) -> Task:
    """
    Creates the Analysis Task to synthesize a clear answer from retrieved context.
    """
    return Task(
        description=(
            f"1. Read the retrieved study material excerpts from the Research Agent.\n"
            f"2. Analyze the factual information provided to answer the student's question: '{question}'.\n"
            f"3. Prepare a well-structured, educational, and easy-to-understand explanation based strictly on the retrieved text.\n"
            f"4. Do NOT invent facts or use outside knowledge not present in the excerpts.\n"
            f"5. If the Research Agent found no relevant excerpts or the context does not answer '{question}', "
            f"state clearly: 'The retrieved study material does not contain sufficient information to answer this question.'"
        ),
        expected_output=(
            "A comprehensive, well-structured academic draft answer grounded solely in the retrieved study materials, "
            "or an explicit statement indicating insufficient information."
        ),
        context=[context_task],
        agent=agent
    )


def create_review_task(agent: Agent, question: str, research_task: Task, analysis_task: Task) -> Task:
    """
    Creates the Review Task to verify factual support and enforce the Answer Rule.
    """
    return Task(
        description=(
            f"1. Cross-check the draft answer from the Analysis Agent against the original retrieved excerpts from the Research Agent for question: '{question}'.\n"
            f"2. Verification Criteria:\n"
            f"   - Is every single claim in the answer directly supported by the retrieved excerpts?\n"
            f"   - Are there any hallucinated details, unsupported claims, or unmentioned facts?\n"
            f"3. MANDATORY RULE:\n"
            f"   If the question cannot be answered from the retrieved excerpts, or if no matching excerpts exist, "
            f"   you MUST output the exact sentence:\n"
            f"   'The answer could not be found in the uploaded study material.'\n"
            f"4. Structure your response cleanly as follows:\n\n"
            f"### Review Status: [APPROVED | REVISED | NOT_FOUND]\n\n"
            f"### Final Answer:\n"
            f"[Your final verified answer here]\n\n"
            f"### Review Summary:\n"
            f"[Brief explanation of whether the answer was supported and which document/page backed it up]"
        ),
        expected_output=(
            "A verified final response containing Review Status, the final grounded Answer, and a Review Summary."
        ),
        context=[research_task, analysis_task],
        agent=agent
    )
