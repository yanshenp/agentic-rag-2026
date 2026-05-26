from typing import List, TypedDict

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question requested by the user
        chat_history: list of previous chat messages
        generation: LLM generation
        documents: list of documents
    """
    question: str
    chat_history: list
    generation: str
    documents: List[str]

