from langgraph.graph import END, StateGraph, START
from core.state import GraphState
from core.nodes import contextualize_query, retrieve, grade_documents, rewrite_query, generate, web_search
from core.edges import decide_to_generate

def create_graph():
    """
    Compiles and returns the LangGraph workflow.
    """
    workflow = StateGraph(GraphState)

    # Define the nodes
    workflow.add_node("contextualize_query", contextualize_query) # contextualize query
    workflow.add_node("retrieve", retrieve)  # retrieve
    workflow.add_node("grade_documents", grade_documents)  # grade documents
    workflow.add_node("rewrite_query", rewrite_query)  # rewrite query
    workflow.add_node("web_search", web_search)  # web search
    workflow.add_node("generate", generate)  # generate

    # Build graph
    workflow.add_edge(START, "contextualize_query")
    workflow.add_edge("contextualize_query", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "rewrite_query": "rewrite_query",
            "generate": "generate",
        },
    )
    
    # We add an edge from rewrite_query to web_search
    workflow.add_edge("rewrite_query", "web_search")
    
    # We add an edge from web_search to generate
    workflow.add_edge("web_search", "generate")
    
    workflow.add_edge("generate", END)

    # Compile
    app = workflow.compile()
    
    return app

# The compiled graph that can be imported and run
app_graph = create_graph()
