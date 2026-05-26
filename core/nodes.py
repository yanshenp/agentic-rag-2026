import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_community.tools.tavily_search import TavilySearchResults
from core.state import GraphState
from config import llm, embeddings, CHROMA_PATH, COLLECTION_NAME

# Load vectorstore
def get_retriever():
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    return vectorstore.as_retriever()

def contextualize_query(state: GraphState):
    """
    Given a chat history and the latest user question, reformulate the question to be a standalone question.
    """
    print("---CONTEXTUALIZE QUERY---")
    question = state["question"]
    chat_history = state.get("chat_history", [])

    if not chat_history:
        return {"question": question}
        
    # Format chat history to a string
    formatted_history = ""
    for msg in chat_history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        formatted_history += f"{role.capitalize()}: {content}\n"
        
    system = """Given a chat history and the latest user question \n
    which might reference context in the chat history, formulate a standalone question \n
    which can be understood without the chat history. Do NOT answer the question, \n
    just reformulate it if needed and otherwise return it as is. \n
    CRITICAL: You must ONLY output the exact rewritten question and absolutely NOTHING else. Do not say 'Here is the rewritten question' or provide any explanation."""
    
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Chat History:\n{chat_history}\n\nLatest Question: {question}\n\nStandalone question:"),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    standalone_question = chain.invoke({"question": question, "chat_history": formatted_history})
    
    print(f"Original: {question}")
    print(f"Standalone: {standalone_question}")
    
    return {"question": standalone_question}

def retrieve(state: GraphState):
    """
    Retrieve documents from the vector database based on the query.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, documents, that contains retrieved documents
    """
    print("---RETRIEVE---")
    question = state["question"]
    
    # Retrieve documents
    retriever = get_retriever()
    documents = retriever.invoke(question)
    
    return {"documents": documents, "question": question}


def grade_documents(state: GraphState):
    """
    Determines whether the retrieved documents are relevant to the question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with only filtered relevant documents
    """
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state.get("documents", [])

    # We use a structured JSON output prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a grader assessing relevance of a retrieved document to a user question. "
                       "If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. "
                       "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question. "
                       "Provide the output as a JSON with a single key 'score' and value 'yes' or 'no'."),
            ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
        ]
    )
    
    chain = prompt | llm | JsonOutputParser()

    filtered_docs = []
    for d in documents:
        try:
            score = chain.invoke({"question": question, "document": d.page_content})
            grade = score.get("score")
            
            if grade == "yes":
                print("---GRADE: DOCUMENT RELEVANT---")
                filtered_docs.append(d)
            else:
                print("---GRADE: DOCUMENT NOT RELEVANT---")
                continue
        except Exception as e:
            print(f"---GRADE: ERROR PARSING SCORE, ASSUMING NOT RELEVANT. Error: {e}---")
            continue

    return {"documents": filtered_docs, "question": question}


def rewrite_query(state: GraphState):
    """
    Transform the query to produce a better question.
    Args:
        state (dict): The current graph state
    Returns:
        state (dict): Updates question key with a re-phrased question
    """
    print("---Rewrite Query----")
    question = state["question"]

    # Prompt
    system = """You a question re-writer that converts an input user question to a better version that is optimized \n 
     for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning. \n
     CRITICAL: You must ONLY output the exact rewritten question and absolutely NOTHING else. Do not say 'Here is the rewritten question' or provide any explanation."""
    re_write_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Here is the initial question: \n\n {question} \n Formulate an improved question."),
        ]
    )

    # Chain
    chain = re_write_prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})

    return {"documents": state.get("documents", []), "question": better_question}


def generate(state: GraphState):
    """
    Generate answer using RAG.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, generation, that contains LLM generation
    """
    print("---GENERATE---")
    question = state["question"]
    documents = state.get("documents", [])
    
    # Concatenate documents
    context = "\n\n".join([d.page_content for d in documents])
    
    # Format chat history
    chat_history = state.get("chat_history", [])
    formatted_history = ""
    for msg in chat_history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        formatted_history += f"{role.capitalize()}: {content}\n"

    # Prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.\n\nContext:\n{context}\n\nChat History:\n{chat_history}"),
            ("human", "Question: {question}")
        ]
    )

    # Chain
    chain = prompt | llm | StrOutputParser()
    
    # Run
    generation = chain.invoke({"context": context, "question": question, "chat_history": formatted_history})
    
    return {"documents": documents, "question": question, "generation": generation}


def web_search(state: GraphState):
    """
    Web search based on the re-phrased question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with appended web results
    """
    print("---WEB SEARCH---")
    question = state["question"]
    documents = state.get("documents", [])

    # Web search
    tool = TavilySearchResults(max_results=3)
    try:
        docs = tool.invoke({"query": question})
        # If the API key is invalid, Tavily sometimes returns an error string instead of a list
        if isinstance(docs, str):
            print(f"---WEB SEARCH ERROR: {docs}---")
            docs = []
    except Exception as e:
        print(f"---WEB SEARCH ERROR: {e}---")
        docs = []
    
    for d in docs:
        if isinstance(d, dict) and "content" in d:
            doc = Document(page_content=d["content"], metadata={"source": d.get("url", "tavily_web_search")})
            documents.append(doc)

    return {"documents": documents, "question": question}
