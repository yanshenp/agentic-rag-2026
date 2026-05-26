# Agentic RAG Assistant

An Agentic Retrieval-Augmented Generation (RAG) assistant powered by **LangGraph**, **ChromaDB**, **Groq (Llama 3)**, and **Streamlit**. 

Unlike standard tradtional RAG systems, this application uses an **Agentic** architecture. It doesn not just search and summarize; it uses the LLM as a reasoning engine to actively grade retrieved documents, route queries, and fallback to web searches if local knowledge is insufficient.

---

## Features

- **Agentic Reasoning:** Automatically contextualizes user queries, grades retrieved documents for relevance, and rewrites questions if a web fallback is needed.
- **Lightning Fast Inference:** Powered by Groq's LPU hardware to run multiple agentic reasoning steps (Llama 3) in milliseconds.
- **Local Vector Database:** Uses ChromaDB and HuggingFace embeddings (`all-MiniLM-L6-v2`) to store all document data securely and locally on the machine.
- **Web Search Fallback:** Integrates with Tavily to seamlessly search the live internet if the internal knowledge base lacks the answer.
- **Modern Streamlit UI:** Features a premium, native Streamlit interface with interactive "Thought Process" status blocks, custom avatars, and clickable citation popovers.
- **Drag-and-Drop Ingestion:** Easily upload PDFs and TXT files directly through the web UI to expand the assistant's knowledge base.

---

## Getting Started

### 1. Prerequisites
Ensure you have Python installed, then install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file in the root directory and add API keys:
```ini
# Required for core LLM reasoning
GROQ_API_KEY=groq_api_key

# Required for web search fallback
TAVILY_API_KEY=tavily_api_key

# Optional (If switching from Groq to OpenRouter)
# OPENROUTER_API_KEY=openrouter_key
```

### 3. Running the Application
Launch the interactive web interface:
```bash
streamlit run app.py
```

### 4. Adding Documents
You can add documents to the knowledge base in two ways:
1. **Via UI:** Click the "Knowledge Base Management" expander at the top of the chat interface and upload PDFs/TXTs.
2. **Via Terminal:** Drop files into the `data/` folder and run the ingestion script manually:
   ```bash
   python ingest.py
   ```

---

## Architecture

# Agentic RAG: System Architecture & Thought Process

This document outlines the complete thought process, architecture, and implementation details of the Agentic Retrieval-Augmented Generation (RAG) system built with **LangGraph**, **ChromaDB**, and **Streamlit**.

## The Thought Process (Graph Flow)

Unlike a "Naive RAG" system that simply searches a database and feeds the result to an LLM, an **Agentic RAG** system uses the LLM as a reasoning engine *throughout* the pipeline to evaluate, route, and correct itself. 


```mermaid
graph TD
    A[User Input] --> B(Contextualize Query)
    B --> C(Retrieve Documents)
    C --> D{Grade Documents}
    
    D -- Relevant --> E(Generate Answer)
    D -- Irrelevant --> F(Rewrite Query)
    
    F --> G(Web Search)
    G --> E
    
    E --> H[Final Response + Citations]
```

### Step-by-Step Execution Flow:

1. **Contextualize Query (`contextualize_query`)**
   * *What it does:* Reads the user's latest question and the previous chat history.
   * *Thought Process:* "Does this question contain pronouns like 'it' or 'they'? I need to rewrite this question so it makes sense completely on its own before searching the database."
   * *Engine:* LLM Call.

2. **Retrieve (`retrieve`)**
   * *What it does:* Takes the contextualized question, embeds it into a math vector, and runs a similarity search against the local ChromaDB.
   * *Thought Process:* "Find the top 4 chunks of text in the knowledge base that are mathematically closest to the question."
   * *Engine:* Vector Search (No LLM).

3. **Grade Documents (`grade_documents`)**
   * *What it does:* Acts as a strict evaluator for the retrieved documents.
   * *Thought Process:* "Do these documents actually contain the answer to the user's question, or did the vector search pull up random garbage? I will grade them 'yes' or 'no'."
   * *Engine:* LLM Call.

4. **Routing (`decide_to_generate`)**
   * *What it does:* Acts as the traffic cop based on the grader's results.
   * *Thought Process:* "If the grader said 'yes', route straight to the generator. If the grader said 'no', route to the query re-writer."
   * *Engine:* Python Logic.

5. **Rewrite & Web Search (`rewrite_query` -> `web_search`)** *(Optional Fallback)*
   * *What it does:* If the local knowledge base failed, it rewrites the question specifically for a Google/Tavily search and scrapes the internet for the answer.
   * *Thought Process:* "Our internal documents don't have this. Let me formulate a highly optimized search engine query to find it online."
   * *Engine:* LLM Call + Tavily API.

6. **Generate (`generate`)**
   * *What it does:* Takes all the validated documents (or web results) and writes the final, human-readable answer.
   * *Thought Process:* "Synthesize this context into a concise, 3-sentence answer. If I don't know, admit it."
   * *Engine:* LLM Call.

---

##  Implementation Steps

Building this system involved four distinct layers:

### Phase 1: The Ingestion Pipeline (`ingest.py`)
1. **Loaders:** Implemented `PyPDFLoader` and `TextLoader` to read raw files from the `data/` directory.
2. **Smart Tracking:** Built a JSON tracker (`.processed_files.json`) to check file modification times, ensuring documents are never processed twice.
3. **Chunking:** Used `RecursiveCharacterTextSplitter` to chop large documents into 500-token chunks with a 50-token overlap, retaining critical metadata (page numbers, filenames).
4. **Vector Storage:** Embedded the chunks using `all-MiniLM-L6-v2` and saved them persistently to disk using ChromaDB.

### Phase 2: The Agentic Nodes (`core/nodes.py`)
1. **State Definition:** Defined a `GraphState` (using `TypedDict`) to act as the central memory object passed between nodes. It tracks the `question`, `documents`, `generation`, and `chat_history`.
2. **Prompts:** Engineered highly specific system prompts enforcing "Strict-Only" outputs to prevent the LLM from hallucinating conversational filler during intermediate reasoning steps.
3. **Chains:** Built LCEL (LangChain Expression Language) pipelines (`prompt | llm | StrOutputParser()`) for each reasoning step.

### Phase 3: The Graph Orchestration (`graph.py`)
1. **Node Registration:** Added every function from `nodes.py` as an official node in a `StateGraph`.
2. **Edge Wiring:** Defined the direct connections (e.g., Contextualize -> Retrieve).
3. **Conditional Edges:** Added the routing logic to dynamically fork the graph's execution path based on document relevance.
4. **Compilation:** Compiled the graph into an executable application (`app_graph = workflow.compile()`).

### Phase 4: The User Interface (`app.py`)
1. **Session Management:** Initialized `st.session_state.messages` to track conversational history.
2. **Knowledge Base Management:** Built an `st.expander` allowing users to drag-and-drop PDFs directly into the `data/` folder and dynamically trigger `ingest.py`.
3. **Streaming Status UI:** Wrapped the LangGraph execution in an `st.status` widget to visually show the user the agent's internal thought process as it traverses the graph.
4. **Interactive Citations:** Extracted metadata from the final state and built a clean `st.popover` UI, allowing users to click a button to view the exact text excerpt and download the source file.

---

## Technology Stack

### Why LangGraph?
While standard Langchain is great for simple, linear applications, it struggles with complex, cyclic logic (loops). **LangGraph** models the application as a State Machine. This allows us to build powerful agentic loops, conditional routing (like our fallback to web search), and multi-tool orchestration with absolute precision and predictability.

### Why ChromaDB?
**ChromaDB** was chosen as the vector database because it is lightweight, open-source, and runs entirely locally. It doesn't require setting up a cloud cluster or paying for external storage. By keeping the vector embeddings on the local drive (`chroma_db/`), document retrieval is instantaneous and fully private.

### Why Groq (Llama 3)?
In a Naive RAG setup, the LLM is only called once. However, in our Agentic RAG architecture, a single user question might trigger 3 or 4 separate LLM calls (Contextualize, Grade, Rewrite, Generate). Using traditional APIs could make the system feel sluggish. **Groq** utilizes specialized LPU (Language Processing Unit) hardware, allowing models like Llama 3 to output hundreds of tokens per second. This extreme speed is crucial for making multi-step agentic reasoning feel completely seamless to the end user.
