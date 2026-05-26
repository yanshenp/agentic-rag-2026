import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
# from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv(override=True)

if not os.environ.get("GROQ_API_KEY"):
    # set a dummy key first  so ChatGroq doesnt crash on import. Actual LLM calls will fail until the real key is set in .env file
    os.environ["GROQ_API_KEY"] = "not_set"

if not os.environ.get("TAVILY_API_KEY"):
    os.environ["TAVILY_API_KEY"] = "not_set"

# LLM Configuration 
llm = ChatGroq(
    model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# ---------------------------------------------------------
#  OpenRouter Configuration
# ---------------------------------------------------------
# if not os.environ.get("OPENROUTER_API_KEY"):
#     os.environ["OPENROUTER_API_KEY"] = "not_set"
#
# llm = ChatOpenAI(
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.environ.get("OPENROUTER_API_KEY"),
#     model=os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3-8b-instruct:free"),
#     temperature=0,
#     max_retries=2,
# )

# Embeddings Configuration
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# ChromaDB Configuration
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "agentic_rag_docs"
