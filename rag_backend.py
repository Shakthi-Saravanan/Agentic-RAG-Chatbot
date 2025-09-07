import os
import tempfile
import uuid
from typing import List, Dict, Optional
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain.document_loaders import WebBaseLoader, TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import Qdrant
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI  # Replace when Gemini LLM available

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session memory store
session_memory: Dict[str, List[Dict]] = {}

# In-memory document store and vector store (reset when server restarts)
docs = []
vector_store = None
qa_chain = None

# Configs (Change according to your environment)
qdrant_url = "https://<your-qdrant-instance>.gcp.cloud.qdrant.io:6333"
qdrant_api_key = os.getenv("QDRANT_API_KEY")
collection_name = "rag_collection"

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    messages: List[Message]


@app.on_event("startup")
def startup_event():
    global docs, vector_store, qa_chain
    # Initial loading from predefined URLs (optional)
    initial_urls = [
        "https://www.ibm.com/think/topics/ai-in-hr",
        "https://www.sap.com/resources/ai-for-hr",
        "https://www.aihr.com/blog/ai-in-hr/",
    ]
    loaded_docs = []
    for url in initial_urls:
        loader = WebBaseLoader(url)
        loaded_docs.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(loaded_docs)
    vector_store = Qdrant.from_documents(
        docs,
        embeddings,
        collection_name=collection_name,
        url=qdrant_url,
        api_key=qdrant_api_key,
    )
    llm = ChatOpenAI(temperature=0)  # Replace with Gemini-compatible LLM when available
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vector_store.as_retriever())


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(chat_request: ChatRequest):
    global session_memory, qa_chain

    session_id = chat_request.session_id
    if session_id is None or session_id not in session_memory:
        session_id = str(uuid.uuid4())
        session_memory[session_id] = []

    history = session_memory[session_id]
    history.append({"role": "user", "content": chat_request.message})

    response_text = qa_chain.run(chat_request.message)
    history.append({"role": "assistant", "content": response_text})

    return ChatResponse(session_id=session_id, messages=[Message(**msg) for msg in history])


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
):
    global docs, vector_store, qa_chain

    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    # Load document according to file type
    if suffix in [".pdf"]:
        loader = PyPDFLoader(tmp_path)
    elif suffix in [".txt", ".md"]:
        loader = TextLoader(tmp_path)
    else:
        return {"error": "Unsupported file format"}

    new_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    new_chunks = splitter.split_documents(new_docs)

    # Add new docs and re-create vector store and QA chain
    docs.extend(new_chunks)
    vector_store = Qdrant.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        url=qdrant_url,
        api_key=qdrant_api_key,
    )
    llm = ChatOpenAI(temperature=0)
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vector_store.as_retriever())

    return {"message": f"Uploaded file {file.filename} and updated knowledge base."}


@app.post("/add_link")
async def add_link(url: str = Form(...)):
    global docs, vector_store, qa_chain
    try:
        loader = WebBaseLoader(url)
        new_docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        new_chunks = splitter.split_documents(new_docs)
        docs.extend(new_chunks)
        vector_store = Qdrant.from_documents(
            documents=docs,
            embedding=embeddings,
            collection_name=collection_name,
            url=qdrant_url,
            api_key=qdrant_api_key,
        )
        llm = ChatOpenAI(temperature=0)
        qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vector_store.as_retriever())
        return {"message": f"Added content from link {url} to knowledge base."}
    except Exception as e:
        return {"error": f"Failed to load link content: {e}"}
