from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.openapi.utils import get_openapi
from typing import Annotated, List
import os
import uuid
import tempfile
from dotenv import load_dotenv

# ── LangChain imports ─────────────────────────────────────────────────────────
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# ── langchain_classic for chain helpers (langchain 1.x) ───────────────────────
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY in environment variables")

app = FastAPI(title="RAG API", version="2.0.0")

# ── Swagger UI file picker fix ────────────────────────────────────────────────
def _fix_file_upload_schemas(schema: dict) -> None:
    for component in schema.get("components", {}).get("schemas", {}).values():
        for prop in component.get("properties", {}).values():
            if prop.get("contentMediaType") == "application/octet-stream":
                del prop["contentMediaType"]
                prop["format"] = "binary"
            items = prop.get("items", {})
            if items.get("contentMediaType") == "application/octet-stream":
                del items["contentMediaType"]
                items["format"] = "binary"

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
    )
    _fix_file_upload_schemas(schema)
    app.openapi_schema = schema
    return app.openapi_schema

app.openapi = custom_openapi

# ── LangChain setup ───────────────────────────────────────────────────────────
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)

vectorstore = Chroma(
    collection_name="docs",
    embedding_function=embeddings,
    persist_directory="./db"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

DOCS_DIR = "documents"
os.makedirs(DOCS_DIR, exist_ok=True)

# ── History-aware retriever ───────────────────────────────────────────────────
# Rewrites vague follow-up questions into standalone questions
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, "
     "rewrite it as a standalone question. "
     "If it is already standalone, return it as-is. "
     "Do NOT answer the question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    llm,
    vectorstore.as_retriever(search_kwargs={"k": 3}),
    contextualize_q_prompt
)

# ── QA chain ──────────────────────────────────────────────────────────────────
qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. "
     "Answer the question using only the context below. "
     "If the answer is not in the context, say you don't know.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# ── Per-session memory ────────────────────────────────────────────────────────
session_store: dict[str, BaseChatMessageHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
    return session_store[session_id]

conversational_rag = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/query")
def query(q: str, session_id: str = "default"):
    """
    Query the knowledge base.
    Pass a unique session_id per user to maintain separate chat histories.
    """
    try:
        result = conversational_rag.invoke(
            {"input": q},
            config={"configurable": {"session_id": session_id}},
        )

        return {
            "status": "success",
            "question": q,
            "answer": result["answer"],
            "sources": [doc.metadata for doc in result.get("context", [])],
            "session_id": session_id,
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )


@app.post("/add")
def add_knowledge(text: str):
    """Add plain text to the knowledge base. Automatically split into chunks."""
    try:
        docs = text_splitter.create_documents([text])
        for doc in docs:
            doc.metadata["id"] = str(uuid.uuid4())

        vectorstore.add_documents(docs)

        return {
            "status": "success",
            "message": f"Text split into {len(docs)} chunk(s) and added",
            "chunks": len(docs),
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )


@app.post("/addFiles")
async def add_files(
    files: Annotated[
        List[UploadFile],
        File(description="Select PDF or TXT files to upload")
    ]
):
    """Upload PDF or TXT files into the knowledge base."""
    try:
        all_docs: List[Document] = []

        for upload in files:
            filename = os.path.basename(upload.filename)
            content = await upload.read()
            dest_path = os.path.join(DOCS_DIR, filename)
            with open(dest_path, "wb") as f:
                f.write(content)
            ext = os.path.splitext(filename)[1].lower()

            if ext == ".pdf":
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(content)
                    tmp_path = tmp.name

                loader = PyPDFLoader(tmp_path)
                pages = loader.load()
                os.unlink(tmp_path)

                for page in pages:
                    page.metadata["source"] = filename

                all_docs.extend(pages)

            else:
                text = content.decode("utf-8", errors="replace")
                all_docs.append(Document(
                    page_content=text,
                    metadata={"source": filename}
                ))

        chunks = text_splitter.split_documents(all_docs)
        vectorstore.add_documents(chunks)

        return {
            "status": "success",
            "message": f"{len(files)} file(s) processed into {len(chunks)} chunk(s)",
            "files": [f.filename for f in files],
            "total_chunks": len(chunks),
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )


@app.post("/reset")
def reset_collection():
    """Reset the entire vector store and all session memories."""
    global vectorstore
    session_store.clear()
    vectorstore._client.delete_collection("docs")
    vectorstore = Chroma(
        collection_name="docs",
        embedding_function=embeddings,
        persist_directory="./db"
    )
    return {"status": "success", "message": "Collection and all sessions reset"}


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """Clear memory for a specific session without resetting the knowledge base."""
    if session_id in session_store:
        del session_store[session_id]
        return {"status": "success", "message": f"Session '{session_id}' cleared"}
    return {"status": "not_found", "message": f"Session '{session_id}' not found"}


@app.get("/health")
def health():
    """Check API health, document count and active sessions."""
    count = vectorstore._collection.count()
    return {
        "status": "ok",
        "vectorstore_documents": count,
        "active_sessions": len(session_store),
    }
