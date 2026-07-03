# rag_service.py — Core RAG logic for Document Butler.
#
# NEW:
#   1. All file types supported (PDF, DOCX, MD, CSV, TXT) via file_loader
#   2. Every document → markdown with page markers via markdown_generator
#   3. Smart chunking preserves tables as atomic units
#   4. Original file saved permanently so frontend can serve it
#   5. Citations include doc_id so frontend can open the file viewer
#
# Indexing pipeline:
#   Any file
#     ↓ file_loader.load_file()          load pages/rows into Documents
#     ↓ markdown_generator.generate_markdown()   convert to markdown + page markers
#     ↓ markdown_generator.smart_chunk()         split (tables kept intact)
#     ↓ embeddings.embed_query()         convert each chunk to vector
#     ↓ qdrant_client.upsert()           store vector + full payload in Qdrant

import asyncio
import hashlib
import json
import logging
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
#from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import ( 
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.file_loader import load_file
from app.markdown_generator import generate_markdown, smart_chunk
from app.models import Citation   # app.models because we are inside the app/ package

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDINGS
# ─────────────────────────────────────────────────────────────────────────────

def get_embeddings(provider: str):
    """
    Return the embedding model.
    "Gemini"      → text-embedding-3-small  (1536 dims, paid API call)
    "huggingface" → all-MiniLM-L6-v2        (384 dims, free, runs on your CPU)
    """
    if provider == "gemini":
        return GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# ─────────────────────────────────────────────────────────────────────────────
# QDRANT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_qdrant_client(url: str, api_key: str) -> QdrantClient:
    """Create and return a Qdrant client connected to the cloud cluster."""
    return QdrantClient(url=url, api_key=api_key)


def compute_doc_id(file_name: str) -> str:
    """
    Produce a short, stable ID for a file by hashing its name.
    Same filename → same ID every time.
    Every chunk of a file stores this ID, so we can find and delete them all with one filter.
    """
    return hashlib.sha256(file_name.encode()).hexdigest()[:16]


def collection_exists(client: QdrantClient, collection_name: str) -> bool:
    """Return True if the named collection already exists in Qdrant."""
    existing = [c.name for c in client.get_collections().collections]
    return collection_name in existing


def ensure_collection(client: QdrantClient, collection_name: str, vector_size: int):
    """
    Create the Qdrant collection if it does not exist yet.
    Also creates a keyword payload index on 'doc_id' — required for DELETE filtering.
    If the collection already exists with a different vector dimension, raise a clear error.
    """
    if not collection_exists(client, collection_name):
        # Create the collection — cosine similarity is standard for text embeddings
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(f"Created collection '{collection_name}' ({vector_size} dims)")

        # Create the doc_id keyword index — required for DELETE filtering
        client.create_payload_index(
            collection_name=collection_name,
            field_name="doc_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        return   # New collection — no dimension check needed

    # Collection already exists — ensure the doc_id index is present.
    # Old collections created before this fix may be missing it.
    # Qdrant silently ignores this call if the index already exists.
    client.create_payload_index(
        collection_name=collection_name,
        field_name="doc_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )

    # Make sure its dimension matches our embedding model
    info        = client.get_collection(collection_name)
    vectors_cfg = info.config.params.vectors

    # Newer qdrant-client returns a dict {"": VectorParams}; older returns VectorParams directly
    if isinstance(vectors_cfg, dict):
        existing_size = list(vectors_cfg.values())[0].size
    else:
        existing_size = vectors_cfg.size

    if existing_size != vector_size:
        raise ValueError(
            f"Collection '{collection_name}' was built with {existing_size}-dim vectors "
            f"but the current embedding model produces {vector_size}-dim vectors. "
            f"Change EMBEDDING_PROVIDER in .env to match, or delete the collection "
            f"in Qdrant Cloud and restart the server."
        )


# ─────────────────────────────────────────────────────────────────────────────
# INDEXING
# ─────────────────────────────────────────────────────────────────────────────

def index_document(
    file_path       : str,       # Temp path of the uploaded file
    file_name       : str,       # Original filename (e.g. "report.pdf")
    client          : QdrantClient,
    embeddings,
    collection_name : str,
    uploads_dir     : str,       # Permanent storage for the original file
    markdown_dir    : str,       # Where to save the generated markdown
) -> dict:
    """
    Full indexing pipeline for one file:

    1. Load file with file_loader (all types supported)
    2. Save original file permanently (for frontend "Open file" feature)
    3. Generate markdown with page markers
    4. Save markdown to disk (for frontend file viewer)
    5. Smart chunk the markdown (tables kept atomic)
    6. Embed each chunk and upsert to Qdrant

    Every Qdrant point stores:
        file_name, file_type, page_number, chunk_index, doc_id,
        chunk_text, is_table, markdown_path, original_path, upload_timestamp
    """
    logger.info(f"Indexing: {file_name}")

    doc_id      = compute_doc_id(file_name)    # Stable ID for this file
    ext         =Path(file_name).suffix.lower()
    upload_ts   = datetime.now(timezone.utc).isoformat()

    # Step 1: Load all pages/rows into LangChain Documents
    docs = load_file(file_path, file_name)
    logger.info(f"  Loaded {len(docs)} document(s)")

    # Strip lone surrogate characters that some PDFs produce — they are
    # not valid UTF-8 and will crash the markdown write step.
    for doc in docs:
                doc.page_content = doc.page_content.encode("utf-8", errors="replace").decode("utf-8")
    
    # Step 2: Save original file permanently so the frontend can serve it
    os.makedirs(uploads_dir, exist_ok=True)
    original_path = os.path.join(uploads_dir, f"{doc_id}{ext}")
    shutil.copy2(file_path, original_path)   # copy2 preserves metadata

    # Step 3: Generate markdown with <!-- page:N --> markers
    markdown_text = generate_markdown(docs, file_name)

    # Step 4: Save markdown to disk for the file viewer endpoint
    os.makedirs(markdown_dir, exist_ok= True)
    md_path = os.path.join(markdown_dir, f"{doc_id}.md")
    with open(md_path, "w",encoding="utf-8") as f:
                f.write(markdown_text)
    logger.info(f"  Saved markdown to → '{md_path}'")

    # Step 5: Smart chunk — tables kept as single atomic chunks
    chunks = smart_chunk(markdown_text)
    logger.info(f"  {len(chunks)}chunks created ({sum(1 for c in chunks if c['is_table'])}tebles)")

    if not chunks:
                logger.warning(f"No  chunks found in '{file_name}'")
                return {"doc_id": doc_id, "file_name": file_name, "total_chunks": 0,
                "total_pages": len(docs), "upload_timestamp": upload_ts}
    
    # Step 6: Embed each chunk and build Qdrant points
    total_pages = max((c["page_number"] for c in chunks),default=0)
    points: list = []
    collection_ready = False
     
    for idx,chunk in enumerate(chunks):
            text = chunk["text"]
            vector = embeddings.embed_query(text)       # Convert chunk to float vector

            # Ensure collection exists on first vector (we need the dimension)
            if not collection_ready:
                ensure_collection(client, collection_name, len(vector))
                collection_ready = True

            points.append(PointStruct(
                id      = str(uuid.uuid4()),   # Random unique ID for this Qdrant point
                vector  = vector,
                payload = {
                    "file_name":         file_name,
                    "file_type":         ext.lstrip("."),
                    "page_number":       chunk["page_number"],
                    "chunk_index":       idx,       # Position of this chunk within the file
                    "doc_id":            doc_id,    # Links ALL chunks of this file together
                    "chunk_text":        text,      # Stored for instant citation display
                    "is_table":          chunk["is_table"],  # Smart chunking result
                    "markdown_path":     md_path,            # Path for file viewer
                    "original_path":     original_path,      # Path for download
                    "total_pages":       total_pages,
                    "upload_timestamp":  upload_ts,
                },
            ))

    # Store all new points in a single Qdrant batch call (faster than one-by-one)
    client.upsert(collection_name=collection_name, points=points)
    logger.info(f"Stored {len(points)} chunks in '{collection_name}'")

    return {
         "doc_id": doc_id,
         "file_name": file_name,
         "total_type": ext.lstrip("."),
         "total_chunks": len(points),
         "total_pages":    total_pages,
         "upload_timestamp": upload_ts,


    }


# ─────────────────────────────────────────────────────────────────────────────
# QUERYING
# ─────────────────────────────────────────────────────────────────────────────

def query_with_citations(
    question: str,
    top_k: int,
    client: QdrantClient,
    embeddings,
    llm: ChatGoogleGenerativeAI,
    collection_name: str,
) -> dict:
    """
    Answer a question using the indexed documents and return source references.
    Returns: {"answer": str, "references": List[Reference]}
    """
    # Return early if no documents have been uploaded yet (collection does not exist)
    if not collection_exists(client, collection_name):
        return {
            "answer":     "No documents have been uploaded yet. Please upload files first.",
            "references": [],
        }

    # Step 1: Convert the question into a vector so we can do similarity search
    query_vector = embeddings.embed_query(question)

    # Step 2: Find the top_k chunks most similar to the question vector.
    # with_payload=True → get the stored metadata back (file_name, page_number, etc.)
    # with_vectors=False → skip returning raw float arrays (we don't need them)
    results = client.query_points(
        collection_name = collection_name,
        query           = query_vector,
        limit           = top_k,
        with_payload    = True,
        with_vectors    = False,
    )

    # If the collection exists but has no points, nothing has been indexed yet
    if not results.points:
        return {
            "answer":     "No documents have been uploaded yet. Please upload files first.",
            "references": [],
        }

    # Step 3: Build the references list and context string from the search results
    references: List[Citation] = []
    context_parts: List[str]    = []

    for hit in results.points:
        p = hit.payload   # The metadata dict we stored during indexing

        references.append(Citation(
            file_name       = p["file_name"],
            file_type       = p.get("file_type", "unknown"),
            page_number     = p.get("page_number", 1),
            chunk_index     = p.get("chunk_index", 0),
            chunk_text      = p["chunk_text"],
            relevance_score = round(hit.score, 4),
            doc_id          = p["doc_id"],      # Frontend uses this to open the file viewer
            is_table        = p.get("is_table", False),   # Cosine similarity: higher = more relevant
        ))

        # Label each context section with its source so the LLM can attribute answers
        context_parts.append(
            f"[{p['file_name']} — page {p.get('page_number', '?')}]\n{p['chunk_text']}"
        )

    context = "\n\n---\n\n".join(context_parts)   # Single context block passed to the LLM

    # Step 4: Generate the answer using LCEL — same 
    prompt = ChatPromptTemplate.from_template(
        """You are a precise document analyst. Answer the question using ONLY the context below.
Do NOT mention file names or page numbers in your answer — those are shown separately as citations.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""
    )

    chain  = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {"answer": answer, "references": references}


# ─────────────────────────────────────────────────────────────────────────────
# DOCUMENT MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

async def query_stream(
          question        : str,
    top_k           : int,
    client          : QdrantClient,
    embeddings,
    llm             : ChatGoogleGenerativeAI,
    collection_name : str,
) -> AsyncGenerator[str, None]:
    """
    Async generator that yields SSE-formatted strings:
      1. {"type": "citations", "data": [...]}   — search results, sent immediately
      2. {"type": "token",     "content": "…"}  — one per LLM token (streaming)
      3. {"type": "done"}                        — signals end of stream

    This lets the frontend show citations while the answer is still being written,
    giving a much snappier feel compared to waiting for the full response.
    """
    def _sse(payload:dict) -> str:
         return f"data: {json.dumps(payload)}\n\n"
    if not collection_exists(client, collection_name):
        yield _sse({"type": "error", "message": "No documents uploaded yet. Please upload a file first."})
        return
    # Embed query in a thread so the event loop stays unblocked
    query_vector = await asyncio.get_event_loop().run_in_executor(None, embeddings.embed_query, question)
    
    result = await asyncio.to_thread(
         lambda: client.query_points(
              collection_name = collection_name,
              query           = query_vector,
              limit           = top_k,
              with_payload    = True,
              with_vectors    = False,
         )
    )
    if not result.points:
         yield _sse({"type": "error","message":"No documents uploaded yet. Please upload a file first."})
         return
    citation : List= []
    context_parts: List = [] 

    for hit in result.points:
         p = hit.payload
         citation.append({
              "file_name": p["file_name"],
              "page_number": p["page_number"],
              "chunk_index": p["chunk_index"],
              "chunk_text": p["chunk_text"],
              "relevancy_score": round(hit.score, 4),
              "doc_id": p["doc_id"],
              "is_table": p.get("is_table", False),
         })
         context_parts.append(
              f"[source: {p['file_name']},{p['page_number']}]\n{p['chunk_text']}"
         )
    # Send citations immediately — frontend renders them before the answer starts
    yield _sse({"type": "citations", "data": citation})

    context = "\n\n---\n\n".join(context_parts)
    prompt = ChatPromptTemplate.from_template(
         """You are a precise document analyst. Answer the question using ONLY the context below.
Do NOT mention file names or page numbers in your answer — those are shown separately as citations.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""
    )
    chain = prompt | llm | StrOutputParser()

    async for token in chain.astream({"context": context, "question": question}):
         if token:
              yield _sse({"type": "token", "content": token})
    yield _sse({"type": "done"})

def list_documents(client: QdrantClient, collection_name: str) -> list:
     """Scroll Qdrant and return one entry per document (not per chunk)."""
     # Guard: if collection doesn't exist, return empty list
     if not collection_exists(client, collection_name):
          return[]
     seen = {}
     offset = None
     while True:
          records, next_offset = client.scroll(
               collection_name = collection_name,
               limit           = 100,
               offset          = offset,
               with_payload    = True,
               with_vectors    = False,

        )      
          for record in records:
            p = record.payload
            doc_id = p.get("doc_id", "unknown")

            if doc_id not in seen:
                 seen[doc_id] = {
                      "doc_id": doc_id,
                      "file_name": p.get("file_name", "unknown"),
                      "file_type": p.get("file_type", "unknown"),
                      "total_pages": p.get("total_pages", 0),
                      "upload_timestamp": p.get("upload_timestamp", ""),
                      "total_chunks":  0,
                      "status" : "ready",
                 }
            seen[doc_id]["total_chunks"] += 1

          if next_offset is None:
            break
          offset = next_offset
        
     return list(seen.values())
          
             
def delete_indexed_document(doc_id: str, client: QdrantClient, collection_name: str) -> int:
    """
    Delete every chunk in Qdrant that belongs to this doc_id.
    Returns the number of points deleted (0 if doc_id not found).
    Filtering by doc_id works because we created a keyword payload index in ensure_collection().
    """
    # Guard: if collection doesn't exist, nothing to delete
    if not collection_exists(client, collection_name):
        return 0

    # Filter: match all points where payload.doc_id == doc_id
    filt = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])

    # Count first so we can return how many were removed
    count_result = client.count(collection_name=collection_name, count_filter=filt)
    n = count_result.count

    if n > 0:
        client.delete(collection_name=collection_name, points_selector=filt)

    return n
