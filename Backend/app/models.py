# models.py — Pydantic models that define the shape of every API request and response.
# FastAPI reads these classes and:
#   1. Validates incoming data automatically (wrong type → 422 error before your code runs)
#   2. Generates the Swagger /docs UI automatically (no extra work needed)
# You already know Pydantic from LangGraph's TypedDict — same idea, but for HTTP.

from typing import List, Optional
from pydantic import BaseModel, Field


# ── What a single source reference looks like ─────────────────────────────────

class Citation(BaseModel):
    """One source chunk used to generate the answer. Contains everything needed
    for the frontend to open the exact location in the original document."""
    file_name: str         # Original filename
    page_number: int       # 1-indexed page number
    chunk_index: int       # Position of this chunk within the document
    chunk_text: str        # The exact text excerpt that was used
    relevance_score: float # Cosine similarity score (0.0 – 1.0)
    doc_id: str            # Used by frontend to fetch /files/{doc_id}/markdown
    is_table: bool= False  # True if this chunk is a table (smart chunking result)

# ── /query request and response ───────────────────────────────────────────────

class QueryRequest(BaseModel):
    """What the user sends when asking a question."""
    question: str                                              # The question to answer
    top_k: int = Field(default=5, ge=1, le=20,  description="Number of chunks to retrieve")               # How many chunks to retrieve (1–20)


class QueryResponse(BaseModel):
    """What we send back: the answer plus every source used to generate it."""
    answer: str                    # The generated answer
    references: List[Citation]    # All chunks used to build the answer


# ── /upload request and response ─────────────────────────────────────────────

class FileUploadResult(BaseModel):
    """Status for a single file in a batch upload."""
    file_name: str              # Original filename
    doc_id: str                 # Unique ID for this file (used in DELETE)
    file_type: str              # Extension without dot
    status: str                 # "indexed" if success, "error" if something went wrong
    message: str
    error: Optional[str] = None # Error message if status == "error"


class UploadResponse(BaseModel):
    """Summary of a batch upload — one FileUploadResult per file."""
    total_files: int                   # How many files were in the request
    successful: int                    # How many were indexed without errors
    failed: int                        # How many failed
    results: List[FileUploadResult]    # Per-file detail


# ── /documents response ───────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    doc_id: str
    file_name: str
    file_type: str
    total_chunks: int
    total_pages: int
    upload_timestamp: str
    status: str = Field(description="'processing' | 'ready' | 'error'")


class DocumentListResponse(BaseModel):
    """Response for GET /documents."""
    documents: List[DocumentInfo]   # One entry per file (not per chunk)
    total: int                      # Total number of indexed files


# ── /documents/{doc_id} DELETE response ──────────────────────────────────────

class DeleteResponse(BaseModel):
    """Confirmation that a document was removed."""
    status : str          # Always "deleted" on success
    doc_id : str          # The ID that was deleted
    message: str

# ── File viewer ──────────────────────────────────────────────────────────
class FileContentResponse(BaseModel):
    """Response for GET /files/{doc_id}/markdown — used by the file viewer."""
    doc_id     : str
    file_name  : str
    file_type  : str
    content    : str     # Full markdown content with <!-- page:N --> markers
    total_pages: int