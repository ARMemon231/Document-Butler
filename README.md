# Document Butler

A full-stack RAG (Retrieval-Augmented Generation) application featuring a FastAPI backend for document indexing and Q&A, paired with a Next.js frontend that provides a modern web interface with drag-and-drop uploads, real-time document status, and cited answers with clickable source references.

## Features
- **Modern Next.js Frontend**: Sleek dashboard using TailwindCSS and Lucide icons.
- **FastAPI Backend**: Fast, high-performance API endpoint handlers.
- **Qdrant Vector Database**: Full support for storing and searching document embedding vectors.
- **Smart Chunking**: Preserves tables and layout structure of files.
- **Streaming Q&A with Citations**: Stream responses token-by-token alongside clickable source citations.

## Setup Instructions

### Backend Setup
1. Navigate to the backend directory:
   ```bash
   cd Backend
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and fill in your API credentials:
   ```bash
   cp .env.example .env
   ```
5. Start the backend server:
   ```bash
   uvicorn main:app --reload --port 8000
   ```

### Frontend Setup
1. Navigate to the frontend directory:
   ```bash
   cd frontend-next
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start the Next.js development server:
   ```bash
   npm run dev
   ```
4. Open [http://localhost:3000](http://localhost:3000) in your browser.
