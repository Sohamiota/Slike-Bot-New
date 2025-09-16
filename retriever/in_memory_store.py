import os
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    LANGCHAIN_AVAILABLE = True
except Exception:
    LANGCHAIN_AVAILABLE = False

try:
    import numpy as np
except Exception:
    np = None

EMBED_DIM = 1536

def _stub_embedding(text: str, dim: int = EMBED_DIM) -> List[float]:
    if np is None:
        vec = [float((hash(text) >> i) & 0xFF)/255.0 for i in range(dim)]
        s = sum(x*x for x in vec) ** 0.5 + 1e-12
        return [x/s for x in vec]
    rng = np.random.RandomState(abs(hash(text)) % (2**32))
    v = rng.normal(size=dim).astype(float)
    v = v / (np.linalg.norm(v) + 1e-12)
    return v.tolist()

class InMemoryStore:
    def __init__(self, openai_client: Optional[Any] = None):
        self.docs_text: List[str] = []
        self.docs_meta: List[Dict[str, Any]] = []
        self.embeddings: List[List[float]] = []
        self.openai_client = openai_client

    def add_document(self, text: str, metadata: Dict[str, Any], embedding: Optional[List[float]] = None):
        if embedding is None:
            embedding = self._embed_text(text)
        self.docs_text.append(text)
        self.docs_meta.append(metadata)
        self.embeddings.append(embedding)

    def add(self, text: str, metadata: Dict[str, Any]):
        self.add_document(text, metadata, None)

    def get_all(self):
        out = []
        for i, (t, m, e) in enumerate(zip(self.docs_text, self.docs_meta, self.embeddings)):
            doc_id = m.get("doc_id") or f"local-{i}"
            out.append((t, m, e, doc_id))
        return out

    def _embed_text(self, text: str) -> List[float]:
        if self.openai_client:
            try:
                resp = self.openai_client.embeddings.create(model="text-embedding-3-small", input=text)
                return [item.embedding for item in resp.data][0]
            except Exception as e:
                print(f"Warning: OpenAI embedding failed: {e}. Using stub embedding.")
                return _stub_embedding(text)
        return _stub_embedding(text)

    def _find_pdf_files(self) -> List[Path]:
        """Find all PDF files in common locations"""
        current_dir = Path.cwd()
        script_dir = Path(__file__).parent
        parent_dir = script_dir.parent
        
        search_dirs = [current_dir, script_dir, parent_dir]
        pdf_files = []
        
        for search_dir in search_dirs:
            try:
                for pdf_file in search_dir.glob("*.pdf"):
                    pdf_files.append(pdf_file)
            except Exception:
                continue
                
        return pdf_files

    def _find_pdf_path(self, pdf_filename: str) -> Path:
        """Find PDF file with enhanced search"""
        current_dir = Path.cwd()
        script_dir = Path(__file__).parent
        parent_dir = script_dir.parent
        
        # Try exact filename first
        possible_paths = [
            Path(pdf_filename),
            current_dir / pdf_filename,
            script_dir / pdf_filename,
            parent_dir / pdf_filename,
        ]
        
        for path in possible_paths:
            if path.exists() and path.is_file():
                return path
    
        print(f"PDF '{pdf_filename}' not found. Searching for any PDF files...")
        pdf_files = self._find_pdf_files()
        
        if pdf_files:
            print("Found PDF files:")
            for i, pdf in enumerate(pdf_files):
                print(f"  {i+1}. {pdf.name} at {pdf}")
        
            selected_pdf = pdf_files[0]
            print(f"Using: {selected_pdf}")
            return selected_pdf
        
        print("No PDF files found in any location.")
        print("Searched directories:")
        for path in [current_dir, script_dir, parent_dir]:
            print(f"  - {path}")
        
        raise FileNotFoundError(f"No PDF files found. Please place a PDF file in one of the searched directories.")

    def add_pdf(self,
                pdf_path: Optional[str] = None,
                chunk_size: int = 1000,
                chunk_overlap: int = 200,
                metadata: Optional[Dict[str, Any]] = None):
        
        if not LANGCHAIN_AVAILABLE:
            raise RuntimeError("LangChain not installed. Install with `pip install langchain langchain-community`")

        pdf_filename = pdf_path or "Live Streaming Platform User Guide.pdf"
        
        try:
            actual_path = self._find_pdf_path(pdf_filename)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return
        
        metadata = metadata or {}
        print(f"Loading PDF: {actual_path}")
        
        try:
            loader = PyPDFLoader(str(actual_path))
            pages = loader.load()
            
            if not pages:
                print("Warning: No pages loaded from PDF")
                return
            
            print(f"Loaded {len(pages)} pages from PDF")
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            documents = splitter.split_documents(pages)
            
            print(f"Split into {len(documents)} chunks")
            
            chunks_added = 0
            
            for doc_idx, document in enumerate(documents):
                chunk_text = document.page_content
                page_num = document.metadata.get("page", 0)
                
                if chunk_text and chunk_text.strip():
                    chunk_meta = dict(metadata)
                    chunk_meta.update({
                        "source_file": actual_path.name,
                        "page": page_num + 1,
                        "chunk_index": doc_idx,
                        "project": metadata.get("project", "slike"),
                        "doc_id": f"{actual_path.name}#p{page_num + 1}:c{doc_idx}",
                        "text_snippet": chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
                    })
                    
                    self.add_document(chunk_text, chunk_meta)
                    chunks_added += 1
            
            print(f"Successfully added {chunks_added} chunks from PDF")
            
            if chunks_added == 0:
                print("Warning: No text content was extracted from the PDF")
                
        except Exception as e:
            print(f"Error processing PDF: {e}")
            raise

if __name__ == "__main__":
    print("=== PDF File Debug ===")
    store = InMemoryStore()
    
    current_dir = Path.cwd()
    script_dir = Path(__file__).parent
    
    print(f"Current directory: {current_dir}")
    print(f"Script directory: {script_dir}")
    
    pdf_files = store._find_pdf_files()
    if pdf_files:
        print(f"Found {len(pdf_files)} PDF files:")
        for pdf in pdf_files:
            print(f"  - {pdf}")
    else:
        print("No PDF files found")
    
    print("\n=== Testing PDF Loading ===")
    try:
        store.add_pdf()
        print(f"Success! Loaded {len(store.docs_text)} chunks")
        if store.docs_text:
            print(f"Sample chunk: {store.docs_text[0][:150]}...")
            print(f"Sample metadata: {store.docs_meta[0]}")
    except Exception as e:
        print(f"Error: {e}")