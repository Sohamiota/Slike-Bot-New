import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Dict, Any

from retriever.in_memory_store import InMemoryStore
from retriever.retriever import Retriever
from retriever.aggregator import Aggregator
from llm.prompt_builder import PromptBuilder
from query_engine import QueryEngine

try:
    from utils import count_tokens
except Exception:
    def count_tokens(s: str) -> int:
        return len(s.split()) 

load_dotenv()
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))

if USE_OPENAI:
    from openai import OpenAI
    _openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def embed_texts(texts: List[str]) -> List[List[float]]:
        resp = _openai_client.embeddings.create(model="text-embedding-3-small", input=texts)
        try:
            return [item.embedding for item in resp.data]
        except Exception:
            return [item["embedding"] for item in resp["data"]]

    def chat_completion(prompt: str) -> str:
        resp = _openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are Slike-AI assistant. Answer concisely using provided context."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
            temperature=0.2,
        )
        try:
            return resp.choices[0].message.content
        except Exception:
            try:
                return resp.choices[0]["message"]["content"]
            except Exception:
                return str(resp)
else:
    import numpy as np
    def embed_texts(texts: List[str]) -> List[List[float]]:
        out=[]
        for t in texts:
            rng = np.random.RandomState(abs(hash(t)) % (2**32))
            v = rng.normal(size=1536).astype(float)
            v = v / (np.linalg.norm(v) + 1e-12)
            out.append(v.tolist())
        return out
    async def chat_completion_async(prompt: str) -> str:
        await asyncio.sleep(0.02)
        return f"(mock) Answer generated from prompt length {len(prompt)}"
    def chat_completion(prompt: str) -> str:
        return asyncio.get_event_loop().run_until_complete(chat_completion_async(prompt))

openai_client = None
if USE_OPENAI:
    from openai import OpenAI
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

print("Initializing document store...")
store = InMemoryStore(openai_client)
PDF_PATH = os.getenv("SLIKE_PDF_PATH")
pdf_loaded = False

if PDF_PATH and os.path.exists(PDF_PATH):
    print(f"Loading PDF from environment variable: {PDF_PATH}")
    try:
        store.add_pdf(PDF_PATH, metadata={"project":"slike"})
        pdf_loaded = True
        print(f"Successfully loaded PDF from {PDF_PATH}")
    except Exception as e:
        print(f"Failed to load PDF from environment path: {e}")

if not pdf_loaded:
    default_pdf = "Live Streaming Platform User Guide.pdf"
    current_dir = Path.cwd()
    pdf_path = current_dir / default_pdf
    
    print(f"Looking for PDF at: {pdf_path}")
    print(f"PDF exists check: {pdf_path.exists()}")
    print(f"PDF is_file check: {pdf_path.is_file()}")
    
    try:
        print("Attempting to load PDF using store.add_pdf()...")
        store.add_pdf(default_pdf, metadata={"project":"slike"})
        pdf_loaded = True
        print(f"Successfully loaded PDF: {default_pdf}")
    except Exception as e:
        print(f"Failed to load PDF {default_pdf}: {e}")
        
        try:
            print(f"Trying with full path: {str(pdf_path)}")
            store.add_pdf(str(pdf_path), metadata={"project":"slike"})
            pdf_loaded = True
            print(f"Successfully loaded PDF with full path")
        except Exception as e2:
            print(f"Also failed with full path: {e2}")

if not pdf_loaded:
    print("PDF not loaded, using sample documents...")
    sample_docs = [
        ("Slike is a live streaming platform loved by gamers.", {"source":"review1","project":"slike"}),
        ("The platform supports interactive audience engagement.", {"source":"review2","project":"slike"}),
        ("Ingest PDFs by chunking text and computing embeddings for each chunk.", {"source":"docs","project":"slike"})
    ]
    for txt, meta in sample_docs:
        store.add(txt, meta)
else:
    print(f"Document store initialized with {len(store.docs_text)} chunks from PDF")

retriever = Retriever(store)
aggregator = Aggregator()
prompt_builder = PromptBuilder()

class LLMWrap:
    async def generate(self, prompt: str) -> Dict[str, Any]:
        text = chat_completion(prompt)
        return {"text": text, "meta": {}}

llm_client = LLMWrap()
engine = QueryEngine(retriever, aggregator, prompt_builder, llm_client)

async def answer_once(question: str, top_k: int = 3, metadata_filters: Dict[str,Any] = None):
    q_emb = embed_texts([question])[0]
    res = await engine.run(question, q_emb, top_k=top_k, metadata_filters=metadata_filters)
    return res

def run_cli():
    print("Slike bot (in-memory) — type 'q' to quit")
    print(f"Loaded {len(store.docs_text)} documents/chunks")
    
    try:
        while True:
            q = input("\nAsk your question (q to quit): ").strip()
            if not q or q.lower() == "q":
                break
            res = asyncio.run(answer_once(q, top_k=3, metadata_filters={"project":"slike"}))
            print("\n===== Answer =====")
            print(res["answer"])
            print("\n===== Sources =====")
            for s in res["sources"]:
                snippet = s.get("text_snippet") or s.get("text") or ""
                print(f"- {s.get('doc_id','<id?>')} (score={s.get('similarity',0):.3f}): {snippet[:200]}")
            if res.get("prompt"):
                print(f"\nToken usage (approx): {count_tokens(res['prompt'])}")
    except KeyboardInterrupt:
        print("\nExiting.")

if __name__ == "__main__":
    run_cli()