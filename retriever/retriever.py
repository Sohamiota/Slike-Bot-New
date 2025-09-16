import asyncio
import math
import uuid
from typing import List, Dict, Any, Optional, Tuple, Union

try:
    import numpy as np
    _HAS_NUMPY = True
except Exception:
    _HAS_NUMPY = False

DocLike = Union[Tuple[str, Dict[str, Any], List[float]], Dict[str, Any], object]

class Retriever:
    def __init__(self, store):
        self.store = store

    @staticmethod
    def _cosine_sim(a: List[float], b: List[float]) -> float:
        if _HAS_NUMPY:
            a_np = np.array(a, dtype=float); b_np = np.array(b, dtype=float)
            denom = (np.linalg.norm(a_np) * np.linalg.norm(b_np)) + 1e-12
            return float(np.dot(a_np, b_np) / denom)
        dot = sum(x*y for x, y in zip(a, b))
        na = math.sqrt(sum(x*x for x in a))
        nb = math.sqrt(sum(x*x for x in b))
        return float(dot / (na * nb + 1e-12))

    @staticmethod
    def _normalize_doc(item: DocLike) -> Dict[str, Any]:
        out = {"doc_id": None, "text": None, "text_snippet": None, "metadata": {}, "embedding": None}
        if isinstance(item, (list, tuple)):
            out["text"], out["metadata"], out["embedding"] = item[0], item[1], item[2]
            if len(item) >= 4:
                out["doc_id"] = item[3]
        elif isinstance(item, dict):
            out["text"] = item.get("text") or ""
            out["metadata"] = item.get("metadata") or {}
            out["embedding"] = item.get("embedding")
            out["text_snippet"] = item.get("text_snippet") or (out["text"][:300] if out["text"] else None)
            out["doc_id"] = item.get("doc_id") or item.get("id")
        else:
            out["text"] = getattr(item, "text", "") or ""
            out["metadata"] = getattr(item, "metadata", {}) or {}
            out["embedding"] = getattr(item, "embedding", None)
            out["text_snippet"] = getattr(item, "text_snippet", None) or (out["text"][:300] if out["text"] else None)
            out["doc_id"] = getattr(item, "doc_id", None) or getattr(item, "id", None)
        if out["doc_id"] is None:
            out["doc_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, out["text"][:200])) if out["text"] else str(uuid.uuid4())
        if out["text_snippet"] is None and out["text"]:
            out["text_snippet"] = out["text"][:300]
        return out

    def _apply_filters(self, doc_meta: Dict[str, Any], metadata_filters: Optional[Dict[str, Any]]) -> bool:
        if not metadata_filters:
            return True
        for k, v in metadata_filters.items():
            if k == "tags":
                doc_tags = doc_meta.get("tags") or []
                if not set(v).intersection(set(doc_tags)):
                    return False
            else:
                val = doc_meta.get(k)
                if val is None:
                    return False
                if isinstance(v, list):
                    if val not in v:
                        return False
                else:
                    if str(val) != str(v):
                        return False
        return True

    async def retrieve(self, query_embedding: List[float], top_k: int = 5, metadata_filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        get_all = getattr(self.store, "get_all", None)
        if get_all is None:
            raise AttributeError("Store must implement get_all()")
        raw_items = await get_all() if asyncio.iscoroutinefunction(get_all) else get_all()
        results = []
        for item in raw_items:
            try:
                norm = self._normalize_doc(item)
            except Exception:
                continue
            if not self._apply_filters(norm.get("metadata", {}), metadata_filters):
                continue
            emb = norm.get("embedding")
            if not emb:
                continue
            sim = self._cosine_sim(query_embedding, emb)
            results.append({
                "doc_id": norm["doc_id"],
                "text": norm["text"],
                "text_snippet": norm["text_snippet"],
                "metadata": norm["metadata"],
                "similarity": float(sim)
            })
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]
