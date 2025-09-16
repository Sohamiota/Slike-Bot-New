from typing import List, Dict, Any
import uuid

class Aggregator:
    def aggregate(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: Dict[str, Dict[str, Any]] = {}
        for d in docs:
            doc_id = d.get("doc_id") or d.get("id") or None
            if doc_id is None:
                doc_id = str(uuid.uuid4())
            sim = float(d.get("similarity", 0.0))
            entry = {
                "doc_id": doc_id,
                "text": d.get("text") or d.get("text_snippet") or "",
                "text_snippet": d.get("text_snippet") or (d.get("text") or "")[:300],
                "metadata": d.get("metadata") or {},
                "similarity": sim
            }
            if doc_id not in seen or sim > seen[doc_id]["similarity"]:
                seen[doc_id] = entry
        merged = list(seen.values())
        merged.sort(key=lambda x: x["similarity"], reverse=True)
        return merged
