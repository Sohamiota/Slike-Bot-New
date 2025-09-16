from typing import List, Dict, Any

class PromptBuilder:
    """
    Builds the final LLM prompt given:
      - system instructions
      - user question
      - retrieved context
    """

    def build(self, system_message: str, user_message: str, retrieved: List[Dict[str, Any]]) -> str:
        context_lines = []
        for i, r in enumerate(retrieved, start=1):
            snippet = r.get("text_snippet") or (r.get("text") or "")[:300]
            source = (
                r.get("metadata", {}).get("doc_id")
                or r.get("doc_id")
                or r.get("metadata", {}).get("source_file", "<unknown>")
            )
            sim = r.get("similarity")
            score_txt = f" score={sim:.3f}" if sim is not None else ""
            context_lines.append(f"{i}. {snippet} (source: {source}{score_txt})")

        context = "\n".join(context_lines) if context_lines else "(no context found)"

        prompt = f"""{system_message}

CONTEXT (use only this information—cite exact pages when answering):
{context}

QUESTION:
{user_message}

Provide a concise answer based only on the context above. 
If you cannot answer from the given context, say: 
"I don't know — the document doesn't contain that information." 
Include citations in square brackets like [filename#pX] where relevant.
"""
        return prompt