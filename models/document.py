from typing import Dict, Any, List

class Document:
    def __init__(self, doc_id: str, text: str, metadata: Dict[str, Any], embedding: List[float], tags: List[str]):
        self.doc_id = doc_id
        self.text = text
        self.metadata = metadata
        self.embedding = embedding
        self.tags = tags
