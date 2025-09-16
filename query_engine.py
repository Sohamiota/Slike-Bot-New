# query_engine.py
from typing import List, Dict, Any, Optional

class QueryEngine:
    def __init__(self, retriever, aggregator, prompt_builder, llm_client):
        self.retriever = retriever
        self.aggregator = aggregator
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client

    async def run(self, user_message: str, query_embedding, top_k: int = 3, metadata_filters: Optional[Dict[str, Any]] = None, system_message: str = "You are Slike-AI assistant. Use the context when answering."):
        results = await self.retriever.retrieve(query_embedding, top_k=top_k, metadata_filters=metadata_filters)
        merged = self.aggregator.aggregate(results)
        prompt = self.prompt_builder.build(system_message, user_message, merged)
        llm_res = await self.llm_client.generate(prompt)
        return {"answer": llm_res.get("text"), "sources": merged, "prompt": prompt}
