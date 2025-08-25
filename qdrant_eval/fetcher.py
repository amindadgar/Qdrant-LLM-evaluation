from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import json
import logging
from qdrant_client import QdrantClient
from llama_index.core import Document
from tc_hivemind_backend.db.qdrant import QdrantSingleton


logger = logging.getLogger(__name__)


class QdrantDocumentFetcher:
    def __init__(self, client: Optional[QdrantClient] = None) -> None:
        self.client = client or QdrantSingleton.get_instance().get_client()

    def fetch_documents(
        self,
        collection_name: str,
        batch_size: int = 1024,
        limit: Optional[int] = None,
        text_key_candidates: Sequence[str] = ("text", "page_content", "content"),
        metadata_key_candidates: Sequence[str] = ("metadata",),
    ) -> List[Document]:
        docs: List[Document] = []
        next_page = None
        fetched = 0

        while True:
            points, next_page = self.client.scroll(
                collection_name=collection_name,
                with_payload=True,
                with_vectors=False,
                limit=batch_size,
                offset=next_page,
            )
            if not points:
                break

            for point in points:
                payload: Dict[str, Any] = point.payload or {}
                text: Optional[str] = None
                meta: Dict[str, Any] = {}

                for key in text_key_candidates:
                    value = payload.get(key)
                    if isinstance(value, str) and value.strip():
                        text = value
                        break

                if text is None and isinstance(payload.get("_node_content"), str):
                    try:
                        node = json.loads(payload["_node_content"])  # type: ignore[arg-type]
                        candidate = node.get("text") or node.get("content")
                        if isinstance(candidate, str) and candidate.strip():
                            text = candidate
                        if isinstance(node.get("metadata"), dict):
                            meta.update(node["metadata"])  # type: ignore[index]
                    except Exception:
                        pass

                for mk in metadata_key_candidates:
                    meta_value = payload.get(mk)
                    if isinstance(meta_value, dict):
                        meta.update(meta_value)

                skip_keys = set(text_key_candidates) | set(metadata_key_candidates) | {"_node_content"}
                for k, v in payload.items():
                    if k not in skip_keys:
                        meta[k] = v

                if text:
                    doc_id = payload.get("doc_id") or payload.get("document_id") or payload.get("ref_doc_id")
                    if doc_id:
                        docs.append(Document(text=text, metadata=meta, doc_id=str(doc_id)))
                    else:
                        docs.append(Document(text=text, metadata=meta))

                fetched += 1
                if limit is not None and fetched >= limit:
                    return docs

            if next_page is None:
                break

        logger.info(
            "Qdrant fetch completed: collection=%s, visited_points=%d, extracted_documents=%d",
            collection_name,
            fetched,
            len(docs),
        )

        return docs


