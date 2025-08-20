from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import json
import re

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from llama_index.core import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.testset import TestsetGenerator
from tc_hivemind_backend.db.qdrant import QdrantSingleton


def _approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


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

        return docs


class LlamaIndexDocumentMerger:
    def __init__(self, min_tokens_per_merged: int = 120, separator: str = "\n\n") -> None:
        self.min_tokens_per_merged = min_tokens_per_merged
        self.separator = separator

    @staticmethod
    def _parse_date_safe(value: Any) -> datetime:
        try:
            return datetime.fromisoformat(value)
        except Exception:
            return datetime.min

    def merge(
        self,
        documents: Iterable[Document],
        group_keys: Sequence[str] = ("ref_doc_id", "document_id", "doc_id"),
    ) -> List[Document]:
        groups: Dict[str, List[Document]] = defaultdict(list)
        for doc in documents:
            metadata = doc.metadata or {}
            group_id: Optional[str] = None
            for key in group_keys:
                if key in metadata and metadata[key]:
                    group_id = str(metadata[key])
                    break
            if group_id is None:
                group_id = getattr(doc, "doc_id", None) or getattr(doc, "id_", None) or f"ad-hoc-{id(doc)}"
            groups[group_id].append(doc)

        merged_documents: List[Document] = []
        for group_id, items in groups.items():
            def ordering_key(x: Document) -> Tuple[datetime, int, int]:
                meta_date = (x.metadata or {}).get("date")  # type: ignore[assignment]
                date_value = self._parse_date_safe(meta_date)
                start_idx = getattr(x, "start_char_idx", 0) or 0
                text_len = len((x.get_text() or ""))
                return (date_value, start_idx, text_len)

            items.sort(key=ordering_key)

            texts = [x.get_text() for x in items if (x.get_text() or "").strip()]
            merged_text = self.separator.join(texts).strip()
            if not merged_text:
                continue

            merged_meta: Dict[str, Any] = {}
            for x in items:
                if x.metadata:
                    merged_meta.update(x.metadata)
            merged_meta["source_ids"] = [getattr(x, "id_", None) or getattr(x, "doc_id", None) for x in items]

            if _approx_tokens(merged_text) < self.min_tokens_per_merged:
                continue

            merged_documents.append(
                Document(text=merged_text, metadata=merged_meta, doc_id=str(group_id))
            )

        return merged_documents


class HybridLlamaIndexDocumentBuilder:
    def __init__(
        self,
        min_tokens_per_merged: int = 120,
        separator: str = "\n\n",
        date_margin: timedelta = timedelta(days=14),
    ) -> None:
        self.min_tokens_per_merged = min_tokens_per_merged
        self.separator = separator
        self.date_margin = date_margin

    @staticmethod
    def _parse_date_safe(value: Any) -> datetime:
        try:
            return datetime.fromisoformat(value)
        except Exception:
            return datetime.min

    def build(
        self,
        summary_documents: Iterable[Document],
        raw_documents: Iterable[Document],
        group_keys: Sequence[str] = ("ref_doc_id", "document_id", "doc_id"),
        summary_date_key: str = "date",
        raw_date_key: str = "date",
        summary_filter_key: Optional[str] = None,
        summary_filter_value: Optional[str] = None,
        max_raw_docs_per_summary: Optional[int] = None,
    ) -> List[Document]:
        # Optional filtering on summaries (e.g., by summary type)
        filtered_summaries: List[Document] = []
        for doc in summary_documents:
            if summary_filter_key is not None:
                meta_val = (doc.metadata or {}).get(summary_filter_key)
                if summary_filter_value is not None and meta_val != summary_filter_value:
                    continue
            filtered_summaries.append(doc)

        # Index raw docs by group id (if any)
        raw_by_group: Dict[str, List[Document]] = defaultdict(list)
        raw_all: List[Document] = []

        def resolve_group_id(doc: Document) -> Optional[str]:
            metadata = doc.metadata or {}
            for key in group_keys:
                if key in metadata and metadata[key]:
                    return str(metadata[key])
            return getattr(doc, "doc_id", None) or getattr(doc, "id_", None)

        for rdoc in raw_documents:
            raw_all.append(rdoc)
            gid = resolve_group_id(rdoc)
            if gid:
                raw_by_group[gid].append(rdoc)

        # Sort raw doc lists by date for deterministic selection
        def raw_order_key(x: Document) -> Tuple[datetime, int, int]:
            date_val = self._parse_date_safe((x.metadata or {}).get(raw_date_key))  # type: ignore[assignment]
            start_idx = getattr(x, "start_char_idx", 0) or 0
            text_len = len((x.get_text() or ""))
            return (date_val, start_idx, text_len)

        for lst in raw_by_group.values():
            lst.sort(key=raw_order_key)
        raw_all.sort(key=raw_order_key)

        # Build hybrid documents: for each summary, attach nearby raw docs by date (and group when available)
        merged_documents: List[Document] = []
        for sdoc in filtered_summaries:
            s_meta = sdoc.metadata or {}
            s_text = (sdoc.get_text() or "").strip()
            if not s_text:
                continue

            s_date = self._parse_date_safe(s_meta.get(summary_date_key))  # type: ignore[arg-type]
            s_gid = resolve_group_id(sdoc)

            candidates = raw_by_group.get(s_gid, raw_all)

            # Date-based filtering around the summary date if available
            def within_margin(r: Document) -> bool:
                r_date = self._parse_date_safe((r.metadata or {}).get(raw_date_key))  # type: ignore[assignment]
                if s_date == datetime.min or r_date == datetime.min:
                    return True  # If dates are missing, keep as fallback
                return abs((r_date - s_date).total_seconds()) <= self.date_margin.total_seconds()

            near_raw = [r for r in candidates if within_margin(r)]

            # Stability: if nothing near by date, fallback to candidates (still constrained by group)
            if not near_raw:
                near_raw = candidates

            # Keep ordering and optionally limit
            near_raw.sort(key=raw_order_key)
            if max_raw_docs_per_summary is not None and max_raw_docs_per_summary >= 0:
                near_raw = near_raw[: max_raw_docs_per_summary]

            raw_texts = [x.get_text() for x in near_raw if (x.get_text() or "").strip()]
            merged_text = self.separator.join([s_text] + raw_texts).strip()
            if not merged_text:
                continue

            if _approx_tokens(merged_text) < self.min_tokens_per_merged:
                continue

            merged_meta: Dict[str, Any] = {}
            for x in [sdoc] + near_raw:
                if x.metadata:
                    merged_meta.update(x.metadata)
            merged_meta["source_ids"] = [
                getattr(x, "id_", None) or getattr(x, "doc_id", None) for x in [sdoc] + near_raw
            ]
            merged_meta["is_hybrid_source"] = True
            if s_gid:
                merged_meta["matched_group_id"] = s_gid
            s_id = getattr(sdoc, "doc_id", None) or getattr(sdoc, "id_", None)
            if s_id:
                merged_meta["summary_doc_id"] = s_id

            merged_documents.append(
                Document(text=merged_text, metadata=merged_meta, doc_id=(str(s_gid) if s_gid else None))
            )

        return merged_documents


class TestsetGeneratorServiceSingleCollection:
    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        load_dotenv()
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.llm = LangchainLLMWrapper(ChatOpenAI(model=llm_model))
        self.embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=embedding_model))
        self.generator = TestsetGenerator(llm=self.llm, embedding_model=self.embeddings)

    def generate_from_qdrant(
        self,
        collection_name: str,
        testset_size: int = 5,
        fetch_batch_size: int = 512,
        fetch_limit: Optional[int] = 400,
        min_tokens_per_merged: int = 120,
    ) -> Tuple[List[Document], List[Document], Any]:
        """
        Generate a RAG evaluation testset from a single Qdrant collection.

        This method fetches documents from a single collection, merges them into
        larger, chronologically ordered documents per logical group (based on
        metadata keys such as ``ref_doc_id``/``document_id``/``doc_id``), and
        then uses the merged set to generate a testset via RAGAS.

        Parameters
        ----------
        collection_name : str
            Name of the Qdrant collection to read from.
        testset_size : int, default=5
            Number of question–answer pairs to generate.
        fetch_batch_size : int, default=512
            Batch size for paginated Qdrant scroll.
        fetch_limit : int or None, default=400
            Maximum number of points to fetch. If ``None``, fetch all.
        min_tokens_per_merged : int, default=120
            Minimum approximate token count required for a merged document to be
            included in the testset generation pool.

        Returns
        -------
        (list of Document, list of Document, Any)
            Tuple of ``(raw_docs, merged_docs, testset)`` where ``testset`` is the
            object returned by RAGAS ``TestsetGenerator.generate_with_llamaindex_docs``.

        Raises
        ------
        RuntimeError
            If the collection is empty or yields no documents.

        Notes
        -----
        - Grouping defaults to the metadata keys ``("ref_doc_id", "document_id", "doc_id")``.
        - Ordering within a group is primarily by metadata date (``"date"``), then by
          start index and text length.
        """
        fetcher = QdrantDocumentFetcher()
        docs = fetcher.fetch_documents(
            collection_name=collection_name,
            batch_size=fetch_batch_size,
            limit=fetch_limit,
        )
        if not docs:
            raise RuntimeError(f"No documents found in Qdrant collection '{collection_name}'")

        merger = LlamaIndexDocumentMerger(min_tokens_per_merged=min_tokens_per_merged)
        merged_docs = merger.merge(docs)

        testset = self.generator.generate_with_llamaindex_docs(
            documents=merged_docs,
            testset_size=testset_size,
            with_debugging_logs=False,
            raise_exceptions=True,
        )
        return docs, merged_docs, testset


class TestsetGeneratorServiceHybridCollections:
    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        load_dotenv()
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.llm = LangchainLLMWrapper(ChatOpenAI(model=llm_model))
        self.embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=embedding_model))
        self.generator = TestsetGenerator(llm=self.llm, embedding_model=self.embeddings)

    def generate_from_qdrant_hybrid(
        self,
        collection_base_name: str,
        testset_size: int = 5,
        fetch_batch_size: int = 512,
        fetch_limit_summary: Optional[int] = 400,
        fetch_limit_raw: Optional[int] = 1200,
        min_tokens_per_merged: int = 120,
        date_margin_days: int = 14,
        group_keys: Sequence[str] = ("ref_doc_id", "document_id", "doc_id"),
        summary_date_key: str = "date",
        raw_date_key: str = "date",
        summary_filter_key: Optional[str] = None,
        summary_filter_value: Optional[str] = None,
        max_raw_docs_per_summary: Optional[int] = None,
    ) -> Tuple[List[Document], List[Document], List[Document], Any]:
        """
        Generate a RAG evaluation testset using a two-stage hybrid strategy.

        This method emulates the production retrieval: it first considers
        documents from a ``_summary`` collection and then attaches raw documents
        from the base collection that are close in time (within a configurable
        margin) and, when available, share the same logical group id. The merged
        hybrid documents are then used to generate a testset via RAGAS.

        Parameters
        ----------
        collection_base_name : str
            Base name of the Qdrant collection (without the ``_summary`` suffix).
            For example, ``"<community_id>_<platform_id>"``.
        testset_size : int, default=5
            Number of question–answer pairs to generate.
        fetch_batch_size : int, default=512
            Batch size for paginated Qdrant scroll for both collections.
        fetch_limit_summary : int or None, default=400
            Maximum number of summary points to fetch. If ``None``, fetch all.
        fetch_limit_raw : int or None, default=1200
            Maximum number of raw points to fetch. If ``None``, fetch all.
        min_tokens_per_merged : int, default=120
            Minimum approximate token count required for a merged hybrid document.
        date_margin_days : int, default=14
            Temporal window (± days) around a summary document's date to select
            raw documents.
        group_keys : Sequence[str], default=("ref_doc_id", "document_id", "doc_id")
            Metadata keys used to derive the logical group id for pairing.
        summary_date_key : str, default="date"
            Metadata key holding the date in summary documents.
        raw_date_key : str, default="date"
            Metadata key holding the date in raw documents.
        summary_filter_key : str or None, default=None
            Optional metadata key to filter summary documents (e.g., ``"summary_type"``).
        summary_filter_value : str or None, default=None
            If provided, only summaries where ``metadata[summary_filter_key] == value``
            are considered.
        max_raw_docs_per_summary : int or None, default=None
            Cap on the number of raw documents attached to each summary. If ``None``,
            no cap is applied.

        Returns
        -------
        (list of Document, list of Document, list of Document, Any)
            Tuple ``(summary_docs, raw_docs, hybrid_docs, testset)`` where ``testset`` is
            the object returned by RAGAS ``TestsetGenerator.generate_with_llamaindex_docs``.

        Raises
        ------
        RuntimeError
            If either the summary or raw collection is empty, or if no hybrid
            documents can be constructed from the inputs.

        Notes
        -----
        - When dates are missing on either side, the builder falls back to group-only
          matching, and if group is also unavailable, it falls back to a global pool.
        - Each merged hybrid document includes ``metadata['is_hybrid_source'] = True``,
          and, when available, ``'matched_group_id'`` and ``'summary_doc_id'``.
        """
        fetcher = QdrantDocumentFetcher()

        summary_collection_name = f"{collection_base_name}_summary"
        summary_docs = fetcher.fetch_documents(
            collection_name=summary_collection_name,
            batch_size=fetch_batch_size,
            limit=fetch_limit_summary,
        )
        if not summary_docs:
            raise RuntimeError(
                f"No documents found in Qdrant collection '{summary_collection_name}'"
            )

        raw_docs = fetcher.fetch_documents(
            collection_name=collection_base_name,
            batch_size=fetch_batch_size,
            limit=fetch_limit_raw,
        )
        if not raw_docs:
            raise RuntimeError(
                f"No documents found in Qdrant collection '{collection_base_name}'"
            )

        builder = HybridLlamaIndexDocumentBuilder(
            min_tokens_per_merged=min_tokens_per_merged,
            date_margin=timedelta(days=max(0, date_margin_days)),
        )
        hybrid_docs = builder.build(
            summary_documents=summary_docs,
            raw_documents=raw_docs,
            group_keys=group_keys,
            summary_date_key=summary_date_key,
            raw_date_key=raw_date_key,
            summary_filter_key=summary_filter_key,
            summary_filter_value=summary_filter_value,
            max_raw_docs_per_summary=max_raw_docs_per_summary,
        )

        if not hybrid_docs:
            raise RuntimeError("No hybrid documents could be constructed from inputs")

        testset = self.generator.generate_with_llamaindex_docs(
            documents=hybrid_docs,
            testset_size=testset_size,
            with_debugging_logs=False,
            raise_exceptions=True,
        )

        return summary_docs, raw_docs, hybrid_docs, testset
