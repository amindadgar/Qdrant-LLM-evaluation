from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from llama_index.core import Document
from .utils import approx_tokens, parse_metadata_date


class LlamaIndexDocumentMerger:
    def __init__(self, min_tokens_per_merged: int = 120, separator: str = "\n\n") -> None:
        self.min_tokens_per_merged = min_tokens_per_merged
        self.separator = separator

    @staticmethod
    def _parse_date_safe(value: Any) -> datetime:
        return parse_metadata_date(value)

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

            if approx_tokens(merged_text) < self.min_tokens_per_merged:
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
        return parse_metadata_date(value)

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
        filtered_summaries: List[Document] = []
        for doc in summary_documents:
            if summary_filter_key is not None:
                meta_val = (doc.metadata or {}).get(summary_filter_key)
                if summary_filter_value is not None and meta_val != summary_filter_value:
                    continue
            filtered_summaries.append(doc)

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

        def raw_order_key(x: Document) -> Tuple[datetime, int, int]:
            date_val = self._parse_date_safe((x.metadata or {}).get(raw_date_key))  # type: ignore[assignment]
            start_idx = getattr(x, "start_char_idx", 0) or 0
            text_len = len((x.get_text() or ""))
            return (date_val, start_idx, text_len)

        for lst in raw_by_group.values():
            lst.sort(key=raw_order_key)
        raw_all.sort(key=raw_order_key)

        merged_documents: List[Document] = []
        for sdoc in filtered_summaries:
            s_meta = sdoc.metadata or {}
            s_text = (sdoc.get_text() or "").strip()
            if not s_text:
                continue

            s_date = self._parse_date_safe(s_meta.get(summary_date_key))  # type: ignore[arg-type]
            s_gid = resolve_group_id(sdoc)

            candidates = raw_by_group.get(s_gid, raw_all)

            def within_margin(r: Document) -> bool:
                r_date = self._parse_date_safe((r.metadata or {}).get(raw_date_key))  # type: ignore[assignment]
                if s_date == datetime.min or r_date == datetime.min:
                    return True
                return abs((r_date - s_date).total_seconds()) <= self.date_margin.total_seconds()

            near_raw = [r for r in candidates if within_margin(r)]
            if not near_raw:
                near_raw = candidates

            near_raw.sort(key=raw_order_key)
            if max_raw_docs_per_summary is not None and max_raw_docs_per_summary >= 0:
                near_raw = near_raw[: max_raw_docs_per_summary]

            raw_texts = [x.get_text() for x in near_raw if (x.get_text() or "").strip()]
            merged_text = self.separator.join([s_text] + raw_texts).strip()
            if not merged_text:
                continue

            if approx_tokens(merged_text) < self.min_tokens_per_merged:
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


