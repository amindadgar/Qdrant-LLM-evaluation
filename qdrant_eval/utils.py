from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, List
import re
import logging
from llama_index.core import Document


logger = logging.getLogger(__name__)


def approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def parse_metadata_date(value: Any) -> datetime:
    try:
        if value is None:
            return datetime.min
        if isinstance(value, datetime):
            return value
        if isinstance(value, (int, float)):
            ts = float(value)
            if ts > 1e14:
                ts = ts / 1e9
            elif ts > 1e12:
                ts = ts / 1e3
            return datetime.fromtimestamp(ts)
        if isinstance(value, str):
            s = value.strip()
            if not s:
                return datetime.min
            try:
                num = float(s)
                return parse_metadata_date(num)
            except ValueError:
                pass
            if s.endswith("Z"):
                try:
                    return datetime.fromisoformat(s[:-1])
                except Exception:
                    pass
            try:
                return datetime.fromisoformat(s)
            except Exception:
                return datetime.min
        return datetime.min
    except Exception:
        return datetime.min


def filter_documents_from_date(
    documents: Iterable[Document], *, date_key: str, from_date_dt: datetime
) -> List[Document]:
    filtered: List[Document] = []
    for doc in documents:
        meta = doc.metadata or {}
        d = parse_metadata_date(meta.get(date_key))
        if d != datetime.min and d >= from_date_dt:
            filtered.append(doc)
    return filtered


