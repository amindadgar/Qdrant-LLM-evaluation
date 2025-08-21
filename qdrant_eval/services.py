from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Iterable, List, Optional, Sequence, Tuple
import logging
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.testset import TestsetGenerator
from llama_index.core import Document

from .fetcher import QdrantDocumentFetcher
from .utils import filter_documents_from_date
from .merging import LlamaIndexDocumentMerger, HybridLlamaIndexDocumentBuilder


logger = logging.getLogger(__name__)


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
        from_date: Optional[datetime] = None,
    ) -> Tuple[List[Document], List[Document], Any]:
        fetcher = QdrantDocumentFetcher()
        docs = fetcher.fetch_documents(
            collection_name=collection_name,
            batch_size=fetch_batch_size,
            limit=fetch_limit,
        )
        if not docs:
            raise RuntimeError(f"No documents found in Qdrant collection '{collection_name}'")

        if from_date is not None:
            if not isinstance(from_date, datetime):
                raise TypeError("from_date must be a datetime instance")
            docs = filter_documents_from_date(docs, date_key="date", from_date_dt=from_date)

        logger.info(
            "Single generator: collection=%s, documents_after_filter=%d",
            collection_name,
            len(docs),
        )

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
        from_date: Optional[datetime] = None,
    ) -> Tuple[List[Document], List[Document], List[Document], Any]:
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

        if from_date is not None:
            if not isinstance(from_date, datetime):
                raise TypeError("from_date must be a datetime instance")
            summary_docs = filter_documents_from_date(summary_docs, date_key=summary_date_key, from_date_dt=from_date)
            raw_docs = filter_documents_from_date(raw_docs, date_key=raw_date_key, from_date_dt=from_date)

        logger.info(
            "Hybrid generator: summary_docs=%d, raw_docs=%d (post-filter)",
            len(summary_docs),
            len(raw_docs),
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


