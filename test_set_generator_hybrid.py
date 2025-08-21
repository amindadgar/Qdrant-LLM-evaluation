import logging
from service import TestsetGeneratorServiceHybridCollections
from datetime import datetime

logging.basicConfig(level=logging.INFO)


if __name__ == "__main__":
    service = TestsetGeneratorServiceHybridCollections()
    summary_docs, raw_docs, hybrid_docs, testset = service.generate_from_qdrant_hybrid(
        collection_base_name="6579c364f1120850414e0dc5_65b18d9b5f88faae22760e97",
        testset_size=100,
        fetch_batch_size=512,
        fetch_limit_summary=200,
        fetch_limit_raw=1000,
        min_tokens_per_merged=120,
        date_margin_days=7,
        from_date=datetime(2025, 1, 1),
        # Optional advanced filters:
        # group_keys=("ref_doc_id", "document_id", "doc_id"),
        # summary_date_key="date",
        # raw_date_key="date",
        # summary_filter_key="summary_type",
        # summary_filter_value="weekly",
        # max_raw_docs_per_summary=10,
    )
    print("summary docs", len(summary_docs))
    print("raw docs", len(raw_docs))
    print("hybrid docs", len(hybrid_docs))
    df = testset.to_pandas()
    df.to_csv("testset_hybrid.csv", index=False)
    print(df.head())
