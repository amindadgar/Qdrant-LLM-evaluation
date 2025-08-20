from service import TestsetGeneratorServiceSingleCollection


if __name__ == "__main__":
    service = TestsetGeneratorServiceSingleCollection()
    _, merged_docs, testset = service.generate_from_qdrant(
        collection_name="6579c364f1120850414e0dc5_65b18d9b5f88faae22760e97_summary",
        testset_size=5,
        fetch_batch_size=512,
        fetch_limit=400,
        min_tokens_per_merged=120,
    )
    print("merged docs", len(merged_docs))
    df = testset.to_pandas()
    df.to_csv("testset.csv", index=False)
    print(df.head())