# Qdrant-LLM-evaluation

Generate evaluation test sets for RAG from Qdrant.

## Requirements

- Python 3.10+
- OpenAI API key
- Qdrant endpoint access

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Environment

Set via `.env` or shell:

- `OPENAI_API_KEY`
- `QDRANT_URL` (e.g., `http://localhost:6333`)
- `QDRANT_API_KEY` (omit for local/no-auth)

## Quick start

- Single-collection:

```bash
python test_set_generator.py
```

- Hybrid (summary + raw collections):

```bash
python test_set_generator_hybrid.py
```

## Data assumptions (Qdrant payload)

- Text = first non-empty of `text` | `page_content` | `content`; else parse `_node_content` JSON for `text`/`content`.
- Metadata = `metadata` plus remaining payload keys (excluding text keys and `_node_content`).
- `doc_id` = first of `doc_id` | `document_id` | `ref_doc_id` when present.

## API (programmatic)

- `TestsetGeneratorServiceSingleCollection.generate_from_qdrant(collection_name, testset_size=5, fetch_batch_size=512, fetch_limit=400, min_tokens_per_merged=120)`
  - Merges docs by group (`ref_doc_id` | `document_id` | `doc_id`), sorts by `date` → `start_char_idx` → length, concatenates with `\n\n`, filters by token threshold, then generates a testset.

- `TestsetGeneratorServiceHybridCollections.generate_from_qdrant_hybrid(collection_base_name, testset_size=5, fetch_batch_size=512, fetch_limit_summary=400, fetch_limit_raw=1200, min_tokens_per_merged=120, date_margin_days=14, group_keys=(...), summary_date_key="date", raw_date_key="date", summary_filter_key=None, summary_filter_value=None, max_raw_docs_per_summary=None)`
  - Starts from `<base>_summary`, attaches near-in-time raw docs (±`date_margin_days`) preferably from the same group, builds hybrids, filters by token threshold, then generates a testset.

Change models by constructor args (defaults: `gpt-4o-mini`, `text-embedding-3-small`).

```python
from service import TestsetGeneratorServiceSingleCollection
svc = TestsetGeneratorServiceSingleCollection(
    llm_model="gpt-4o-mini", embedding_model="text-embedding-3-small"
)
_, merged_docs, testset = svc.generate_from_qdrant("<collection>", testset_size=20)
testset.to_pandas().to_csv("testset.csv", index=False)
```

## Outputs

- CSVs written by the example scripts (`testset.csv`, `testset_hybrid.csv`).
- Functions return tuples of fetched/merged `Document`s and the RAGAS testset.

## Troubleshooting

- No docs: check collection names and Qdrant connectivity/creds.
- OpenAI errors: set `OPENAI_API_KEY`, lower `testset_size` if rate-limited.
- Too few merged/hybrid docs: increase `fetch_limit` or lower `min_tokens_per_merged`.

## Files

- `service.py`: core services
- `test_set_generator.py`: single-collection example
- `test_set_generator_hybrid.py`: hybrid example
