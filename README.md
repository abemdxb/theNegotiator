# theNegotiator

A testbed for evaluating RAG retrieval strategies, built around a question-answering assistant for
sales, procurement and personal negotiations. The question it asks: **how much does chunking
strategy change retrieval quality on the same corpus and the same queries?**

Built in late 2023 with LangChain, OpenAI embeddings, Pinecone and Arize Phoenix.

## How it works

1. **Corpus.** Three negotiation sources (a textbook, a practitioner guide and a research paper),
   cited in [REFERENCES.md](REFERENCES.md). They aren't included in this repo.
2. **Chunking grid.** `multiple_chunk_strategy.py` splits the corpus with LangChain's
   `RecursiveCharacterTextSplitter` at every combination of chunk size (256, 300, 400, 512) and
   overlap (10, 20). It embeds each chunk with `text-embedding-ada-002` and loads each strategy
   into its own Pinecone namespace.
3. **Queries.** 50 synthetic negotiation questions generated with GPT-4
   ([workingfiles/queries.json](workingfiles/queries.json)), for example *"What should I do when a
   sales opponent uses a highball/lowball tactic?"*
4. **Retrieval and tracing.** Each query runs against every namespace (top-2 retrieval), and the
   retriever spans are traced in Arize Phoenix.
5. **LLM-as-judge evaluation.** GPT-4 labels each retrieved chunk as relevant or irrelevant to the
   query. Precision@1 and precision@2 are computed for each strategy. Query and corpus embeddings
   are also centered and explored in Phoenix to look for clusters with poor retrieval.

## Results (pilot run)

From [workingfiles/final_evals.pq](workingfiles/final_evals.pq): 5 queries × 8 strategies.

| Chunk size / overlap | Precision@1 | Precision@2 |
|---|---|---|
| 256 / 10 | 0.40 | 0.70 |
| 256 / 20 | 0.40 | 0.50 |
| **300 / 10** | **0.80** | **0.80** |
| 300 / 20 | 0.60 | 0.60 |
| **400 / 10** | **0.80** | **0.80** |
| 400 / 20 | 0.40 | 0.40 |
| 512 / 10 | 0.60 | 0.70 |
| 512 / 20 | 0.60 | 0.40 |

Mid-sized chunks (300 to 400 characters) with low overlap did best, and higher overlap didn't
help. With only 5 queries per strategy this is directional, not significant.

## What I'd do next

- Run the full 50-query set and report confidence intervals.
- Add recall@K, MRR and latency percentiles (p50/p90/p95). These are stubbed in the notebook.
- Check the LLM judge against a small set of hand labels before trusting it.
- Compare against semantic and structure-aware chunking, not just fixed sizes.

## Repo layout

| Path | What it is |
|---|---|
| `Testing_RAG_Strategies_Chunking_Strategies v2.ipynb` | End-to-end notebook: setup, indexing, retrieval, evals |
| `multiple_chunk_strategy.py` | Builds one Pinecone namespace per chunking strategy (used by the notebook) |
| `multiple_chunk_strategy_v3.py` | Variant that skips the combined `knowledge_db.pq` when merging outputs |
| `build_negotiation_pdf_index_langchain_pinecone.py` | Original single-strategy indexer |
| `workingfiles/` | Queries, Phoenix spans and evaluation outputs |

## Running it

Put your own copies of the source documents in a local `test/` folder (git-ignored), then set
these environment variables: `OPENAI_API_KEY`, `YOUR_PINECONE_API_KEY`,
`YOUR_PINECONE_ENVIRONMENT`, `YOUR_PINECONE_INDEX_NAME`, `DOC_PATH`, `OUTPUT_PARQUET_PATH`,
`CHUNK_TYPES`, `CHUNK_SIZES` and `CHUNK_OVERLAPS`. Then run the notebook top to bottom. It
targets the late-2023 APIs (`openai==0.28.1` and `pinecone-client` v2), so pin those versions.

The retrieval wrapper classes and the evaluation prompt are adapted from Arize's Pinecone search
and retrieval tutorial.
