# CISC688 RAG Comparison Project

Two-person NLP course project (Joshua Chelen, Kaycee-Marie Rigor). We compare three QA systems on multi-hop vs. single-hop questions:

1. **No Retrieval** – the LLM answers from its own knowledge
2. **Classic RAG** – one retrieval using the original question
3. **Multi-Hop RAG** – the LLM decomposes the question into sub-queries and retrieves for each

All systems will use the same LLM (Claude Haiku 5.5, `claude-haiku-5-5`) and the same retriever, so query decomposition is the only variable between the two RAG systems.

## Current milestone: midterm (data prep only)

The professor's requirement: *download the corpus for the 300 questions, break it into chunks, and show it is ready for retrieval by the RAG system.*

**No LLM calls are needed for the midterm.** Don't build the RAG systems yet.

### Deliverables
1. `data/questions.jsonl` – the 300 sampled questions
2. `data/chunks.jsonl` – the chunked, deduplicated shared corpus
3. `index/` – FAISS index over chunk embeddings, plus the chunk-ID mapping
4. A demo notebook (`notebooks/midterm_demo.ipynb`) showing corpus stats, example retrievals, and a gold-retrieval sanity check

## Data

Sample **100 questions per group, 300 total**, with a fixed random seed (42) so the sampling is reproducible. Use the **validation** splits.

| Group | Source | Text provided per question |
|---|---|---|
| `nq` (single-hop) | Natural Questions | One full Wikipedia page |
| `bridge` | HotpotQA | 10 paragraphs (2 gold, 8 distractors) |
| `comparison` | HotpotQA | 10 paragraphs (2 gold, 8 distractors) |

**Only short-answer and yes/no questions.** Long-answer-only questions are out of scope.

### HotpotQA
- Hugging Face: `hotpotqa/hotpot_qa`, config `distractor`, split `validation`.
- Filter by `type` (`bridge` / `comparison`), then sample 100 of each.
- `context` holds the 10 paragraphs as titles plus sentence lists. `supporting_facts` gives the titles of the 2 gold paragraphs.
- Comparison questions include yes/no answers. Record the answer type (`short` or `yes_no`).

### Natural Questions
- Hugging Face: `google-research-datasets/natural_questions`, split `validation`.
- **The dataset is very large. Use `streaming=True` and do not download the full thing.**
- Each example has several annotations. Keep an example if any annotation has a non-empty `short_answers` or a `yes_no_answer` other than NONE (-1).
- Store all gold short answers, since several are valid for EM/F1 later.
- **Inspect one raw example first and confirm the field names before writing the filter.** Don't assume the schema.

## Chunking
- **HotpotQA:** each paragraph is one chunk. Join its sentences and prefix the Wikipedia title (`"Title: ...\n..."`).
- **NQ:** use the `top_level` long-answer candidates as paragraph boundaries.
  - Extract only non-HTML tokens and drop candidates under about 10 words.
  - Mark the annotated long-answer candidate as gold.
- **Long chunks:** MiniLM truncates input at 256 word pieces. Split any chunk over about 200 words into sub-chunks, and note how often this happens.
- **Deduplicate:** the same Wikipedia paragraph can appear under several HotpotQA questions. Dedupe by a hash of (title, text), and keep a list of every question each chunk belongs to.

### `chunks.jsonl` schema
```json
{"chunk_id": "...", "parent_id": "...", "title": "...", "text": "...", "source": "hotpotqa|nq",
 "question_ids": ["..."], "gold_for": ["..."]}
```
`parent_id` is the deduped paragraph a chunk came from. Sub-chunks of a split paragraph share it, so "gold paragraph retrieved" means any chunk with that `parent_id` was retrieved.

### `questions.jsonl` schema
```json
{"question_id": "...", "group": "nq|bridge|comparison", "question": "...",
 "answers": ["..."], "answer_type": "short|yes_no", "gold_chunk_ids": ["..."]}
```

## Retrieval index
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, run locally with normalized embeddings.
- Index: FAISS `IndexFlatIP`, which gives cosine similarity on normalized vectors. The corpus is small (a few thousand chunks), so exact search is fine.
- Save the index plus an ordered list mapping each index row to its `chunk_id`.
- Expose `retrieve(query: str, k: int) -> list[chunk]` in `src/retriever.py`. Both RAG systems will reuse it later.

## Midterm demo notebook
1. Counts: questions per group and answer type, total chunks (HotpotQA vs. NQ), and chunks removed by dedupe or split.
2. Chunk length distribution in words.
3. Three to four example queries (at least one per group) with their top-5 retrieved chunks, gold chunks highlighted.
4. Gold-retrieval sanity check using the original question as the query:
   - **HotpotQA:** recall@5 and recall@10 for "both gold paragraphs retrieved" and "at least one retrieved," reported per group.
   - **NQ:** how often the gold candidate appears in the top-k.

## Project layout
```
src/
  load_data.py     # sampling + filtering -> data/questions.jsonl
  chunk.py         # chunking + dedupe -> data/chunks.jsonl
  build_index.py   # embeddings + FAISS -> index/
  retriever.py     # retrieve(query, k)
notebooks/midterm_demo.ipynb
data/  index/      # generated, gitignored
requirements.txt
```
Generated files beyond the deliverables:
- `data/raw/`: source text for the 300 questions saved by `load_data.py`, so `chunk.py` never re-streams NQ.
- `data/chunk_stats.json` and `index/meta.json`: counts that the notebook reads.

Run the scripts from the project root with the `.venv` (Python 3.12).
Dependencies: `datasets`, `sentence-transformers`, `faiss-cpu`, `numpy`, `pandas`, `jupyter`.

## Later milestones (not now)
- Build the three systems on top of `retriever.py`.
- Evaluate with Exact Match and token-level F1 (SQuAD-style normalization), gold-paragraph recall, and tokens/latency per question.
- Report results per group and per answer type.

## Working style
- Build one script at a time, and run each one before moving to the next.
- Briefly explain non-obvious decisions (we're still learning RAG).
- Keep code simple and readable over clever.