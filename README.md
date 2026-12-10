# German tutor eval

Does retrieval over German textbooks, and a memory of the learner's past mistakes, make small local language models better German tutors? This repo builds a local tutor (retrieval over textbook pages plus a learner memory) and tests it honestly on held-out exercises. Every number comes with a confidence interval, and weak or negative results are reported as they are.

**Status:** build finished (tag `v0.1-build-complete`). Evaluation is in progress, so there are no results yet.

## Conditions

| Code | What the model gets |
| --- | --- |
| C0 | the question only (model alone) |
| C1 | the question plus the top-k textbook chunks |
| C2 | C1 plus the 3 most relevant learner memories |

Models: gemma3:4b and qwen3:4b (more on a rented GPU). Embeddings: bge-m3. All through Ollama, temperature 0, seed 42.

## What is in the repo

- `src/ingest.py`, `chunk.py`, `embed_index.py`, `retrieve.py`: PDF to pages to chunks to a ChromaDB index to search.
- `src/tutor.py`: command-line tutor (`--no-rag` for C0, default C1, `--memory` for C2).
- `src/memory.py`: stores short facts about the learner between sessions, merges near-duplicates, forgets on request.
- `src/app.py`: optional local chat interface with vocabulary and notes (`pip install gradio`).
- `src/smoke.py`: 5 questions through all three conditions with a real model.
- `eval/questions_public.jsonl`: 55 original grammar questions (A2 and B1) written for this project.
- `tests/`: unit tests that need no model (`python -m pytest tests -q`).

## Run it on your own books

You need Python 3.12, Git, [Ollama](https://ollama.com) and (for scanned PDFs) Tesseract with the German language data.

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull bge-m3
ollama pull gemma3:4b
```

Put your own PDFs in `data/raw/books/<LEVEL>/` (A1 to C1; answer keys in `data/raw/solutions/<LEVEL>/`, other material in `data/raw/extra/`). Then:

```
python src\ingest.py
python src\chunk.py
python src\embed_index.py
python src\tutor.py --model gemma3:4b --level A2
```

The embedding step takes about two hours on a laptop CPU with a few thousand chunks.

## Copyright

No book content is published here: no PDFs, page text, chunks, embeddings, answer keys or textbook-derived questions. The `data/`, `index/` and `logs/` folders are git-ignored. Only code, aggregate results and the original public questions are included. See `THIRD_PARTY.md` for the licences of the tools and models used.

## Known limits

- One learner, one set of textbooks, small local models: the results do not generalise.
- The test set is small, so the confidence intervals are wide.
- The memory merge threshold (0.85) was measured on only a few sentence pairs.

## Licence

MIT. See `LICENSE`.
