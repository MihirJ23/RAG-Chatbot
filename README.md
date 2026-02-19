# U.S. Constitution RAG Chatbot

A production-quality Retrieval-Augmented Generation (RAG) pipeline that answers natural language questions about the U.S. Constitution and all 27 Amendments. Built with LlamaIndex, ChromaDB, and OpenAI GPT-4o, with hybrid retrieval and RAGAS-based evaluation.

**Document corpus:** Full text of the U.S. Constitution (1787), Bill of Rights (1791), and Amendments XI–XXVII (1795–1992) — sourced from the National Archives (public domain).

## Example Questions

- *"What does the First Amendment protect?"*
- *"How does a bill become a law if the President vetoes it?"*
- *"Which amendment abolished slavery, and when was it ratified?"*
- *"What are the minimum age requirements for Representatives, Senators, and the President?"*
- *"Under what circumstances can habeas corpus be suspended?"*

## Features

- **Hybrid Retrieval** — Combines dense vector search with BM25 sparse retrieval for better results than vector-only approaches, especially on clause-specific legal text
- **Source Citations** — Every answer includes the specific constitutional passages retrieved
- **Suggested Questions** — Sidebar with 15 pre-loaded questions organised by topic (Rights, Government Branches, Constitutional Mechanics)
- **RAGAS Evaluation** — 20-question eval set with manually written ground-truth answers covering the Constitution and all amendments
- **Streamlit UI** — Clean chat interface with conversation history and passage previews

## Tech Stack

| Layer | Tool |
|---|---|
| Orchestration | LlamaIndex |
| LLM | OpenAI GPT-4o |
| Embeddings | text-embedding-3-small |
| Vector DB | ChromaDB |
| Evaluation | RAGAS |
| Frontend | Streamlit |
| Hosting | Hugging Face Spaces |

## Project Structure

```
rag-chatbot/
├── data/
│   └── us_constitution.txt     # Full Constitution + all 27 Amendments (public domain)
├── chroma_db/                  # Auto-generated vector store (gitignored)
├── storage/                    # Auto-generated LlamaIndex storage (gitignored)
├── app.py                      # Streamlit frontend with suggested questions UI
├── ingest.py                   # Document ingestion and chunking pipeline
├── query_engine.py             # Hybrid retrieval engine
├── evaluate.py                 # RAGAS evaluation suite
├── eval_dataset.json           # 20 real Q&A pairs for evaluation
├── config.py                   # Centralized configuration
├── requirements.txt
├── .env.example
└── README.md
```

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/rag-chatbot
cd rag-chatbot
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Ingest the document

```bash
python ingest.py
```

This processes `data/us_constitution.txt`, splits it into 512-token chunks with 50-token overlap, generates embeddings using `text-embedding-3-small`, and stores them in ChromaDB. Takes ~30 seconds.

### 4. Run the chatbot

```bash
streamlit run app.py
```

### 5. Run evaluation

```bash
python evaluate.py
```

Runs all 20 questions through the pipeline and reports RAGAS scores. Results saved to `eval_results.json`.

## Evaluation Dataset

The `eval_dataset.json` file contains 20 manually authored question/answer pairs covering:

- Individual rights (Amendments I–X)
- Structural provisions (Articles I–VII)
- Post-Civil War amendments (XIII, XIV, XV)
- Voting rights (XIX, XXIV, XXVI)
- Presidential succession and term limits (XXII, XXV)
- Legislative mechanics (veto override, amendment process)

## Configuration

Edit `config.py` to tune:

| Parameter | Default | Effect |
|---|---|---|
| `CHUNK_SIZE` | 512 | Tokens per chunk — smaller = more precise retrieval |
| `CHUNK_OVERLAP` | 50 | Token overlap between chunks |
| `SIMILARITY_TOP_K` | 5 | Chunks retrieved per query |
| `USE_HYBRID_SEARCH` | True | Vector + BM25 vs vector-only |
| `LLM_MODEL` | gpt-4o | Swap to gpt-4o-mini to reduce costs |

## Deploying to Hugging Face Spaces

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces) — select **Streamlit** as the SDK
2. Push this repo to the Space
3. Add `OPENAI_API_KEY` as a **Secret** in the Space settings (never hardcode keys)
4. The `data/` folder and `eval_dataset.json` are committed to the repo, so the index will build on first run

## Resume Bullets

> Built an end-to-end RAG pipeline using LlamaIndex, ChromaDB, and OpenAI GPT-4o to enable natural language Q&A over the U.S. Constitution and all 27 Amendments

> Implemented hybrid retrieval combining dense vector search with BM25 sparse retrieval, improving retrieval precision on clause-specific constitutional text

> Evaluated pipeline quality using RAGAS on a 20-question manually authored test set, reporting faithfulness, answer relevancy, and context precision scores

> Deployed Streamlit application to Hugging Face Spaces with 15 pre-loaded suggested questions, source citation display, and conversation history

## Skills Demonstrated

`Python` `LlamaIndex` `OpenAI API` `ChromaDB` `Vector Embeddings` `RAG` `Hybrid Search` `RAGAS` `Streamlit` `Hugging Face` `Prompt Engineering`
