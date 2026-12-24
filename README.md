# AdaptiveRAG


### An Adaptive, Context-Aware Retrieval-Augmented Generation Framework

AdaptiveRAG is an experimental Retrieval-Augmented Generation (RAG) framework designed to investigate, implement, and evaluate techniques that improve the quality, relevance, and efficiency of information retrieval.

Rather than relying on a single retrieval strategy, the project explores how different retrieval techniques address specific limitations of conventional RAG pipelines.

The primary objective is to understand not only how these techniques work, but also **why they are needed, what problems they solve, and whether they produce measurable improvements.**

---

## Objectives

- Understand the limitations of conventional RAG systems.
- Explore semantic and lexical information retrieval.
- Investigate contextual information loss during document chunking.
- Implement hybrid retrieval and reranking techniques.
- Explore query transformation strategies.
- Evaluate retrieval quality through controlled experiments.
- Investigate adaptive retrieval strategies that balance relevance, latency, and computational cost.

## Architecture

The planned architecture consists of the following stages:

1. **Document Ingestion** – Load and preprocess documents.
2. **Chunking** – Divide documents into manageable text segments.
3. **Contextual Retrieval** – Enrich individual chunks with document-level context.
4. **Query Transformation** – Improve query representation using rewriting, multi-query generation, HyDE, and step-back prompting.
5. **Hybrid Retrieval** – Combine semantic search and keyword-based retrieval.
6. **Rank Fusion** – Merge results using Reciprocal Rank Fusion (RRF).
7. **Reranking** – Refine candidate relevance using a Cross-Encoder.
8. **Context Assembly** – Select and organize evidence for generation.
9. **Grounded Generation** – Generate answers using retrieved evidence.
10. **Evaluation** – Measure retrieval quality, answer quality, latency, and cost.

## Current Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| LLM API | Groq |
| LLM Model | openai/gpt-oss-20b |
| Configuration | Python dotenv |

## Implemented Features

- [x] Fixed-size chunking
- [x] Recursive character chunking
- [x] Sentence-based chunking
- [x] Local embedding generation
- [x] Persistent vector storage using ChromaDB
- [x] Semantic retrieval
- [x] BM25 keyword retrieval
- [x] Hybrid retrieval
- [x] Reciprocal Rank Fusion
- [x] Cross-Encoder reranking
- [ ] Contextual Retrieval
- [ ] Contextual Embeddings
- [ ] Contextual BM25
- [ ] Query Rewriting
- [ ] Multi-Query Retrieval
- [ ] Hypothetical Document Embeddings (HyDE)
- [ ] Step-Back Prompting
- [ ] Grounded Answer Generation
- [ ] Retrieval Evaluation Framework
- [ ] Adaptive Retrieval Strategy

*Features will be marked complete after implementation and testing.*

## Experimental Approach

A central part of AdaptiveRAG is its experimental methodology.

Each new technique will be investigated through a controlled process:

1. Identify a limitation in the existing pipeline.
2. Form a hypothesis about the cause of the problem.
3. Investigate the underlying retrieval mechanism.
4. Implement a potential solution.
5. Run experiments using consistent datasets and queries.
6. Compare the results against the baseline.
7. Record observations, limitations, and conclusions.

### Evaluation Metrics

The project will investigate the following metrics:

- **Recall@K:** Measures whether relevant documents appear in the top K retrieved results.
- **Precision@K:** Measures the proportion of relevant results among the top K.
- **MRR:** Measures the ranking position of the first relevant result.
- **nDCG@K:** Measures the quality of the overall ranking.
- **Latency:** Measures retrieval and generation time.
- **Faithfulness:** Evaluates whether generated answers are supported by retrieved evidence.

## Project Structure

```text
AdaptiveRAG/
│
├── data/
│   ├── documents.py
│   └── contextualized_chunks.json
│
├── src/
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── keyword_search.py
│   ├── hybrid_search.py
│   ├── reranking.py
│   └── contextual_retrieval.py
│
├── experiments/
│   └── README.md
│
├── evaluation/
│   └── README.md
│
├── tests/
│
├── app.py
├── build_vector_db.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*The structure represents the intended organization and will evolve as the project develops.*

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AdaptiveRAG.git
cd AdaptiveRAG
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Run the project

The execution commands and application workflow will be documented as the pipeline develops.

## Research Direction

AdaptiveRAG aims to investigate an important question:

**Can retrieval strategies be selected or adapted according to the nature of a query and the retrieval challenges it presents, rather than applying every available technique to every query?**

The investigation will focus on retrieval effectiveness, computational overhead, and the trade-offs between answer quality and system efficiency.

The project will also maintain controlled experiments and comparative evaluations to understand the contribution of individual techniques.

## Project Status

<em>Active development — Experimental and research-oriented project.</em>

This project is being developed incrementally, with an emphasis on first-principles understanding, reproducible experiments, and evidence-based evaluation.

## Author

**Mridul Bhardwaz**

- GitHub: [@mri-hslr](https://github.com/mri-hslr)

