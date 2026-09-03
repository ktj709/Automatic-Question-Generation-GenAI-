# GenAI Concepts Used in This Project

This document summarizes all the core Generative AI and ML concepts used in the **Automatic Question Generation** project and where they appear in the codebase.

---

## 1. Large Language Models (LLMs)

**Files:** `app.py`, `table_extractor.py`, `test.py`

- Uses **Gemini 3.5 Flash** (`gemini-3.5-flash`) through `ChatGoogleGenerativeAI` (LangChain wrapper) as the main LLM.
- Typical responsibilities:
  - Answering questions using retrieved document chunks (QA chain).
  - Generating multiple‑choice questions (MCQs) from text context.
  - Summarizing tables into human‑readable performance summaries.
- Implemented via prompt engineering:
  - Custom prompts define instructions, context, and output format.
  - Example: QA prompt includes `Context`, `Question`, and `Answer` sections.

---

## 2. Retrieval‑Augmented Generation (RAG)

**Files:** `app.py`, `reranker.py`, `faiss_index/`

RAG combines information retrieval with LLM generation so answers are grounded in project PDFs.

Pipeline steps:

1. **Document Loading**
   - `pdfplumber` reads PDF files and extracts page text.

2. **Text Chunking**
   - `RecursiveCharacterTextSplitter` splits long text into overlapping chunks.
   - Chunk size and overlap are tuned (e.g., 1500 chars, 300 overlap) to balance context and retrieval granularity.

3. **Embeddings**
   - Uses **HuggingFaceEmbeddings** / **SentenceTransformer** model `all-MiniLM-L6-v2`.
   - Converts text chunks and queries into dense vectors (sentence embeddings).

4. **Vector Store (FAISS)**
   - `FAISS.from_texts(...)` builds a vector index from chunk embeddings.
   - Saved locally in the `faiss_index/` folder for reuse.

5. **Similarity Search**
   - `db.similarity_search(query, k=...)` retrieves top‑k chunks most similar to the query.

6. **LLM QA Chain**
   - `load_qa_chain(llm, chain_type="stuff", prompt=...)` feeds retrieved chunks plus the question to the LLM.
   - The LLM generates a grounded answer based only on this context.

---

## 3. Embeddings & Semantic Similarity

**Files:** `app.py`, `eval.py`, `ragadeep.py`, `reranker.py`

### Sentence Embeddings

- Model: `all-MiniLM-L6-v2` (Sentence Transformers / HuggingFaceEmbeddings).
- Purpose:
  - For **retrieval**: map chunks and queries into the same vector space.
  - For **evaluation**: measure semantic similarity between question, answer, contexts, and reference answers.

### Similarity Measure (Cosine Similarity)

- Computes how close two embedding vectors are.
- High cosine similarity ⇒ texts are semantically related.
- Used in evaluation metrics (e.g., context precision, recall, faithfulness, answer correctness).

---

## 4. Reranking with Cross‑Encoders

**Files:** `reranker.py`, called from `app.py`

Two‑stage retrieval:

1. **Initial Retrieval (Bi‑Encoder)**
   - FAISS + embeddings provide a fast top‑k candidate set.

2. **Reranking (Cross‑Encoder)**
   - Model: `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`.
   - Takes `(query, passage)` pairs and outputs a single relevance score for each pair.
   - The top candidates from FAISS are re‑scored and sorted.
   - Final top‑k reranked chunks are passed to the LLM, improving context quality.

Conceptually:
- **Bi‑encoder**: encodes query and passages separately (fast, scalable).
- **Cross‑encoder**: encodes them jointly (slower, but more accurate ranking).

---

## 5. Classical IR: TF‑IDF & Cosine Similarity

**Files:** `eval.py`, `ragadeep.py`

- **TF‑IDF** (Term Frequency–Inverse Document Frequency):
  - Represents documents as sparse vectors based on word frequencies.
  - Downweights common words, upweights rare but informative ones.
- **Cosine Similarity** on TF‑IDF vectors:
  - Measures lexical similarity between two texts.
- In this project:
  - Used as a fallback when sentence‑transformer models are unavailable.
  - Provides a simple baseline for semantic similarity in evaluation.

---

## 6. Text Evaluation Metrics (ROUGE & Custom Scores)

**Files:** `eval.py`, `ragadeep.py`

### ROUGE

- Uses `rouge_score` library with `rouge1`, `rouge2`, and `rougeL`:
  - **ROUGE‑1**: unigram (word) overlap.
  - **ROUGE‑2**: bigram overlap.
  - **ROUGE‑L**: longest common subsequence.
- Captures how much the generated answer overlaps with the reference answer.

### Custom Evaluation Metrics

The `LocalQAEvaluator` defines four key metrics for QA/RAG quality:

1. **Context Precision**
   - Fraction of contexts that are semantically relevant to the question or answer.
   - Uses embedding‑based similarity.

2. **Context Recall**
   - Measures how well combined contexts cover the reference answer.
   - Similarity between reference answer and concatenated contexts.

3. **Faithfulness**
   - Checks whether the generated answer is grounded in the provided contexts.
   - Similarity between answer and concatenated contexts (hallucination detector).

4. **Answer Correctness**
   - Blends semantic similarity and ROUGE scores:
     - `final_score = 0.6 * semantic_similarity + 0.4 * ROUGE_average`.

These metrics allow **local, offline evaluation** of QA outputs without calling any external LLM API.

---

## 7. Multimodal Vision–Language Model (BLIP)

**Files:** `table_extractor.py`

- Model: `BlipProcessor` and `BlipForConditionalGeneration` from `Salesforce/blip-image-captioning-base`.
- Task: **image captioning** from PDF images.
- Workflow:
  - Extract images from PDFs (e.g., charts, figures).
  - Use BLIP to generate natural‑language captions describing each image.
- This is a local **vision–language** GenAI model (no external API) that enables multimodal understanding.

---

## 8. LLM‑Based Table Summarization

**Files:** `table_extractor.py`

- Tables are extracted as structured data via `pdfplumber` and converted to Markdown.
- `summarize_table_with_llm(llm, table_markdown)` builds a prompt instructing the LLM to:
  - Analyze student performance.
  - Provide grouped insights by subject and student.
  - Output a Markdown‑formatted summary.
- This is an example of using LLMs for **structured data interpretation and narrative generation**.

---

## 9. End‑to‑End Pipeline Overview

High‑level flow for the main RAG + QA system:

1. **Input PDFs** → text + tables + images via `pdfplumber`.
2. **Chunk Text** → `RecursiveCharacterTextSplitter`.
3. **Index Chunks** → `HuggingFaceEmbeddings` + `FAISS` vector store.
4. **Query** → similarity search to get candidate chunks.
5. **Rerank** → `CrossEncoder` reranks candidates.
6. **Answer Generation** → Gemini Pro LLM with a custom QA prompt.
7. **MCQ Generation** → LLM generates multiple‑choice questions from context.
8. **Table Summaries & Captions** → LLM + BLIP for structured and visual data.
9. **Offline Evaluation** → Sentence‑transformer, TF‑IDF, ROUGE‑based metrics.

This combination of LLMs, embeddings, vector search, reranking, and local evaluation constitutes the core GenAI stack for your **Automatic Question Generation** project.
