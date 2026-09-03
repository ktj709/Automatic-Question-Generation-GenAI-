# 🧠 Document Intelligence & Automatic Question Generation System

[![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1+-1C3C3C?style=flat&logo=chainlink&logoColor=white)](https://python.langchain.com/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-3.5%20Flash-4285F4?style=flat&logo=google&logoColor=white)](https://ai.google.dev/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)

An end-to-end **Document Intelligence & RAG (Retrieval-Augmented Generation)** system built with Streamlit. This application processes multi-modal PDF documents (text, extracted data tables, and embedded images), builds a vectorized knowledge base, performs cross-encoder re-ranking, generates grounded Q&A and multiple-choice questions (MCQs), and provides real-time memory profiling alongside a local evaluation suite.

---

## 🚀 Key Features

* 📄 **Multi-Modal Document Ingestion:** Extracts text via `pdfplumber`, parses structural tables, and generates descriptive captions for embedded images using **BLIP**.
* 🔍 **RAG Pipeline & FAISS Vector Search:** Splits documents into intelligent overlapping chunks and indexes them using dense sentence embeddings (`all-MiniLM-L6-v2`) in a local **FAISS** vector store.
* 🎯 **Cross-Encoder Re-Ranking:** Re-ranks initial vector retrieval results using a Cross-Encoder to optimize context precision before passing data to the LLM.
* 🤖 **Factual Q&A & MCQ Generation:** Leverages **Gemini 3.5 Flash** for grounded question answering and customizable multiple-choice question (MCQ) generation.
* 📊 **Comprehensive Local Evaluation Suite:** Computes ROUGE-1/2/L, BERTScore, semantic similarity, and DeepEval metric breakdowns (`eval.py` & `ragadeep.py`).
* 🧠 **Real-Time Memory & Runtime Profiling:** Monitors process memory (RAM usage, leak detection, object tracking) using `psutil`, `tracemalloc`, and `pympler`.

---

## 🤖 Models & Technical Stack

| Layer / Task | Model / Tool Used | Implementation Details |
| :--- | :--- | :--- |
| **Primary LLM** | `gemini-3.5-flash` | Question Answering, MCQ Generation, and Table Summarization via `langchain_google_genai` |
| **Sentence Embeddings** | `all-MiniLM-L6-v2` | Dense vector embedding of document chunks via `HuggingFaceEmbeddings` / `SentenceTransformer` |
| **Vector Store** | `FAISS` | Local vector indexing and similarity search (`faiss_index/`) |
| **Cross-Encoder Reranker** | Cross-Encoder (Sentence Transformers) | Context re-ranking in `reranker.py` for high-precision chunk selection |
| **Image Captioning** | `Salesforce/blip-image-captioning-base` | Captions embedded PDF figures/images in `table_extractor.py` |
| **Evaluation Suite** | `ROUGE`, `BERTScore`, `DeepEval` | Automated reference-based NLP metrics (`eval.py`, `ragadeep.py`) |
| **Profiling & Monitoring** | `psutil`, `tracemalloc`, `pympler` | Real-time memory snapshotting, leak detection, and memory profiling |
| **Frontend Framework** | `Streamlit` | Interactive UI with real-time sidebar performance telemetry |

---

## 📁 File Structure

```text
├── app.py                   # Main Streamlit application (PDF RAG, Q&A, MCQ Gen & Profiling)
├── table_extractor.py       # Table extraction & BLIP image captioning pipeline
├── reranker.py              # Cross-Encoder re-ranking module for vector search results
├── eval.py                  # Evaluation dashboard (ROUGE, BERTScore, Semantic metrics)
├── ragadeep.py              # Advanced evaluation suite with readability & LLM metrics
├── captiontest.py           # Utility test for image extraction and BLIP captioning
├── test_table_summary.py    # Test suite for tabular data summarization
├── test.py                  # Test utility for Gemini LLM connectivity
├── GENAI_concepts.md        # Technical breakdown of GenAI & RAG concepts used
├── requirements.txt         # Python package dependencies
├── packages.txt             # OS-level system dependencies (poppler-utils)
├── .env.example             # Template for API credentials
└── README.md                # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Prerequisites
* **Python 3.10+** installed on your system.
* **Poppler** (for PDF image rendering):
  * **Linux:** `sudo apt-get install -y poppler-utils`
  * **Windows:** Download Poppler binaries (or use included `poppler-24.08.0`) and ensure path is configured.

### 2. Clone Repository & Install Dependencies
```bash
git clone https://github.com/ktj709/Automatic-Question-Generation-GenAI-.git
cd Automatic-Question-Generation-GenAI-

# Create a virtual environment (recommended)
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install Python packages
pip install -r requirements.txt
```

### 3. Configure API Credentials
Create a `.env` file in the root directory and add your Google Gemini API key:
```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

---

## ▶️ How to Run

### 🧠 1. Main Application (RAG, Q&A & MCQ Generation)
Run the primary Streamlit interface to process PDFs, interact with the LLM, generate MCQs, and monitor live memory stats:
```bash
streamlit run app.py
```
* **Workflow:**
  1. Upload one or multiple PDF files in the sidebar.
  2. Click **"Process PDFs"** to trigger text extraction, BLIP image captioning, chunking, and FAISS vector indexing.
  3. Ask questions in the Q&A tab or switch to the **MCQ Generation** tab to auto-generate multiple-choice questions.
  4. Expand the **Memory Telemetry** section to view memory usage graphs and profiler logs.

### 📊 2. Evaluation Suite Dashboard
Run the evaluation application to measure quality against reference answers:
```bash
streamlit run eval.py
```

### 🧮 3. Deep Evaluation & Interpretability Suite
Run advanced LLM-based evaluation metrics:
```bash
streamlit run ragadeep.py
```

---

## 📊 Benchmark & Reference Files
* `Book1.xlsx` and `complexity.png` are provided in the repository as reference datasets and baseline benchmark comparisons for the evaluation pipeline.

---

## 📜 License
This project is licensed under the MIT License.





