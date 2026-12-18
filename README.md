# StudyRoute

## Project Overview

StudyRoute is a study assistant for AI-related questions in Turkish. It combines a supervised topic classifier with retrieval-augmented generation (RAG), a shared Model Context Protocol (MCP) server, and a Streamlit interface.

The project was developed in two stages as part of a university AI course.

- **Project 2** develops and evaluates a five-class topic classifier using traditional machine learning and NLP representations.
- **Project 3 (Full Version)** integrates the selected classifier into a document-grounded question-answering system with GPT-4o-mini and Claude Haiku 5.5.

The classifier routes questions to a topic-specific subset of lecture notes. A second source mode reads an uploaded PDF directly and sends its extracted text to the selected language model.

This repository contains the implementation and experiment scripts. The datasets, trained classifier, course PDFs, document index, reports, and raw evaluation outputs are maintained locally and excluded from version control.

## Key Features

- Turkish question classification across five AI topics
- Group-aware cross-validation and independent test evaluation
- Topic-filtered semantic retrieval from English lecture notes
- Direct question answering over an uploaded, text-readable PDF
- Two LLM providers using the same MCP tools
- Source and page references, predicted topic, confidence, and tool activity in the interface
- Session-scoped MCP connection reuse and cached local resources
- Standalone retrieval metrics and resumable end-to-end evaluation scripts

## System Architecture

```mermaid
flowchart TD
    U["User question, provider and source"] --> UI["Streamlit application"]
    UI --> LLM["GPT-4o-mini or Claude Haiku 5.5"]
    LLM <-->|"Tool requests and results"| C["Persistent MCP client"]
    C <-->|"stdio"| S["FastMCP server"]
    S <-->|"Lecture notes: first"| T["topic_detect"]
    T <--> CL["Project 2 classifier"]
    S <-->|"Lecture notes: then"| R["doc_search"]
    R --> E["Multilingual E5"]
    E --> DB["ChromaDB: topic-filtered top 5"]
    DB --> R
    S <-->|"Uploaded PDF"| P["file_read"]
    P <--> PDF["PyMuPDF: page-labeled text"]
    LLM --> A["Answer and source references"]
    A --> UI
```

The provider client coordinates the tool sequence. For lecture notes, it requires a topic prediction before document search. For uploaded PDFs, it requires direct file reading. Both source paths use the same session-specific MCP connection.

## Tech Stack

| Area | Libraries and models |
| --- | --- |
| Language and runtime | Python 3.12, asyncio |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn, Gensim FastText, joblib |
| Sentence representations | Sentence Transformers, multilingual MiniLM |
| Retrieval | multilingual E5-small, ChromaDB |
| PDF processing | PyMuPDF |
| Tool integration | MCP Python SDK, FastMCP, stdio |
| LLM providers | OpenAI GPT-4o-mini, Anthropic Claude Haiku 5.5 |
| User interface | Streamlit, CSS |
| Configuration and evaluation | python-dotenv, filelock |

## NLP and Machine Learning Pipeline

### Dataset and validation

The development dataset contains 1,000 Turkish questions, with 200 questions per topic.

- Deep learning
- Machine learning
- Optimization
- Search algorithms
- Natural language processing (NLP)

Question normalization and spelling adjustments produced 869 groups. Character-level similarity analysis identified near-duplicate questions, while conflicting labels were retained. StratifiedGroupKFold keeps each group within one side of a split while approximately preserving class proportions.

Five-fold cross-validation uses 800 training questions and 200 validation questions in each fold. Learned feature extractors and scalers are fitted on training data only. A separate 250-question test set contains 50 questions per topic and is reserved for independent evaluation.

### Text representations

| Representation | Implementation |
| --- | --- |
| Word TF-IDF | Unigrams and bigrams, with vocabulary and IDF weights learned from each training fold |
| FastText | Locally trained 100-dimensional skip-gram word embeddings, averaged into one vector per question |
| Sentence-BERT (SBERT) | Pretrained multilingual MiniLM-L12-v2 encoder producing normalized 384-dimensional sentence vectors |
| Hybrid TF-IDF | Word TF-IDF combined with 3–5-character n-grams within word boundaries |

Each baseline representation (TF-IDF, FastText and SBERT) was evaluated with five classifiers: Logistic Regression, RBF-kernel Support Vector Machine (SVM), K-Nearest Neighbors (KNN), Extra Trees and a Multilayer Perceptron (MLP).

The three baseline representations and five classifiers form 15 configurations, yielding 75 classifier fits across five folds. Additional experiments examined regularization, feature scaling and MLP iteration limits. The selected Hybrid TF-IDF + Logistic Regression configuration is exported as a joblib pipeline, including both the text transformation and the classifier.

## RAG and MCP Integration

### Lecture notes

The local knowledge collection contains 12 PDF lecture documents, 334 pages and 617 text chunks. Page-local chunks contain up to 150 words with a 30-word overlap. Each chunk carries an ID, topic, source filename and page number.

The pretrained `intfloat/multilingual-e5-small` encoder uses separate query and passage prefixes and returns normalized 384-dimensional vectors. ChromaDB stores the passages with their embeddings and metadata. Search returns up to five chunks ranked by cosine distance within the predicted topic.

### Shared MCP tools

| Tool | Responsibility |
| --- | --- |
| `topic_detect(question)` | Run the existing classifier and return its topic and maximum class probability |
| `doc_search(query, topic)` | Encode a query and retrieve topic-filtered chunks from ChromaDB |
| `file_read(file_id)` | Extract page-labeled text from a validated session-local PDF |

The OpenAI and Anthropic clients translate their respective tool-call formats into real MCP requests. The returned data is passed back to the selected LLM, which generates the answer with source and page references where supported.

The uploaded-PDF path uses a UUID-based temporary file within a per-session directory. It validates readable PDF content and uses direct text extraction without topic classification or vector search.

### Performance optimization

The initial design started a fresh MCP subprocess for each question, repeating resource initialization. The optimized design retains the subprocess and a dedicated asyncio event loop across Streamlit reruns within a user session. The classifier, embedding encoder and ChromaDB collection remain available in memory.

| Local retrieval measurement | First request | Second request |
| --- | ---: | ---: |
| Fresh MCP subprocess for each request | 15.77 s | 14.65 s |
| Reusable MCP session | 15.39 s | 0.033 s |

These recorded development measurements exclude external LLM calls. The repeated local query returned the same topic and ranked chunks. The observed warm-request improvement mainly reflects avoided initialization costs. Full response time also depends on provider latency and the number of tool-calling rounds.

## Experimental Results

The tables summarize historical local experiments. Raw CSV files are excluded from the public repository.

### Topic classification

The baseline column is the mean macro-F1 over five grouped validation folds. Independent test results use the final settings for each representation-model pairing, so some settings differ from the baseline.

| Representation | Classifier | CV Macro-F1 | Test Accuracy | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| TF-IDF | Logistic Regression | 0.5670 | 0.6040 | 0.5980 |
| TF-IDF | SVM | 0.5512 | 0.5760 | 0.5728 |
| TF-IDF | KNN | 0.4627 | 0.6320 | 0.6308 |
| TF-IDF | Extra Trees | 0.4817 | 0.4120 | 0.3838 |
| TF-IDF | MLP | 0.5465 | 0.6760 | 0.6739 |
| FastText | Logistic Regression | 0.1834 | 0.3320 | 0.2788 |
| FastText | SVM | 0.1520 | 0.2000 | 0.1542 |
| FastText | KNN | 0.4369 | 0.2560 | 0.2242 |
| FastText | Extra Trees | 0.2871 | 0.2040 | 0.1681 |
| FastText | MLP | 0.2019 | 0.2800 | 0.2005 |
| SBERT | Logistic Regression | 0.4985 | 0.7240 | 0.7230 |
| SBERT | SVM | 0.5291 | 0.7400 | 0.7367 |
| SBERT | KNN | 0.4945 | 0.7040 | 0.6999 |
| SBERT | Extra Trees | 0.4852 | 0.7400 | 0.7366 |
| SBERT | MLP | 0.4975 | 0.6640 | 0.6629 |
| **Hybrid TF-IDF** | **Logistic Regression** | **0.5914** | **0.6560** | **0.6427** |

The hybrid configuration reached the highest validation macro-F1 among the recorded trials and was selected before independent testing. SBERT + SVM performed better on the independent test (0.7367 macro-F1 and 74% accuracy). The deployed hybrid classifier was retained to preserve the original model-selection protocol.

### Standalone retrieval

The evaluation dataset contains 50 Turkish questions, ten per topic, each linked to one reference chunk and answer. Standalone retrieval uses the dataset's correct topic, bypassing the classifier and the LLM.

| Topic | Recall@3 | Recall@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| Deep learning | 0.30 | 0.30 | 0.1833 |
| Machine learning | 0.50 | 0.60 | 0.4700 |
| Optimization | 0.70 | 0.70 | 0.4833 |
| Search algorithms | 0.70 | 0.70 | 0.5167 |
| NLP | 0.50 | 0.60 | 0.3417 |
| **Overall** | **0.54** | **0.58** | **0.3990** |

The designated reference chunk appeared in the top five for 29 of 50 questions. Recall measures reference-ID presence within a rank cutoff. MRR rewards relevant chunks retrieved at earlier positions.

### End-to-end question answering

Both providers answered the same 50 questions through the complete lecture-note pipeline. Answer quality was scored on a three-point scale (0 incorrect or missing, 1 partially correct, 2 correct and complete). Scores were drafted with AI assistance and reviewed by the student.

| Metric | GPT-4o-mini | Claude Haiku 5.5 |
| --- | ---: | ---: |
| Completed answers | 50 | 50 |
| Correct and complete | 37 | 38 |
| Partially correct | 4 | 3 |
| Incorrect or missing | 9 | 9 |
| Mean answer score (0–2) | 1.56 | 1.58 |
| Correct topic predictions | 20/50 | 20/50 |
| Mean MCP calls per question | 2.00 | 2.16 |
| Mean total response time | 6.08 s | 6.42 s |

The difference in average answer score is small. Both providers depend on the same upstream topic classifier, which correctly routed 40% of the QA questions. Some correct answers were produced using alternative passages or general knowledge when the reference chunk was missing. Answer correctness therefore provides a different signal from reference-chunk retrieval and source grounding.

## Project Structure

```text
studyroute/
├── app.py
├── workspace.css
├── .streamlit/
├── ml_model.py
├── rag_pipeline.py
├── mcp_server.py
├── llm_client.py
├── evaluate.py
├── studyroute/
│   ├── classification/
│   ├── retrieval/
│   ├── mcp/
│   ├── llm/
│   ├── evaluation/
│   ├── paths.py
│   └── performance.py
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

| Module | Responsibility |
| --- | --- |
| `studyroute/classification/` | Data preparation, representations, grouped validation, classifiers and prediction |
| `studyroute/retrieval/` | PDF processing, chunking, E5 embeddings and ChromaDB |
| `studyroute/mcp/` | FastMCP tools, stdio client and persistent session |
| `studyroute/llm/` | OpenAI and Anthropic tool-calling workflows |
| `studyroute/evaluation/` | Classifier experiments, retrieval benchmarks and resumable answer evaluation |
| `tests/` | Provider integration examples and local performance diagnostics |

Root scripts remain compatible entry points. Package paths are resolved relative to the project root.

## Installation and Usage

### 1. Install dependencies

The reference environment used Python 3.12.10 on Windows. The following PowerShell commands install the pinned dependencies.

```powershell
git clone https://github.com/Senkara/studyroute.git
cd studyroute
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python`. Pretrained embedding models may require internet access for their first download.

### 2. Configure API access

Create a private `.env` from `.env.example` and supply your own API keys for the providers you intend to use.

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

| Variable | Value or purpose |
| --- | --- |
| `OPENAI_API_KEY` | Your OpenAI key |
| `OPENAI_MODEL` | `gpt-4o-mini` |
| `ANTHROPIC_API_KEY` | Your Anthropic key |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` |

### 3. Supply or rebuild the local assets

The source checkout requires additional local assets before the complete system can run. The original datasets and course PDFs are not distributed with this repository.

| Required local path | Contents |
| --- | --- |
| `data/training/ai_konu_dataset.csv` | Turkish training questions with `metin` (question) and `konu` (topic label) columns |
| `data/evaluation/test_dataset.csv` | Independent test with `question` and `topic` columns |
| `models/topic_classifier.joblib` | Trained scikit-learn classification pipeline |
| `docs/<topic>/` | Readable PDFs organized under the five English topic identifiers |
| `data/processed/chunks.json` | Page-local chunks, text and metadata |
| `chroma_db/` | Complete persistent Chroma index and SQLite file |
| `data/evaluation/evaluation_dataset.csv` | QA questions, reference answers and expected chunk IDs (evaluation only) |

Create the output directories before running the experiment scripts.

```powershell
New-Item -ItemType Directory -Force data/training, data/processed, data/evaluation, models, docs, results/project2, results/project3
```

**Classifier.** Place a trusted, compatible copy of the trained pipeline at the documented model path. To rebuild using your own correctly formatted training and independent test datasets, run the following commands.

```powershell
python -m studyroute.classification.data_preparation
python -m studyroute.evaluation.evaluate
python -m studyroute.evaluation.tune_tfidf
python -m studyroute.evaluation.tunes_fasttex
python -m studyroute.evaluation.tune_sbert
python -m studyroute.evaluation.validate_test
python -m studyroute.evaluation.test_evaluation
```

The final script trains and saves the selected pipeline and evaluates all final configurations. The training script expects the original Turkish labels `derin_ogrenme`, `makine_ogrenmesi`, `optimizasyon`, `arama_algoritmalari` and `nlp`. The test labels are `deep_learning`, `machine_learning`, `optimization`, `search_algorithms` and `nlp`. Rebuilding with different data will produce different results. Use only joblib files from a trusted source.

**Lecture notes.** Place legally available, text-readable PDFs into `docs/deep_learning/`, `docs/machine_learning/`, `docs/optimization/`, `docs/search_algorithms/` and `docs/nlp/`. Then generate chunks and the vector index.

```powershell
python rag_pipeline.py
python -m studyroute.retrieval.vector_store
```

This uses the local corpus and caches the E5 encoder. If restoring an existing index on a fresh machine, cache the same embedding model before attempting offline retrieval.

```powershell
python -c "from studyroute.retrieval.embeddings import get_embedding_model; get_embedding_model()"
```

### 4. Launch the interface

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, select a provider and choose either Lecture Notes or Uploaded PDF. The application starts the MCP server internally. Submitting questions through an LLM provider may incur API charges.

### 5. Run evaluation and diagnostics

These commands require the appropriate local data and model or document index. They write output under `results/`. Use a separate working copy for new experiments.

```powershell
# Classifier-only interactive prediction
python -m studyroute.classification.topic_detector

# Local performance comparison using the cached encoder
python -m tests.profile_local --offline

# Standalone retrieval with the correct topic (offline)
python -m studyroute.evaluation.evaluate_retrieval

# Inspect pending end-to-end questions without provider calls
python -m studyroute.evaluation.evaluate_end_to_end --dry-run

# Live end-to-end evaluation (API charges may apply)
python -m studyroute.evaluation.evaluate_end_to_end --model openai --limit 1
python -m studyroute.evaluation.evaluate_end_to_end --model claude --limit 1
python -m studyroute.evaluation.evaluate_end_to_end --model both
```

The QA dataset requires the columns `question_id`, `question`, `topic`, `expected_chunk_id`, `source`, `page` and `reference_answer`. The standalone evaluator expects exactly 50 rows. Expected IDs must match the local chunk collection. End-to-end results are checkpointed after each attempt so completed questions are skipped on subsequent runs.

## Limitations

- The classifier supports five predefined topics. Ambiguous or cross-topic questions can be misrouted, and its confidence scores are uncalibrated.
- Hard topic filtering can exclude the relevant notes. The measured Recall@5 of 0.58 also shows retrieval misses even when the correct topic is supplied.
- Reference-ID matching measures one designated chunk per question. Other passages may be equally relevant.
- LLMs can produce incorrect or unsupported answers even when retrieval succeeds. Answer scores do not establish citation accuracy.
- Uploaded PDFs must have extractable text. Very long documents may exceed provider context limits.
- The visible conversation history is session-local. Individual questions are answered independently.
- Results depend on the private dataset, selected lecture corpus, provider behavior and hardware. The public source alone cannot reproduce the reported experiments without those assets.

### Development context

StudyRoute originated as an academic project exploring topic classification and document-grounded question answering. AI-assisted development supported code drafting, debugging, dataset preparation, interface design and preliminary answer scoring. The evaluation scores were reviewed by the student. The reported comparisons are measurements from the original local experiments rather than new benchmark claims.
