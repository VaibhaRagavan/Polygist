# Polygist

A multimodal summarization app. Upload a PDF, image, audio or video file, or paste a URL, and get an AI-generated summary, or ask questions about a PDF using RAG. This repository holds the Streamlit version.

**[🔗 Live Demo](https://huggingface.co/spaces/Va24/Polygist)** (Gradio version)

### Streamlit Cloud demo as gif 

![Polygist demo](polygist_demo.gif)

### YouTube summary (local run)

YouTube links work only when the app runs locally. 

![Summarising a YouTube link](polygist_youtube_demo.gif)

## Features

- **Summary tab:** PDF, image, audio, video and direct URLs (YouTube works in local runs)
- **Q&A tab:** PDF only, one PDF per session (refresh to switch)
- Bedrock Guardrails check on summaries and Q&A answers, with contextual grounding where source text is available
- Session-scoped Pinecone namespaces, cleaned up by a scheduled GitHub Action
- Request tracing with LangSmith

## Project Structure

```
Polygist/
├── app.py            # Streamlit UI and routing for files and URLs
├── extraction.py     # Image description, PDF text extraction, summaries
├── transcribe.py     # S3 upload, Amazon Transcribe, S3 cleanup
├── validation.py     # ffprobe duration check
├── pc_store.py       # Chunking, Titan embeddings, Pinecone store and retrieval
├── qa.py             # Answers a question from retrieved context
├── guardrails/       # Guardrail check for responses
├── evaluation/       # RAGAS evaluation scripts and results
├── cleanup/          # Scheduled Pinecone cleanup
├── .github/          # GitHub Actions workflow
├── requirements.txt
└── packages.txt      # apt dependencies (ffmpeg)
```

## Tech Stack

| Layer | Tool |
|---|---|
| Frontend | Streamlit (Gradio on Hugging Face) |
| Models | Amazon Nova 2 Lite, Titan Text Embeddings V2 |
| Vector store | Pinecone |
| Transcription | Amazon Transcribe and S3 |
| PDF parsing | pdfplumber |
| YouTube | yt-dlp (local only) |
| Safety | Bedrock Guardrails |
| Tracing | LangSmith |

## Flow

```mermaid
flowchart TD
    A[User Input] --> B{Input Type}
    B -->|PDF| C[pdfplumber extraction]
    B -->|Image| D[Nova: describe image]
    B -->|Audio/Video| E[Duration check]
    B -->|URL| F{YouTube?}
    F -->|Yes| G[yt-dlp download]
    F -->|No| H{Content-Type}
    H -->|image| D
    H -->|pdf| C
    H -->|audio/video| E
    G --> E
    E --> I[S3 upload]
    I --> J[Amazon Transcribe]
    J --> M[Nova: summary]
    C --> M
    M --> W[Guardrail check]
    D --> W
    W --> O[Result]
```

### Q&A

```mermaid
flowchart TD
    A[PDF] --> B[pdfplumber extraction]
    B --> C[Chunk text]
    C --> D[Titan embeddings]
    D --> E[Pinecone upsert]
    F[Question] --> G[Titan embedding]
    E --> H[Retrieve top 6]
    G --> H
    H --> I[Nova: answer]
    I --> J[Guardrail check]
    J --> K[Result]
```

## Setup

You need:

- Python 3.11 and ffmpeg
- AWS credentials with access to Bedrock in `us-east-1`
- An S3 bucket in `eu-west-1` (Transcribe also runs there)
- A Pinecone index named `polygist` (1024 dimensions)
- A Bedrock guardrail in `us-east-1`
- A LangSmith API key for the EU endpoint

```bash
pip install -r requirements.txt
streamlit run app.py
```

Add a `.env` file:

```
PINECONE_API_KEY=
S3_BUCKET_NAME=
LANGSMITH_API_KEY=
GUARDRAIL_ID=
GUARDRAIL_VERSION=DRAFT
OPENAI_API_KEY=   # summary evaluation only
```

```bash
Run python guardrails/create_gr.py once and copy the printed ID into GUARDRAIL_ID.
```

## Evaluation

Measured with RAGAS. The evaluation also needs `ragas`, `openai`, `pandas` and `langchain-aws`.

```bash
python -m evaluation.eval_qa
python -m evaluation.eval_summary
```

### Q&A

5 PDFs, 25 questions. gpt-oss-120b generated the questions and reference answers, and judged the results.
The Q&A comparison comes from evaluation/experiments.ipynb

| Chunk size | top_k | Context precision | Context recall | Faithfulness | Answer relevancy |
|---|---|---|---|---|---|
<<<<<<< HEAD
| 2000 | 3 | 0.723 | 0.868 | 0.882 | 0.847 |
| 2000 | 4 | 0.778 | 0.88 | 0.954 | 0.85 |
| **2000 (used)** | **6** | 0.719 | 0.994 | 0.879 | 0.802 |
| 1000 | 6 | 0.741 | 0.94 | 0.943 | 0.866 |

All setups used an overlap of 200. 2000 / top 6 was chosen for recall, at some cost to precision, faithfulness and answer relevancy compared with 1000 / top 6. All setups refused 25/25 unrelated questions. These scores measure retrieval and the answer prompt, without the guardrail.
=======
| 2000 | 3 | 0.72 | 0.87 | 0.88 | 0.85 |
| 2000 | 4 | 0.78 | 0.88 | 0.95 | 0.85 |
| **2000 (used)** | **6** | 0.72 | 0.99 | 0.88 | 0.80 |
| 1000 | 6 | 0.74 | 0.94 | 0.94 | 0.87 |

All setups used an overlap of 200. 2000 / top 6 was chosen for its recall. The trade-off is that 1000 / top 6 scored higher on precision, faithfulness and answer relevancy. With 25 questions, scores can shift between runs. All setups refused 25/25 unrelated questions. These scores measure retrieval and the answer prompt, without the guardrail.
>>>>>>> 6eba801 (transcription name)

### Summaries

4 files, 3 runs, gpt-4o-mini judge.
The prompt comparison from evaluation/prompt_tests.ipynb.

- **QA:** how much of the source's key information made it into the summary
- **Faithfulness:** how much of the summary is backed by the source
- **Conciseness:** how much shorter the summary is than the source

| Prompt | Score | QA | Faithfulness | Conciseness |
|---|---|---|---|---|
| **Baseline (used)** | 0.62 | 0.56 | 0.97 | 0.68 |
| Bullets | 0.61 | 0.51 | 0.99 | 0.71 |
| Cover all sections | 0.60 | 0.51 | 0.95 | 0.69 |
| Keep names and figures | 0.58 | 0.49 | 0.92 | 0.68 |
| Longer | 0.58 | 0.70 | 0.96 | 0.45 |

The baseline had the best overall score. The longer prompt kept more key information but lost on conciseness. With only four files, small differences are not conclusive.

## Known Issues and Limitations

- Audio and video summaries depend on automatic transcription. Names, technical terms and mixed-language speech may be transcribed incorrectly, and these errors can carry into the summary. Please check important details against the original.
- yt-dlp works locally but fails on Streamlit Cloud (HTTP 403), because YouTube blocks datacenter IP ranges.
- Short videos can be slow. Transcribe polling is the suspected cause, but stages have not been timed.
- Audio/video is limited to 30 minutes. A transcription job that takes longer than about 5 minutes times out.
- Image summaries are not evaluated, and have no grounding check.

## Roadmap

- [ ] Replace yt-dlp with `youtube-transcript-api` for cloud use
- [ ] Per-stage timing
- [ ] Chat memory in the Q&A tab
- [ ] Q&A for images and videos
