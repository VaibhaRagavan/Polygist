# Polygist

A multimodal summarization app built with Streamlit. Upload a PDF, image, audio or video file, or paste a URL, and get an AI-generated summary, or ask questions about a PDF using RAG.

**[🔗 Live Demo](https://huggingface.co/spaces/Va24/Polygist)** (Gradio version)

![Polygist demo](polygist_demo.gif)

## Features

- **Summary tab:** PDF, image, audio, video and direct URLs (YouTube works in local runs)
- **Q&A tab:** PDF only, one PDF per session (refresh to switch)
- Bedrock contextual grounding check on Q&A answers
- Session-scoped Pinecone namespaces, cleaned up by a scheduled GitHub Action
- Request tracing with LangSmith

## Project Structure

```
Polygist/
├── app.py            # Streamlit UI and routing for files and URLs
├── extraction.py     # Image description, PDF text extraction, summaries
├── transcribe.py     # S3 upload, Amazon Transcribe, S3 cleanup
├── validation.py     # ffprobe duration check (30-minute cap)
├── pc_store.py       # Chunking, Titan embeddings, Pinecone store and retrieval
├── qa.py             # Answers a question from retrieved context
├── guardrails/       # Guardrail creation and grounding check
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
    B -->|Audio/Video| E[ffprobe duration check]
    B -->|URL| F{YouTube?}
    F -->|Yes| G[yt-dlp download]
    F -->|No| H{Content-Type}
    H -->|image| D
    H -->|pdf| C
    H -->|audio/video| E
    G --> E
    E --> I[S3 upload]
    I --> J[Amazon Transcribe]
    J --> M[Summary]
    C --> M
    D --> O[Result]
    M --> O
    C --> P[Chunk text]
    P --> Q[Titan embeddings]
    Q --> R[Pinecone upsert]
    R --> T[Retrieve top 6 for question]
    T --> V[Nova: answer]
    V --> W[Grounding check]
    W --> X[Q&A Result]
```

## Setup

Needs Python 3.11, ffmpeg, AWS credentials, and a Pinecone index named `polygist` (1024 dimensions).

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
OPENAI_API_KEY=   # summary evaluation only
```

To create the guardrail, run `python guardrails/create_gr.py` once and copy the printed ID into `GUARDRAIL_ID`.

## Evaluation

Measured with RAGAS. The evaluation also needs `ragas`, `openai`, `pandas` and `langchain-aws`.

```bash
python -m evaluation.eval_qa
python -m evaluation.eval_summary
```

### Q&A (chunk size 2000, top_k 6)

| Context precision | Context recall | Faithfulness | Answer relevancy |
|---|---|---|---| 
| 0.70 | 0.99 | 1.00 | 0.81 |

All 25 unrelated questions were refused. These scores measure retrieval and the answer prompt, without the guardrail.

### Summaries (4 files, 3 runs, gpt-4o-mini judge)

QA-> How much source key information made into the summary 
Faithfulness-> How many of the summary information are backed by source
Conciseness-> How much the summary shrinks the source text without padding or fluff.


| Prompt | Score | QA | Faithfulness |  Conciseness
|---|---|---|---|---|
| Baseline (used)| 0.62 | 0.56 | 0.97 | 0.68|
| Bullets | 0.61 | 0.51 | 0.99 | 0.71|
| Longer | 0.58 | 0.70 | 0.96 | 0.45 |


The baseline had the best overall score. The longer prompt kept more key information but lost on conciseness. With only four files, small differences are not conclusive.

## Known Issues and Limitations

- Audio and video summaries depend on automatic transcription. Names, technical terms and mixed-language speech may be transcribed incorrectly, and these errors can carry into the summary. Please check important details against the original.
- yt-dlp works locally but fails on Streamlit Cloud (HTTP 403), because YouTube blocks datacenter IP ranges.
- Short videos can be slow. Transcribe polling is the suspected cause, but stages have not been timed.
- Audio/video is limited to 30 minutes and transcribed as US English.
- Image summaries are not evaluated yet.

## Roadmap

- [ ] Grounding check for summaries
- [ ] Replace yt-dlp with `youtube-transcript-api` for cloud use
- [ ] Per-stage timing
- [ ] Chat memory in the Q&A tab
- [ ] Q&A for images and videos
