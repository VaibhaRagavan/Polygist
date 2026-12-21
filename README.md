# Polygist

A multimodal summarizer and PDF Q&A app built with Streamlit and AWS.

Live demo (Gradio version): https://huggingface.co/spaces/Va24/Polygist

## Features

- Summaries for PDF, image (JPG/PNG) and MP4 video
- URL input for files, plus YouTube links (local run only)
- Q&A over one PDF per session
- Bedrock contextual grounding check on Q&A answers
- LangSmith tracing

## How it works

| Input | Flow |
|---|---|
| PDF | pdfplumber -> Amazon Nova 2 Lite |
| Image | Amazon Nova 2 Lite |
| Audio/video | S3 -> Amazon Transcribe -> Nova 2 Lite (file deleted from S3 afterwards) |
| Q&A | Chunking -> Titan Text Embeddings V2 -> Pinecone -> Nova 2 Lite -> guardrail |

A scheduled GitHub Action runs `cleanup/delete_pcstore.py` daily.

## Run locally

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

| Prompt | Score | QA | Faithfulness |
|---|---|---|---|
| Baseline (used) | 0.62 | 0.56 | 0.97 |
| Bullets | 0.61 | 0.51 | 0.99 |
| Longer | 0.58 | 0.70 | 0.96 |

The baseline had the best overall score. The longer prompt kept more key information but lost on conciseness. With only four files, small differences are not conclusive.

## Limitations

- Audio/video is limited to 30 minutes and transcribed as US English.
- Image summaries are not evaluated yet.
