import asyncio
import os
import uuid

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness, SummaryScore

from extraction import generate_summary, pdf_extraction
from transcribe import (delete_from_s3, get_transcription,
                        start_transcription_job, upload_to_s3)

load_dotenv()
BUCKET = os.getenv("S3_BUCKET_NAME")
VIDEO_FILES = ["./eval_summary_set/medical_report.mp4",
               "./eval_summary_set/news_recap.mp4"]
PDF_FILES = ["./eval_summary_set/story.pdf",
             "./eval_summary_set/Transformer.pdf"]


def video_content(path):
    name = upload_to_s3(path, "mp4", str(uuid.uuid4()), BUCKET)
    try:
        return get_transcription(start_transcription_job(BUCKET, name))
    finally:
        delete_from_s3(name, BUCKET)


async def main():
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    llm = llm_factory("gpt-4o-mini", client=client, max_tokens=4000)
    coverage = SummaryScore(llm=llm)
    faithful = Faithfulness(llm=llm)

    rows = []
    for path in VIDEO_FILES + PDF_FILES:
        is_video = path in VIDEO_FILES
        content = video_content(path) if is_video else pdf_extraction(path)
        summary = generate_summary(content, "video" if is_video else "pdf")
        if summary.startswith("The Error:"):
            print(path, summary)
            continue

        s = await coverage.ascore(reference_contexts=[content],
                                  response=summary)
        f = await faithful.ascore(user_input="Summarise this content",
                                  response=summary,
                                  retrieved_contexts=[content])
        rows.append({"file": os.path.basename(path),
                     "summary_score": s.value, "faithfulness": f.value,
                     "summary": summary, "content": content})
        print(f"{path}: summary={s.value:.2f} faithfulness={f.value:.2f}")

    df = pd.DataFrame(rows)
    print(df[["summary_score", "faithfulness"]].mean())
    df.to_csv("evaluation/summary_scores.csv", index=False)


if __name__ == "__main__":
    asyncio.run(main())