import os
import boto3
from dotenv import load_dotenv

load_dotenv()

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")


def check_summary(summary: str, source_text: str = "", question: str = "Summarize this content."):
    content = [{"text": {"text": summary}}]
    if source_text:
        content = [
            {"text": {"text": source_text, "qualifiers": ["grounding_source"]}},
            {"text": {"text": question, "qualifiers": ["query"]}},
        ] + content

    try:
        result = bedrock.apply_guardrail(
            guardrailIdentifier=os.environ["GUARDRAIL_ID"],
            guardrailVersion=os.getenv("GUARDRAIL_VERSION", "DRAFT"),
            source="OUTPUT",
            outputScope="FULL",
            content=content,
        )
    except Exception as e:
        print(f"Guardrail error: {e}")
        return "Sorry, this response couldn't be checked.", {}

    scores = {}
    for assessment in result.get("assessments", []):
        policy = assessment.get("contextualGroundingPolicy", {})
        for f in policy.get("filters", []):
            scores[f["type"]] = f["score"]

    text = summary
    if result["action"] == "GUARDRAIL_INTERVENED" and result.get("outputs"):
        text = "\n".join(o["text"] for o in result["outputs"])

    return text, scores