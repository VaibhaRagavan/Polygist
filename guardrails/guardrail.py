import os
import boto3
from dotenv import load_dotenv
from langsmith import traceable
load_dotenv()

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

def hide_text(inputs):
    return{"summary_chars": len(inputs["summary"]), "has_source": bool(inputs.get("source_text"))}

@traceable(name="guardrail_check", process_input=hide_text)
def check_summary(summary: str, source_text: str = "", question: str = "Summarize this content."):
    try:
        result = bedrock.apply_guardrail(
            guardrailIdentifier=os.environ["GUARDRAIL_ID"],
            guardrailVersion=os.getenv("GUARDRAIL_VERSION", "DRAFT"),
            source="OUTPUT",
            outputScope="FULL",
            content=(
                [
                    {"text": {"text": source_text, "qualifiers": ["grounding_source"]}},
                    {"text": {"text": question, "qualifiers": ["query"]}},
                    {"text": {"text": summary}},
                ]
                if source_text
                else [{"text": {"text": summary}}]
            ),
        )
    except Exception as e:
        print(f"Guardrail error: {e}")
        return "Sorry, the summary couldn't be checked.", {}

    scores = {}
    for assessment in result.get("assessments", []):
        policy = assessment.get("contextualGroundingPolicy", {})
        for f in policy.get("filters", []):
            scores[f["type"]] = f["score"]

    text = summary
    if result["action"] == "GUARDRAIL_INTERVENED" and result.get("outputs"):
        text = "\n".join(o["text"] for o in result["outputs"])

    return text, scores