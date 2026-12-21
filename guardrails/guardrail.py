import os
import boto3
from dotenv import load_dotenv
load_dotenv()

bedrock=boto3.client("bedrock-runtime",region_name="us-east-1")

def check(question, context,answer):
    result=bedrock.apply_guardrail(
        guardrailIdentifier=os.environ["GUARDRAIL_ID"],
        guardrailVersion="DRAFT",
        source="OUTPUT",
        outputScope="FULL",
        content=[
            {"text": 
                {"text": "\n".join(context), 
                 "qualifiers": ["grounding_source"]}},
            {"text": 
             {"text": question, 
              "qualifiers": ["query"]}},
            {"text": {"text": answer}},
        ],
    )
    filters=result["assessments"][0]["contextualGroundingPolicy"]["filters"]
    scores={
        filter["type"]:filter["score"] for filter in filters
    }

    return result["action"] != "GUARDRAIL_INTERVENED", scores