import boto3

bedrock=boto3.client("bedrock",region_name="us-east-1")
gr=bedrock.create_guardrail(
    name="polygist_grounding",
    blockedInputMessaging="Blocked",
    blockedOutputsMessaging="Blocked",
    contextualGroundingPolicyConfig={
        "filtersConfig":[
            {"type":"GROUNDING","threshold":0.7},
            {"type":"RELEVANCE","threshold":0.5},

        ]
    }
)
print(gr["guardrailId"])

