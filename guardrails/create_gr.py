import boto3

bedrock=boto3.client("bedrock",region_name="us-east-1")
gr=bedrock.create_guardrail(
    name="polygist_guardrail",
    blockedInputMessaging="Blocked",
    blockedOutputsMessaging="Blocked",
    contextualGroundingPolicyConfig={
        "filtersConfig":[
            {"type":"GROUNDING","threshold":0.7},
            {"type":"RELEVANCE","threshold":0.5},]},
    contentPolicyConfig={
            "filtersConfig":[
    
                {"type": "HATE", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
                {"type": "INSULTS", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
                {"type": "SEXUAL", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
                {"type": "VIOLENCE", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
                {"type": "MISCONDUCT", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
        ]},
    sensitiveInformationPolicyConfig={
            "piiEntitiesConfig":[
                {"type":"EMAIL","action":"ANONYMIZE"},
                {"type":"PHONE","action":"ANONYMIZE"},
            ]
        }
)
print(gr["guardrailId"])

