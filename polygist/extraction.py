#Generate summary for the img,video,audio,pdf
import boto3
import pdfplumber
from langsmith import traceable

bedrock=boto3.client('bedrock-runtime', region_name='us-east-1')
DEFAULT_PROMPT = """Summarize the following text into a dense, factual overview.

Rules:
- Capture all key facts, specific names, numbers, decisions, and main arguments from the source.
- Write in concise, direct sentences without filler words or introductory phrases (e.g., do not start with "This text discusses..." or "Summary:").
- Do not infer, extrapolate, or include outside information.
- Target length: {n} sentences maximum.

Text:
{data}

Summary:"""

#Image extraction 
@traceable

def image_extraction(image_bytes,image_format):
    model_id="us.amazon.nova-2-lite-v1:0"
    prompt=f"Desribe this image in 5line with entity details in the images if ."
    message=[{
        "role":"user",
        "content":[{"text":prompt},
                   {"image":{
                       "format":image_format,
                       "source":{"bytes":image_bytes}
                   }}],
    }]
    config={
        "maxTokens":2000,
        "temperature":0.3
    }
    try:
        response=bedrock.converse(
            modelId=model_id,
            messages=message,
            inferenceConfig=config,    )

        return response["output"]["message"]["content"][0]["text"]
    except Exception as e:
        return f"The Error:{e}"
    
    
#Pdf extraction
@traceable
def pdf_extraction(pdf_file):
    with pdfplumber.open(pdf_file) as pdf:
        text_extracted=[]
        for pages in pdf.pages:
            text=pages.extract_text()
            if text:
                text_extracted.append(text)
        result="".join(text_extracted)
    return result

#Summary 
@traceable
def generate_summary(data:str,media_type:str,template:str=DEFAULT_PROMPT):
    model_id="us.amazon.nova-2-lite-v1:0"
    n=max(3,min(8,len(data.split())//50))
    prompt=template.format(n=n,data=data)
    
    message=[{
        "role":"user",
        "content":[{"text":prompt}]
    }]
    config={
        "maxTokens":2000,
        "temperature":0.3
    }
    try:
        response=bedrock.converse(
            modelId=model_id,
            messages=message,
            inferenceConfig=config,    )

        return response["output"]["message"]["content"][0]["text"]
    except Exception as e:
        return f"The Error:{e}"
