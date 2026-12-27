import boto3
import os, requests
import time
from langsmith import traceable
from dotenv import load_dotenv
load_dotenv()

s3=boto3.client("s3",region_name="eu-west-1")
bedrock=boto3.client("bedrock-runtime", region_name="us-east-1")
transcribe=boto3.client("transcribe",region_name="eu-west-1")

bucket_name=os.getenv("S3_BUCKET_NAME")
@traceable
def upload_to_s3(file_path,ext,sessionid,bucket_name):
    file_name=f"{sessionid}.{ext}"
    with open(file_path,"rb") as f:
        file_bytes=f.read()
        s3.put_object(
            Bucket=bucket_name,
            Key=file_name,
            Body=file_bytes
    )
    print(f"Successfully created {file_name} in {bucket_name}")
    return file_name

##Transcription 
@traceable
def start_transcription_job(bucket,key):
    s_id=key.split(".")[0]
    job_name=f"transcription-job-{int(time.time())}-{s_id}"
    media=f"s3://{bucket}/{key}"

    response=transcribe.start_transcription_job(
        TranscriptionJobName=job_name,
        Media={'MediaFileUri':media},
        MediaFormat=key.split(".")[-1],
        IdentifyMultipleLanguages=True,   
    )
    print(response["TranscriptionJob"]["TranscriptionJobName"])
    return response["TranscriptionJob"]["TranscriptionJobName"]

##Get the Transcription
@traceable
def get_transcription(job_name,max_wait=300,poll_interval=5):
    waited=0
    while waited<max_wait:
        result=transcribe.get_transcription_job(TranscriptionJobName=job_name)
        status=result["TranscriptionJob"]["TranscriptionJobStatus"]
        if status=="COMPLETED":
            uri=result["TranscriptionJob"]["Transcript"]["TranscriptFileUri"]
            r=requests.get(uri)
            results = r.json()["results"]
            return results["transcripts"][0]["transcript"], results["audio_segments"]

        elif status=="FAILED":
            raise Exception("Transcription job failed")
        time.sleep(poll_interval)
        waited+=poll_interval
    raise TimeoutError("Transcription job did not completed on time")   


##Delete media from s3
@traceable
def delete_from_s3(file_name,bucket_name):
    s3.delete_object(
        Bucket=bucket_name,
        Key=file_name,
    )
    print("The media removed from the bucket")
    return


def byte(file):
    with open(file,"rb") as f:
     video_byte=f.read()
     return video_byte
    
##get visual summary 
def visual_summary(file):
    video_byte=byte(file)
    model_id="us.amazon.nova-2-lite-v1:0"
    prompt=f"""
    You are an expert in video analysis. Watch the video carefully and provide a detailed summary. 
    Also,give the time stamped summary of this video including the timestamps like 0.0-0.12s.
    Look for the letters in the video for reference.
    Do not add any extra words, only respond with the summary and the timestamped summary.
"""
    message=[{
        "role":"user",
        "content":[
            {"video": {"format": "mp4", "source": {"bytes": video_byte}}},
            {"text":prompt}]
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

        summary=response["output"]["message"]["content"][0]["text"]
        return summary
    except Exception as e:
        return f"The Error:{e}"
    
