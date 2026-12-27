from langsmith import traceable
from guardrails import guardrail
import extraction,transcribe,pc_store
import qa 
import streamlit as st
import boto3
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

def make_safe(text, source="", question="Summarize this content."):
    safe, scores = guardrail.check_summary(text, source, question)
    print("Guardrail scores:", scores)
    return safe



@traceable
def pdf_summary(file):
    extract = extraction.pdf_extraction(file)
    summary = extraction.generate_summary(extract, "pdf")
    return make_safe(summary, extract)

@traceable
def image_summary(image_bytes, image_format):
    details = extraction.image_extraction(image_bytes, image_format)
    return make_safe(details)

@traceable
def audio_video_transcript(file_path, ext, duration, session_id):
    if duration > 1800:
        return "Upload Video within 30mins duration"

    bucket_name = transcribe.bucket_name
    file_name = transcribe.upload_to_s3(file_path, ext, session_id, bucket_name)
    try:
        job_name = transcribe.start_transcription_job(bucket_name, file_name)
        transcript,segments = transcribe.get_transcription(job_name)
        return transcript, segments
    except Exception as e:
        return f"Transcription failed: {e}"
    finally:
        transcribe.delete_from_s3(file_name, bucket_name)

@traceable
def audio_summary(transcript):
    summary=extraction.generate_summary(transcript,"audio")
    return make_safe(summary, transcript)

@traceable
def video_summary(visual,transcript,segments):
    

    model_id="us.amazon.nova-2-lite-v1:0"
    prompt=f"""
    Generate the 5-10 sentence summary of this video by 
        combining the visual summary , the transcript and the audio segments.
    Conditions:
    ->If visual summary is empty, use only the transcript and the audio segments.
    ->If transcript is empty, use only the visual summary and the audio segments.
    ->If audio segments is empty, use only the visual summary and the transcript.
    ->If all are avaibale combine themin a single coherent summary.
    
    Visual Summary: {visual}
    Transcript: {transcript}
    Audio Segments:{segments}
    Be consive, dont add any new informations.
    Do not mention the visual summary, just use the information from it.
"""
    message=[{
        "role":"user",
        "content":[
            {"text":prompt}]
    }]
    config={
        "maxTokens":2000,
        "temperature":0.3
    }
    
    response=bedrock.converse(
            modelId=model_id,
            messages=message,
            inferenceConfig=config,    )

    summary=response["output"]["message"]["content"][0]["text"]
    return make_safe(summary, visual + transcript + str(segments))


@traceable
def result_qa(query, file, session_id,file_type):
    if file and not st.session_state.get("qa_processed"):
        if file_type == "pdf":
            data = extraction.pdf_extraction(file)
        if file_type in("jpeg", "png", "jpg"):
            data= extraction.image_extraction(file, file_type)
        if file_type =="mp3":
            transcript, segments = audio_video_transcript(file, file_type, 10, session_id)
            data = audio_summary(transcript)
        if file_type =="mp4":
            transcript, segments = audio_video_transcript(file, file_type, 10, session_id)
            visual = transcribe.visual_summary(file)
            data = video_summary(visual, transcript, segments)

        chunks = pc_store.Chunk_Text(data)
        embeb = [pc_store.Embedding(chunk) for chunk in chunks]
        pc_store.Vector_Store(chunks, embeb, session_id)
        st.session_state["qa_processed"] = True

    if query and st.session_state.get("qa_processed"):
        embed_query = pc_store.Embedding(query)
        retrived_data = pc_store.retrive(embed_query, session_id)
        result = qa.answer(query, retrived_data)
        if "enough information" in result.lower():
            return result
        source=retrived_data if isinstance(retrived_data,str) else "\n".join(map(str,retrived_data))
        return make_safe(result,source,embed_query)

    return None