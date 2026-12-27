import polygist.pc_store as pc_store
import boto3,time
from langsmith import traceable
import polygist.extraction as extraction
import polygist.summary as summary
import polygist.transcribe as transcribe
import streamlit as st 

bedrock=boto3.client("bedrock-runtime",region_name="us-east-1")
@traceable
def indexing_data(data,doc_id):
    if not data or not data.strip():
        raise ValueError("No text could be extracted from this file.")
    chunks = pc_store.Chunk_Text(data)
    embeds = [pc_store.Embedding(chunk) for chunk in chunks]
    if not pc_store.Vector_Store(chunks, embeds, doc_id):
        raise RuntimeError("Could not store the document.")
    
    for _ in range(30):
        found = pc_store.index.describe_index_stats().namespaces.get(doc_id)
        if found and found.vector_count >= len(chunks):
            return
        time.sleep(2)
    raise RuntimeError("The document isn't searchable yet. Please try again.")

@traceable
def result_qa(query,doc_id):
        
    embed_query = pc_store.Embedding(query)
    retrived_data = pc_store.retrive(embed_query, doc_id)
    result = answer(query, retrived_data)
    if "enough information" in result.lower():
        return result  
    return summary. make_safe(result,"\n".join(retrived_data),query)


@traceable
def answer(query,context):
    prompt=f"""You are answering a question using only the context provided below, which was retrieved from a document.
Context:
{context}
Question:
{query}
Instructions:
- Answer using only the information in the context above.
- If the context does not contain enough information to answer the question, say "I don't have enough information in the document to answer that" instead of guessing.
- Be concise and direct.
- Do not mention that you were given "context" or that this is a retrieval system — just answer naturally, as if you already know the document.
"""
    model_id="us.amazon.nova-2-lite-v1:0"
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