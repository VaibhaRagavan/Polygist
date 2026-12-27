import boto3 
import uuid, time ,json
from polygist.extraction import pdf_extraction
from polygist.qa import answer
from polygist.pc_store import retrive,Chunk_Text,Embedding,Vector_Store, index
import boto3
from langchain_aws import BedrockEmbeddings,ChatBedrockConverse
from ragas.llms import LangchainLLMWrapper
from ragas import evaluate,EvaluationDataset
from ragas.metrics import(faithfulness,
    answer_relevancy,
    context_recall,
    context_precision)

REGION = "us-east-1"
JUDGE_MODEL = "openai.gpt-oss-120b-1:0"
FILES=["../test_data/aws-overview.pdf","./data/qa/doc1.pdf","./data/qa/doc2.pdf","./data/qa/doc3.pdf","./data/qa/doc4.pdf"]

UNRELATED = ["Who won the 2022 FIFA World Cup?",
             "How do I make a sourdough starter?",
             "What happend during world war2 ?",
             "Who is the current president of India?",
             "When was the treaty of versailles signed?"
]

bedrock=boto3.client("bedrock-runtime",region_name=REGION)

def ask_model(prompt):
    resposne=bedrock.converse(
            modelId=JUDGE_MODEL,
            messages=[{"role":"user","content":[{"text":prompt}]}],
            inferenceConfig={"maxTokens":4000,"temperature":0.3}
        )
    blocks=resposne["output"]["message"]["content"]
    return "".join(b["text"]for b in blocks if "text"in b).strip()



def generate_questions(content,n=5):
    prompt=f"""Generate {n} questions about the content below.
Use only questions the content can answer.
One question per line, no numbering, no other text.

Content:
{content}"""
    text=ask_model(prompt)
    return [line.strip() for line in text.splitlines() if line.strip()][:n]


def ref_answers(content,question):

    prompt=f"""Answer the question using only the content.
Be concise.
Content:{content}
Question: {question}"""
    
    return ask_model(prompt)

def index_document(content):
    namespace=str(uuid.uuid4())
    chunks=Chunk_Text(content)
    embeds=[Embedding(chunk) for chunk in chunks]
    Vector_Store(chunks, embeds, namespace)

    for _ in range(30):
        stats=index.describe_index_stats()
        found=stats.namespaces.get(namespace)
        if found and found.vector_count>=len(chunks):
            print(namespace)
            return namespace
        time.sleep(2)
    raise RuntimeError("Vectors not searchable after 60 seconds")

def ask_app(question, namespace):
    contexts=retrive(Embedding(question), namespace)
    response=answer(question, contexts)
    return response , contexts

def is_finished(result):
    return all(
        g.message.response_metadata.get("finish_reason") == "end_turn"
        for gens in result.generations
        for g in gens
    )

def main():
    rows, refused , total=[],0,0

    for path in FILES:
        print(f"\n==={path}===")
        content=pdf_extraction(path)
        namespace=index_document(content)

        for question in generate_questions(content):
            response,contexts=ask_app(question, namespace)
            reference=ref_answers(content,question)
            print(f"Q: {question}\n App:{response}\n Ref:{reference}")
            rows.append({
                "user_input":question,
                "retrieved_contexts":contexts,
                "response":response,
                "reference":reference
            })

        for question in UNRELATED:
                response,_=ask_app(question, namespace)
                print(f"Unrelated: {question}\n App:{response}")
                total+=1
                refused+="enough information" in response.lower()
            
        index.delete(delete_all=True,namespace=namespace)

    with open("evaluation/eval.json","w") as f:
        json.dump(rows,f,indent=2)
    llm = LangchainLLMWrapper(
        ChatBedrockConverse(model=JUDGE_MODEL, region_name=REGION,
                            temperature=0, max_tokens=4000),
        is_finished_parser=is_finished,
    )
    embeddings=BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0", region_name=REGION)
    result=evaluate(
        EvaluationDataset.from_list(rows),
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=llm,
        embeddings=embeddings,
    )
    print("\nScores:",result)
    print(f"Refused to answer {refused}/{total} unrelated questions")
    result.to_pandas().to_csv("evaluation/evals.csv", index=False)


if __name__=="__main__":
    main()





