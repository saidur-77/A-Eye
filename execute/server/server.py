from flask import Flask, request, jsonify
import vertexai, os, time, json, uuid, base64
from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain.schema.runnable import RunnableLambda, RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CURRENT = os.path.join(PROJECT_ROOT, "graphs", "current")
ANALYSIS = os.path.join(PROJECT_ROOT, "knowledge")
KNOWLEDGE = os.path.join(PROJECT_ROOT, "knowledge", "graphs")
PROMPT = os.path.join(PROJECT_ROOT, "prompts", "navigation_prompt.txt")

# Files were formatted in sequences of 1, 3 and 5 for testing the most optimal sequence to send
GRAPH_FILES_1 = ["azimuth_vertical_0.jpg", "azimuth_horizontal_0.jpg" ]

GRAPH_FILES_3 = ["azimuth_vertical_0.jpg", "azimuth_horizontal_0.jpg", 
               "azimuth_vertical_1.jpg", "azimuth_horizontal_1.jpg",
               "azimuth_vertical_2.jpg", "azimuth_horizontal_2.jpg"]

GRAPH_FILES_5 = ["azimuth_vertical_0.jpg", "azimuth_horizontal_0.jpg", 
               "azimuth_vertical_1.jpg", "azimuth_horizontal_1.jpg",
               "azimuth_vertical_2.jpg", "azimuth_horizontal_2.jpg",
               "azimuth_vertical_3.jpg", "azimuth_horizontal_3.jpg",
               "azimuth_vertical_4.jpg", "azimuth_horizontal_4.jpg"]

# Initialise Vertex AI
vertexai.init(project=os.getenv("PROJECT_ID"), location=os.getenv("REGION"))

# Initialise model once
model = ChatVertexAI(model_name="gemini-2.5-pro")

# Initialise Flask
app = Flask(__name__)

# Vectorstore setup - Pinecone
# Connect to Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pc_index = "a-eye-knowledgebase"

# Ensure index exists
if pc_index not in [i["name"] for i in pc.list_indexes()]:
    print(f"Creating new Pinecone index: {pc_index}")
    pc.create_index(
        name=pc_index,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        deletion_protection="enabled"
    )
    while not pc.describe_index(pc_index).status["ready"]:
        time.sleep(1)

index = pc.Index(pc_index)
embeddings = VertexAIEmbeddings(model_name="text-embedding-005")
vector_store = PineconeVectorStore(index=index, embedding=embeddings)


def initialise_summary_index(vector_store, summaries_path: str):
    index_stats = vector_store._index.describe_index_stats()
    total_vectors = index_stats.get("total_vector_count", 0)
    print(f"Pinecone index currently has {total_vectors} vectors")

    if total_vectors > 0:
        print("Existing vectors found — skipping upload.")
        return vector_store.as_retriever(search_kwargs={"k": 3})

    print("No vectors found, loading summaries...")
    docs = []
    with open(summaries_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
                docs.append(
                    Document(
                        page_content=doc["summary"],
                        metadata={
                            "id": str(uuid.uuid4()),
                            "frame_start": doc.get("frame_start", -1),
                        },
                    )
                )
            except json.JSONDecodeError:
                continue

    print(f"Embedding and uploading {len(docs)} summaries to Pinecone...")
    vector_store.add_documents(docs)
    print("Upload complete.")

    return vector_store.as_retriever(search_kwargs={"k": 3})


retriever = initialise_summary_index(
    vector_store,
    summaries_path=os.path.abspath("../../all_summaries.jsonl")
)


# Prompt helpers
def build_prompt_with_images(capture: int):
    file_map = {1: GRAPH_FILES_1, 3: GRAPH_FILES_3, 5: GRAPH_FILES_5}
    graph_files = file_map.get(capture)
    if not graph_files:
        raise ValueError(f"Unsupported capture count: {capture}")

    if not os.path.exists(PROMPT):
        raise FileNotFoundError(f"Prompt file not found: {PROMPT}")

    with open(PROMPT, "r", encoding="utf-8") as f:
        text_intro = f.read().format(capture=capture)

    image_blocks = []
    for fname in graph_files:
        path = os.path.join(CURRENT, fname)
        if not os.path.exists(path):
            print(f"Image not found: {path}")
            continue

        with open(path, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode("utf-8")

        label = fname.replace(".jpg", "").replace("_", " ").capitalize()
        image_blocks.append(f"[{label}] data:image/jpeg;base64,{b64_img}")

    full_prompt = text_intro + "\n" + "\n".join(image_blocks)

    return [HumanMessage(content=full_prompt)]


def build_prompt_raw(inputs: dict, capture: int) -> str:
    live_image_prompt = build_prompt_with_images(capture)
    return (
        f"{live_image_prompt}\n\n"
        "TASK:\n"
        f"{inputs['question']}\n\n"
        "Provide one concise navigation instruction for the user.\n"
    )


def build_prompt_rag(inputs: dict, capture: int) -> str:
    live_image_prompt = build_prompt_with_images(capture)
    return (
        f"{live_image_prompt}\n\n"
        "CONTEXT FROM PREVIOUS CASES:\n"
        f"{inputs['context']}\n\n"
        "TASK:\n"
        f"{inputs['question']}\n\n"
        "Provide one concise navigation instruction for the user.\n"
    )


# Endpoints
@app.route("/ask_gemini", methods=["POST"])
def ask_gemini():
    data = request.get_json()
    prompt = data.get("prompt", "")

    if not prompt:
        return jsonify({"error": "Missing 'prompt' field"}), 400

    try:
        print(f"Received prompt: {prompt}")
        response = model.invoke(prompt)
        print(f"Gemini response: {response.content}")
        return jsonify({"response": response.content})
    except Exception as e:
        print("Error:", e)
        return jsonify({"error": str(e)}), 500


@app.post("/raw_advice")
def raw_advice():
    data = request.get_json(force=True) or {}
    query = data.get("query", "")
    capture = int(data.get("capture", 3))

    chain = (
        {"question": RunnablePassthrough()}
        | RunnableLambda(lambda inputs: build_prompt_raw(inputs, capture))
        | model
        | StrOutputParser()
    )
    result = chain.invoke(query)  
    return jsonify({"result": result})


@app.post("/rag_advice")
def rag_advice(): 
    data = request.get_json(force=True) or {}
    query = data.get("query", "")
    capture = int(data.get("capture", 3))

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | RunnableLambda(lambda inputs: build_prompt_rag(inputs, capture))
        | model
        | StrOutputParser()
    )
    result = chain.invoke(query)  
    return jsonify({"result": result})


if __name__ == "__main__":
    print("Starting Flask Gemini server on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)