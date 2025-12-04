from flask import Flask, request, jsonify
import vertexai, os
from langchain_google_vertexai import ChatVertexAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialise Vertex AI
vertexai.init(project=os.getenv("PROJECT_ID"), location=os.getenv("REGION"))

# Initialise the model
model = ChatVertexAI(model_name="gemini-2.5-pro")

# Initialise Flask
app = Flask(__name__)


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


@app.post("/gemini_summary")
def gemini_summary():
    """
    Expected JSON payload:
    {
      "prompt": "...",
      "az_h_paths": ["...", "...", "..."],
      "az_v_paths": ["...", "...", "..."],
      "img_paths":  ["...", "...", "..."],
      "depth_paths": ["...", "...", "..."]
    }
    """
    data = request.get_json(force=True) or {}
    prompt = data.get("prompt", "")
    az_h_paths = data.get("az_h_paths", [])
    az_v_paths = data.get("az_v_paths", [])
    img_paths = data.get("img_paths", [])
    depth_paths = data.get("depth_paths", [])

    # Input validation
    if not prompt:
        return jsonify({"error": "Missing 'prompt'"}), 400
    if not (az_h_paths and az_v_paths and img_paths and depth_paths):
        return jsonify({"error": "Missing one or more frame lists"}), 400
    if not (len(az_h_paths) == len(az_v_paths) == len(img_paths) == len(depth_paths)):
        return jsonify({"error": "Frame list lengths must match"}), 400

    # Format for sending to Gemini
    frame_text = []
    for j, (h, v, img, dpth) in enumerate(zip(az_h_paths, az_v_paths, img_paths, depth_paths), start=1):
        frame_text.append(
            f"[Frame {j}]\n"
            f"Horizontal Azimuth: {h}\n"
            f"Vertical Azimuth: {v}\n"
            f"RGB Image: {img}\n"
            f"Depth Image: {dpth}\n"
        )

    full_prompt = (
        f"{prompt}\n\n"
        f"These are {len(az_h_paths)} consecutive frames, 0.1 seconds apart.\n"
        "Analyze how the reflections change across time to infer motion or approaching obstacles.\n\n"
        + "\n".join(frame_text)
    )

    # Attempt to send to Gemini
    try:
        response = model.invoke(full_prompt)
        result_text = getattr(response, "content", str(response))
        return jsonify({"result": result_text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting Flask Gemini server on http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=True)