import requests

URL = "http://localhost:5000/ask_gemini"
PAYLOAD = {"prompt": "What is the capital of France?"}

print("Sending prompt to Gemini server...")
response = requests.post(URL, json=PAYLOAD)

if response.ok:
    print("Response:", response.json()["response"])
else:
    print("Error:", response.text)