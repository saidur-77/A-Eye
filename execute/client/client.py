import os, json, requests, sys, time
from pathlib import Path

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sensor.capture import capture

RAW_URL = "http://localhost:5000/raw_advice"
RAG_URL = "http://localhost:5000/rag_advice"

capture(3)

# Load query from file
PROMPT_DIR = Path(__file__).parent.parent / "prompts"
QUERY_FILE = PROMPT_DIR / "query.txt"

if not QUERY_FILE.exists():
    raise FileNotFoundError(f"Missing query file: {QUERY_FILE}")

with open(QUERY_FILE, "r", encoding="utf-8") as f:
    QUERY = f.read().strip()

payload = {"query": QUERY, "capture": 3}

print("Sending query to Gemini server...")

# Start timing
start_time = time.perf_counter()  

try:
    # Chnage the URL based on which approach you want to try
    resp = requests.post(RAG_URL, json=payload, timeout=120)
    # End timing
    end_time = time.perf_counter()  
    elapsed = end_time - start_time
except requests.exceptions.RequestException as e:
    print(f"Network error: {e}")
    sys.exit(1)

print(f"\nResponse time: {elapsed:.2f} seconds")

if resp.ok:
    try:
        print("\nServer response:")
        print(json.dumps(resp.json(), indent=2))
    except ValueError:
        print(resp.text)
else:
    print(f"Error {resp.status_code}: {resp.text}")