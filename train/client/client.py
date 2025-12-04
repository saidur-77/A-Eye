import os
import re
import json
import time
import requests
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

URL = "http://localhost:5050/gemini_summary"
SAVE_PATH = os.path.abspath("all_summaries.jsonl")

# Change this path below based on the folder you want to send
BASE_DIR = os.path.abspath("../big_data/zhuzi")

PROMPT_DIR = Path(__file__).parent.parent / "prompts"
PROMPT_FILE = PROMPT_DIR / "summary_prompt.txt"

if not PROMPT_FILE.exists():
    raise FileNotFoundError(f"Missing prompt file: {PROMPT_FILE}")

with open(PROMPT_FILE, "r", encoding="utf-8") as f:
    TEXT_PROMPT = f.read().strip()


# Helper function: Finds the advice portion from the LLM's response
def extract_advice(summary_text: str) -> str:
    match = re.search(
        r"(?i)(?:recommended action.*?\n\*\*)([^\*]+)\*\*",
        summary_text,
        re.DOTALL,
    )
    if not match:
        match = re.search(r"\*\*([A-Z][^*]+?)\.\*\*", summary_text)
    return match.group(1).strip().rstrip(".") if match else "unspecified"


# Helper function: Formats the data based on the input expected by the server 
def build_frame_paths(start_index: int, count: int = 3):
    az_h_files, az_v_files, img_files, depth_files = [], [], [], []

    for offset in range(count):
        idx = start_index + offset

        az_h_path = os.path.join(BASE_DIR, f"azimuth_h/azimuth{idx:02d}_h.jpg")
        az_v_path = os.path.join(BASE_DIR, f"azimuth_v/azimuth{idx:02d}_v.jpg")
        img_path = os.path.join(BASE_DIR, f"rgb_images/rgb_image{idx:02d}.jpg")
        depth_path = os.path.join(BASE_DIR, f"depth_images/depth_image{idx:02d}.jpg")

        if not all(os.path.exists(p) for p in [az_h_path, az_v_path, img_path, depth_path]):
            print(f"Missing one or more files for frame index {idx}")
            return None

        az_h_files.append(az_h_path)
        az_v_files.append(az_v_path)
        img_files.append(img_path)
        depth_files.append(depth_path)

    return az_h_files, az_v_files, img_files, depth_files


def main():
    for i in range(989, 1019, 3):  # Process data in sequences of 3
        frame_set = build_frame_paths(i, 3)
        if not frame_set:
            continue

        az_h_files, az_v_files, img_files, depth_files = frame_set

        payload = {
            "prompt": TEXT_PROMPT,
            "az_h_paths": az_h_files,
            "az_v_paths": az_v_files,
            "img_paths": img_files,
            "depth_paths": depth_files,
        }

        print(f"\nSending 3-frame request starting at #{i} to Gemini server...")

        try:
            resp = requests.post(URL, json=payload, timeout=180)
        except requests.exceptions.RequestException as e:
            print(f"Network error for frame {i}: {e}")
            continue

        if not resp.ok:
            print(f"Error {resp.status_code}: {resp.text}")
            continue

        try:
            data = resp.json()
            summary_text = data.get("result", "")
        except ValueError:
            print(f"Non-JSON response for #{i}")
            summary_text = resp.text

        # Extract advice
        advice = extract_advice(summary_text)
        print(f"Gemini Advice: {advice}")
        print(f"Summary (first 300 chars): {summary_text[:300]}...\n")

        # Save to file
        record = {
            "frame_start": i,
            "frames": [i, i + 1, i + 2],
            "summary": summary_text.strip(),
            "advice": advice,
        }
        with open(SAVE_PATH, "a", encoding="utf-8") as f:
            json.dump(record, f)
            f.write("\n")

        print(f"Appended summary for frames {i}-{i+2} -> {SAVE_PATH}")
        time.sleep(2)


if __name__ == "__main__":
    main()