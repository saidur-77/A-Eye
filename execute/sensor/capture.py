import time
from sensor.radar import TI
import os
import shutil

MAGIC_WORD = b'\x02\x01\x04\x03\x06\x05\x08\x07'

ti = TI()

import os
import shutil
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GRAPHS_DIR = os.path.join(PROJECT_ROOT, "graphs")

def setup_graph_dirs(base_dir=GRAPHS_DIR):
    prev_dir = os.path.join(base_dir, "prev")
    current_dir = os.path.join(base_dir, "current")

    # If there's an existing current - move it to prev (overwrite prev if needed)
    if os.path.exists(current_dir):
        if os.path.exists(prev_dir):
            shutil.rmtree(prev_dir)
        shutil.move(current_dir, prev_dir)

    # Make a fresh current directory
    os.makedirs(current_dir, exist_ok=True)

    return current_dir


def capture(total_frames):
    nframe = 0
    warn = 0
    interval = 0.1
    data = b""

    graph_dir = setup_graph_dirs()

    start = time.time()
    while nframe < total_frames:
        time.sleep(interval)
        byte_buffer = ti._read_buffer()
        if len(byte_buffer) == 0:
            warn += 1
            if warn > 10:  # FYI - happens at about 7
                print("No data received for too long, exiting.")
                break
            continue
        else:
            warn = 0

        data += byte_buffer

        try:
            idx1 = data.index(MAGIC_WORD)
            idx2 = data.index(MAGIC_WORD, idx1 + 1)
        except ValueError:
            continue

        packet = data[idx1:idx2]
        data = data[idx2:]  # keep remaining bytes for next iteration

        try:
            ti._process2(packet, nframe, graph_dir=graph_dir)
            nframe += 1
        except Exception as e:
            print(f"Parsing failed: {e}")
            continue

    print("Capture rate:", total_frames / (time.time() - start))