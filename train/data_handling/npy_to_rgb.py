import os
import numpy as np
import matplotlib.pyplot as plt

def main():
    base_dir = os.path.abspath("../big_data")

    for object_name in os.listdir(base_dir):
        object_path = os.path.join(base_dir, object_name)

        if not os.path.isdir(object_path):
            continue

        rgb_path = os.path.join(object_path, "rgb")
        if not os.path.isdir(rgb_path):
            continue

        print(f"Processing {object_name}...")

        output_dir = os.path.join(object_path, "images")
        os.makedirs(output_dir, exist_ok=True)

        for fname in os.listdir(rgb_path):
            if not fname.endswith(".npy"):
                continue

            file_path = os.path.join(rgb_path, fname)
            try:
                data = np.load(file_path)
            except Exception as e:
                print(f"Could not load {file_path}: {e}")
                continue

            if data.ndim == 3 and data.shape[2] == 3:
                save_path = os.path.join(output_dir, fname.replace(".npy", ".png"))
                plt.imsave(save_path, data.astype(np.uint8))
                print(f"Saved {save_path}")

            elif data.ndim == 4 and data.shape[3] == 3:
                for i, frame in enumerate(data):
                    save_path = os.path.join(
                        output_dir, f"{fname.replace('.npy','')}_frame{i}.png"
                    )
                    plt.imsave(save_path, frame.astype(np.uint8))
                print(f"Extracted {len(data)} frames from {fname}")


if __name__ == "__main__":
    main()