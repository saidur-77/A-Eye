import os
import numpy as np
import matplotlib.pyplot as plt


def main():
    base_dir = os.path.abspath("../big_data")

    for object_name in os.listdir(base_dir):
        object_path = os.path.join(base_dir, object_name)

        if not os.path.isdir(object_path):
            continue

        depth_path = os.path.join(object_path, "depth")
        if not os.path.isdir(depth_path):
            continue

        print(f"Processing {object_name}...")

        output_dir = os.path.join(object_path, "depth_images")
        os.makedirs(output_dir, exist_ok=True)

        for fname in os.listdir(depth_path):
            if not fname.endswith(".npy"):
                continue

            file_path = os.path.join(depth_path, fname)
            try:
                data = np.load(file_path)
            except Exception as e:
                print(f"Could not load {file_path}: {e}")
                continue

            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

            if data.ndim == 2:
                save_depth_frame(data, output_dir, fname.replace(".npy", ".png"))

            elif data.ndim == 3:
                for i, frame in enumerate(data):
                    out_name = f"{fname.replace('.npy', '')}_frame{i}.png"
                    save_depth_frame(frame, output_dir, out_name)

            else:
                print(f"Unexpected shape {data.shape} in {file_path}")


def save_depth_frame(depth_frame, output_dir, out_name, cmap="plasma"): 
    color_path = os.path.join(output_dir, out_name)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(color_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved {color_path}")


if __name__ == "__main__":
    main()
