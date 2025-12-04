import os
import re


def rename_files(folder):
    files = [f for f in os.listdir(folder) if f.endswith(".jpg")]

    def extract_number(fname):
        match = re.search(r"\d+", fname)
        return int(match.group()) if match else float("inf")

    files.sort(key=extract_number)

    for i, fname in enumerate(files, start=233):
        old_path = os.path.join(folder, fname)
        new_name = f"depth_image{i:02d}.jpg"
        new_path = os.path.join(folder, new_name)
        os.rename(old_path, new_path)
        print(f"Renamed: {fname} -> {new_name}")


if __name__ == "__main__":
    target_folder = r"A-Eye\train\big_data\single_stairs_down\depth_images"  # change
    rename_files(target_folder)