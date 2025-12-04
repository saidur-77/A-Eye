import os
import numpy as np
import matplotlib.pyplot as plt


def main():
    base_dir = os.path.abspath("../big_data")

    for object_name in os.listdir(base_dir):
        object_path = os.path.join(base_dir, object_name)

        radar_path = os.path.join(object_path, "radar")
        if not os.path.isdir(radar_path):
            continue

        print(f"Processing {object_name}...")

        for fname in os.listdir(radar_path):
            if fname.endswith(".npy"):
                file_path = os.path.join(radar_path, fname)
                try:
                    data = np.load(file_path)
                except Exception as e:
                    print(f"Could not load {file_path}: {e}")
                    continue
                
                print("object_name, fname:", object_name, fname)
                # Horizontal heatmap
                heatmap_h, antenna_h = draw_heatmap(data, "H")
                save_graphs(object_name, fname, heatmap_h, antenna_h, "H", base_dir)

                # Vertical heatmap
                heatmap_v, antenna_v = draw_heatmap(data, "V")
                save_graphs(object_name, fname, heatmap_v, antenna_v, "V", base_dir)


def save_graphs(object_name, fname, heatmap, antenna, mode, base_dir):
    folder = "azimuth_h" if mode == "H" else "azimuth_v"
    out_path = os.path.join(base_dir, object_name, folder)
    os.makedirs(out_path, exist_ok=True)
    print(f"Created directory: {out_path}")

    stem = os.path.splitext(fname)[0]

    plt.imshow(heatmap, aspect='auto', cmap='seismic')
    plt.title(f"{object_name} Heatmap ({mode}) - {stem}")
    plt.xlabel("Angle bins")
    plt.ylabel("Range bins")

    range_res_m = 0.044
    range_labels_m = [0, 1, 2, 3, 4, 5]
    ytick_bins = [int(r / range_res_m) for r in range_labels_m]
    plt.yticks(ytick_bins, [f"{r}" for r in range_labels_m])

    plt.colorbar(label="Normalized magnitude")
    plt.savefig(os.path.join(out_path, f"{stem}_heatmap_{mode}.jpg"))
    plt.close()

    print(f"Saved {mode} graphs for {object_name}/{fname} -> {out_path}")


def normalize(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))


def draw_heatmap(cube, HorV='H'):
    fft_data = cube[:, :, 1] + cube[:, :, 0] * 1j
    img = np.zeros((fft_data.shape[1], fft_data.shape[1]), dtype=complex)

    if HorV == 'H':
        data = fft_data[[10, 8, 6, 4]]
    elif HorV == 'V':
        data=fft_data[[1,0,6,5]]

    img[:, 0:4] = data.T
    img = np.abs(np.fft.fft(img, axis=1))
    last_img = np.fft.fftshift(img, axes=1)
    last_img = normalize(last_img)

    last_img[0:6] = 0
    last_img = last_img[0:116]

    return last_img, np.abs(fft_data[4])


if __name__ == "__main__":
    main()