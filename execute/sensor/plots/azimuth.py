import numpy as np
import matplotlib.pyplot as plt
import os

def normalize(data):
    data=(data-np.min(data))/(np.max(data)-np.min(data))
    return data

def draw_heatmap(cube, nframe, HorV='V', graph_dir=None):
    plt.ion()  
    fft_data=cube[:,:,1]+cube[:,:,0]*1j

    img=np.zeros((fft_data.shape[1],fft_data.shape[1]),dtype=complex)

    if HorV=='H':
        data=fft_data[[10,8,6,4]]
        title = f"Azimuth Horizontal Heatmap {nframe}"
        filename = f"azimuth_horizontal_{nframe}.jpg"
    elif HorV=='V':
        data=fft_data[[1,0,6,5]]
        title = f"Azimuth Vertical Heatmap {nframe}"
        filename = f"azimuth_vertical_{nframe}.jpg"

    img[:,0:4]=data.T
    img=np.abs(np.fft.fft(img,axis=1))
    last_img=np.fft.fftshift(img,axes=1)
    last_img=normalize(last_img)

    last_img[0:6] = 0
    last_img = last_img[0:116]
    
    plt.clf()

    plt.title(title)
    plt.imshow(last_img,cmap=plt.get_cmap('seismic'))
    plt.xlabel("Angle bins")
    plt.ylabel("Range bins")

    # given range resolution of the sensor
    range_res_m = 0.044  
    range_labels_m = [0, 1, 2, 3, 4, 5]
    ytick_bins = [int(r / range_res_m) for r in range_labels_m]
    plt.yticks(ytick_bins, [f"{r}" for r in range_labels_m])

    plt.colorbar()
    plt.pause(0.01)

    if graph_dir:
        os.makedirs(graph_dir, exist_ok=True)
        save_path = os.path.join(graph_dir, filename)
        plt.savefig(save_path, dpi=150)