import numpy as np
import matplotlib.pyplot as plt
import os

def draw_doppler_heatmap(doppler_cube, doppler_axis, graph_dir=None):
    plt.ion()  
    plt.clf()

    plt.title("Doppler-Range Heatmap")
    plt.xlabel("Range (m)")
    plt.ylabel("Doppler (m/s)")
    plt.imshow(doppler_cube, 
               cmap=plt.cm.jet, 
               interpolation='quadric', 
               aspect='auto', 
               origin='lower', 
               extent=[0, 10, doppler_axis[0], doppler_axis[-1]])
    plt.colorbar(label='Normalized Power')
    plt.pause(0.01)

    if graph_dir:
        os.makedirs(graph_dir, exist_ok=True)
        save_path = os.path.join(graph_dir, "doppler_heatmap.jpg")
        plt.savefig(save_path, dpi=150)