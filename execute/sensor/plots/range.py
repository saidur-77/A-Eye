import numpy as np
import matplotlib.pyplot as plt
import os

def draw_range_profile(range_profile, 
                       range_max=10, 
                       range_bias=0,
                       noise_profile=None, 
                       graph_dir="graphs/current"):
    plt.ion()  
    plt.clf()  

    bin_size = range_max / len(range_profile)
    x = np.array([i * bin_size - range_bias for i in range(len(range_profile))])
    
    # range profile line - blue 
    plt.plot(x, range_profile, color='blue', linewidth=0.8, label="Range Profile")

    # noise profile line - green 
    if noise_profile is not None:
        plt.plot(x, noise_profile, color='green', linewidth=0.8, label="Noise Profile")

    plt.title("Range Profile")
    plt.xlabel("Distance (m)")
    plt.ylabel("Relative Power (dB)")
    plt.xlim([0, range_max])
    plt.ylim([0, 100]) 

    plt.grid(linestyle=':')
    plt.legend()
    plt.pause(0.01)

    if graph_dir:
        os.makedirs(graph_dir, exist_ok=True)
        save_path = os.path.join(graph_dir, "range_noise_profile.jpg")
        plt.savefig(save_path, dpi=150)