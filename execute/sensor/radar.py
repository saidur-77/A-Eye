import numpy as np
import serial
import sys
import os
import struct
import time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from plots.range import draw_range_profile
from plots.doppler import draw_doppler_heatmap
from plots.azimuth import draw_heatmap

BASE_DIR = os.path.dirname(__file__)
DET_PTS_CONFIG = os.path.join(BASE_DIR, "configs", "det_and_plots_config.cfg")

# Defines
MAGIC_WORD = b'\x02\x01\x04\x03\x06\x05\x08\x07'

class TI:
    # Object definitions 
    def __init__(self, sdk_version=3.4, cli_loc='COM4', cli_baud=115200,
                 data_loc='COM5', data_baud=921600, num_rx=4, num_tx=3,
                 verbose=False, connect=True, mode=0):
        super(TI, self).__init__()
        self.connected = False
        self.verbose = verbose
        self.mode = mode
        if connect:
            self.cli_port = serial.Serial(cli_loc, cli_baud)
            self.data_port = serial.Serial(data_loc, data_baud)
            self.connected = True
        self.sdk_version = sdk_version
        self.num_rx_ant = num_rx
        self.num_tx_ant = num_tx
        self.num_virtual_ant = num_rx * num_tx
        if mode == 0:
            self._initialize()

    def _configure_radar(self, config):
        for i in config:
            self.cli_port.write((i + '\n').encode())
            time.sleep(0.01)

    def _initialize(self, config_file=DET_PTS_CONFIG):
        config = [line.rstrip('\r\n') for line in open(config_file)]
        if self.connected:
            self._configure_radar(config)
        else:
            print("Error: Sensor not connected")

        self.config_params = {}

        for i in config:
            split_words = i.split(" ")

            num_rx_ant = 4
            num_tx_ant = 3

            # Get the information about the profile configuration
            if "profileCfg" in split_words[0]:
                start_freq = int(split_words[2])
                idle_time = int(split_words[3])
                ramp_end_time = float(split_words[5])
                freq_slope_const = int(split_words[8])
                num_adc_samples = int(split_words[10])
                num_adc_samples_round_to2 = 1

                while num_adc_samples > num_adc_samples_round_to2:
                    num_adc_samples_round_to2 = num_adc_samples_round_to2 * 2

                dig_out_sample_rate = int(split_words[11])

            elif "frameCfg" in split_words[0]:
                chirp_start_idx = int(split_words[1])
                chirp_end_idx = int(split_words[2])
                num_loops = int(split_words[3])
                num_frames = int(split_words[4])
                frame_periodicity = float(split_words[5])

        num_chirps_per_frame = (chirp_end_idx - chirp_start_idx + 1) * num_loops
        self.config_params["numDopplerBins"] = num_chirps_per_frame / num_tx_ant
        self.config_params["numRangeBins"] = num_adc_samples_round_to2
        self.config_params["rangeResolutionMeters"] = (3e8 * dig_out_sample_rate * 1e3) / (
                2 * freq_slope_const * 1e12 * num_adc_samples)
        self.config_params["rangeIdxToMeters"] = (3e8 * dig_out_sample_rate * 1e3) / (
                2 * freq_slope_const * 1e12 * self.config_params["numRangeBins"])
        self.config_params["dopplerResolutionMps"] = 3e8 / (
                2 * start_freq * 1e9 * (idle_time + ramp_end_time) * 1e-6 * self.config_params[
                    "numDopplerBins"] * num_tx_ant)
        self.config_params["maxRange"] = (300 * 0.9 * dig_out_sample_rate) / (2 * freq_slope_const * 1e3)
        self.config_params["maxVelocity"] = 3e8 / (
                    4 * start_freq * 1e9 * (idle_time + ramp_end_time) * 1e-6 * num_tx_ant)
    
    def _read_buffer(self):
        byte_buffer = self.data_port.read(self.data_port.in_waiting)
        return byte_buffer

    # Initial parsing
    @staticmethod
    def _unpack(byte_buffer, idx, order='<', items=1, form='I'):
        # Data types to extract
        size = {'H': 2, 'h': 2, 'I': 4, 'Q': 8, 'f': 4}

        needed_bytes = items * size[form]
        if idx + needed_bytes > len(byte_buffer):
            raise ValueError(
                f"Buffer underrun: needed {needed_bytes} bytes at idx {idx}, but only {len(byte_buffer) - idx} available"
            )

        try:
            data = struct.unpack(
                order + str(items) + form,
                byte_buffer[idx:idx + needed_bytes]
            )
            if items == 1:
                data = data[0]
            return data, idx + needed_bytes
        except Exception as e:
            raise ValueError(f"Failed to unpack at idx {idx} with form '{form}': {e}")
        
    # Parsers
    def _parse_header_data(self, byte_buffer, idx):
        magic, idx = self._unpack(byte_buffer, idx, order='>', items=1, form='Q')
        (version, length, platform, frame_num, cpu_cycles, num_obj, num_tlvs), idx = self._unpack(byte_buffer, idx,
                                                                                                    items=7, form='I')
        subframe_num, idx = self._unpack(byte_buffer, idx, items=1, form='I')
        return (version, length, platform, frame_num, cpu_cycles, num_obj, num_tlvs, subframe_num), idx
    
    def _parse_header_tlv(self, byte_buffer, idx):
        (tlv_type, tlv_length), idx = self._unpack(byte_buffer, idx, items=2, form='I')
        return (tlv_type, tlv_length), idx
    
    def _parse_msg_detected_points(self, byte_buffer, idx):
        (x,y,z,vel), idx = self._unpack(byte_buffer, idx, items=4, form='f')
       
        return (x,y,z,vel), idx

    def _parse_msg_detected_points_side_info(self,byte_buffer, idx):
        (snr,noise), idx = self._unpack(byte_buffer, idx, items=2, form='H')
        return (snr,noise),idx

    def _parse_msg_azimuth_static_heat_map(self, byte_buffer, idx):
        (imag, real), idx = self._unpack(byte_buffer, idx, items=2, form='h')
        return (imag, real), idx

    def _parse_msg_doppler_static_heat_map(self, byte_buffer, idx):
        value, idx = self._unpack(byte_buffer, idx, items=1, form='h')
        return value, idx
    
    def _parse_msg_range_profile(self, byte_buffer, idx):
        amplitude, idx = self._unpack(byte_buffer, idx, items=1, form='h')    
        return amplitude, idx
    
    def _process2(self, byte_buffer, nframe, graph_dir=None):
        idx = byte_buffer.index(MAGIC_WORD)  # Find start of frame

        header_data, idx = self._parse_header_data(byte_buffer, idx)

        (tlv_type, tlv_length), idx = self._parse_header_tlv(byte_buffer, idx)

        # Detected Points
        if tlv_type != 1: 
            raise ValueError(f"Expected TLV type 1, got {tlv_type}")
        
        num_points=int(tlv_length/16)
        pts=np.zeros((num_points,6),dtype=float)
        
        for i in range(num_points):
            (x, y, z, vel), idx = self._parse_msg_detected_points(byte_buffer, idx)
            pts[i, 0:4] = [x, y, z, vel]
            
        (tlv_type, tlv_length), idx = self._parse_header_tlv(byte_buffer, idx)

        # Side information
        if tlv_type != 7:
            return None
        
        for i in range(num_points):
            (snr, noise), idx = self._parse_msg_detected_points_side_info(byte_buffer, idx)
            pts[i, 4:6] = [snr, noise]
        
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

        (tlv_type, tlv_length), idx = self._parse_header_tlv(byte_buffer, idx)

        # Range profile 
        if tlv_type != 2: 
            raise ValueError(f"Expected TLV type 2, got {tlv_type}")
        
        range_bins = self.config_params['numRangeBins']
        range_profile = np.zeros(range_bins, dtype=np.int32)
        
        for bin_idx in range(self.config_params['numRangeBins']):
            amplitude, idx = self._parse_msg_range_profile(byte_buffer, idx)
            # Normalize and convert to dB scale
            range_profile[bin_idx] = (amplitude / 256) * (20 * np.log10(2))  
        
        (tlv_type, tlv_length), idx = self._parse_header_tlv(byte_buffer, idx)

        # Noise profile 
        if tlv_type != 3: 
            raise ValueError(f"Expected TLV type 2, got {tlv_type}")
        
        noise_profile = np.zeros(range_bins, dtype=np.int32)

        for bin_idx in range(self.config_params['numRangeBins']):
            noise, idx = self._parse_msg_range_profile(byte_buffer, idx)
            # Normalize and convert to dB scale
            noise_profile[bin_idx] = (noise / 256) * (20 * np.log10(2))  
        
        draw_range_profile(range_profile, noise_profile=noise_profile, graph_dir=graph_dir)

        (tlv_type, tlv_length), idx = self._parse_header_tlv(byte_buffer, idx)

        # Azimuth heatmap
        if tlv_type != 8:
            raise ValueError(f"Expected TLV type 8, got {tlv_type}")
        
        azimuth_map = np.zeros((self.num_virtual_ant, self.config_params['numRangeBins'], 2),dtype=np.int16)
        for bin_idx in range(self.config_params['numRangeBins']):
            for ant in range(self.num_virtual_ant):
                azimuth_map[ant][bin_idx][:], idx = self._parse_msg_azimuth_static_heat_map(byte_buffer, idx)

        draw_heatmap(azimuth_map, nframe, HorV='V', graph_dir=graph_dir)
        draw_heatmap(azimuth_map, nframe, HorV='H', graph_dir=graph_dir)

        (tlv_type, tlv_length), idx = self._parse_header_tlv(byte_buffer, idx)

        if tlv_type != 5:
            raise ValueError(f"Expected TLV type 5, got {tlv_type}")
        
        # Doppler heatmap
        range_bins = int(self.config_params['numRangeBins'])
        doppler_bins = int(self.config_params['numDopplerBins'])
        doppler_map = np.zeros((doppler_bins, range_bins), dtype=np.float16)

        for bin_idx in range(range_bins):
            for doppler_idx in range(doppler_bins):
                value, idx = self._parse_msg_doppler_static_heat_map(byte_buffer, idx)
                # Store complex values as a tuple
                doppler_map[doppler_idx][bin_idx] = value
        
        doppler_map = doppler_map / np.max(np.abs(doppler_map))
        doppler_map = np.fft.fftshift(doppler_map, axes=0) 
        doppler_map = (doppler_map - np.min(doppler_map)) / (np.max(doppler_map) - np.min(doppler_map))

        doppler_axis = np.linspace(-doppler_bins/2, doppler_bins/2 - 1, doppler_bins) * self.config_params['dopplerResolutionMps']
        
        draw_doppler_heatmap(doppler_map, doppler_axis, graph_dir=graph_dir)
        return 
    
    def close(self):
        self.cli_port.write('sensorStop\n'.encode())
        self.cli_port.close()
        self.data_port.close()