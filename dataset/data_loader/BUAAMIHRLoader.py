"""The dataloader for BUAA-MIHR dataset.

Details for the BUAA-MIHR Dataset see https://github.com/xilin1991/Large-scale-Multi-illumination-HR-Database#large-scale-multi-illumination-hr-database-rppg-dataset.
If you use this dataset, please cite this paper:
Xi, L., Chen, W., Zhao, C., Wu, X., & Wang, J. (2020, November). Image enhancement for remote photoplethysmography in a low-light environment. In 2020 15th IEEE International Conference on Automatic Face and Gesture Recognition (FG 2020) (pp. 1-7). IEEE.
"""
import os
import cv2
import glob
import numpy as np
import re

from scipy.__config__ import get_info
from .BaseLoader import BaseLoader
from multiprocessing import Pool, Process, Value, Array, Manager
from tqdm import tqdm
import pandas as pd
import scipy.io as sio
import sys
import itertools
from warnings import simplefilter
# from dataset.data_loader.process_tool import *
from scipy.signal import butter, filtfilt
import math

simplefilter(action='ignore', category=FutureWarning)

class BUAAMIHRLoader(BaseLoader):
    """The data loader for the MMPD dataset."""

    def __init__(self, name, data_path, config_data):
        """Initializes an BUAA-MIHR dataloader.
            Args:
                data_path(str): path of a folder which stores raw video and bvp data.
                e.g. data_path should be mat_dataset" for below dataset structure:
                -----------------
                     mat_dataset/
                     |   |-- subject1/
                     |       |-- lux1.0
                     |       |-- lux15.8
                     |       |...
                -----------------
                name(string): name of the dataloader.
                config_data(CfgNode): data settings(ref:config.py).
        """
        self.info = config_data.INFO
        super().__init__(name, data_path, config_data)


    def get_raw_data(self, raw_data_path):
        """Returns data directories under the path(For BUAA-MIHR dataset)."""

        data_dirs = sorted(glob.glob(raw_data_path + os.sep + 'Sub *'))
        if not data_dirs:
            raise ValueError(self.dataset_name + ' data paths empty!')
        dirs = list()
        for data_dir in data_dirs:
            subject = int(os.path.split(data_dir)[-1][4:])
            subject_dirs = os.listdir(data_dir) # subject lux dir list 
            temp_index = 0
            for lux_dir in subject_dirs:
                dirs.append({'index': temp_index, 
                             'path': data_dir+os.sep+lux_dir,
                             'subject': subject})
        return dirs

    def split_raw_data(self, data_dirs, begin, end):
        """Returns a subset of data dirs, split with begin and end values, 
        and ensures no overlapping subjects between splits"""

        # return the full directory
        if begin == 0 and end == 1:
            return data_dirs
        
        data_info = dict()
        for data in data_dirs:
            index = data['index']
            data_dir = data['path']
            subject = data['subject']
            # creates a dictionary of data_dirs indexed by subject number
            if subject not in data_info:  # if subject not in the data info dictionary
                data_info[subject] = list()  # make an emplty list for that subject
            # append a tuple of the filename, subject num, trial num, and chunk num
            data_info[subject].append(data)
        subj_list = list(data_info.keys())  # all subjects by number ID
        subj_list = sorted(subj_list)
        num_subjs = len(subj_list)  # number of unique subjects

        # get split of data set (depending on start / end)
        subj_range = list(range(num_subjs))
        if begin != 0 or end != 1:
            subj_range = list(range(int(begin*num_subjs), int(end*num_subjs)))
        print('used subject ids for split:', [subj_list[i] for i in subj_range])

        # compile file list
        data_dirs_new = list()
        for i in subj_range:
            subj_num = subj_list[i]
            data_dirs_new += data_info[subj_num]

        return data_dirs_new

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        """  Invoked by preprocess_dataset for multi_process.   """
        frames, lux = self.read_video(data_dirs[i]['path'])
        bvps = self.read_wave(data_dirs[i]['path'])
        if bvps is None:
            raise ValueError(f"{data_dirs[i]['path']} is bvp is None!")
            return
        saved_filename = 'subject' + str(data_dirs[i]['subject'])
        saved_filename += f'_L{lux}'

        frames = (np.round(frames * 255)).astype(np.uint8)
        target_length = frames.shape[0]
        bvps = BaseLoader.resample_ppg(bvps, target_length)
        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)

        input_name_list, label_name_list = self.save_multi_process(frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

    def build_file_list_retroactive(self, data_dirs, begin, end):
        """ If a file list has not already been generated for a specific data split build a list of files 
        used by the dataloader for the data split. Eg. list of files used for 
        train / val / test. Also saves the list to a .csv file.

        Args:
            data_dirs(List[str]): a list of video_files.
            begin(float): index of begining during train/val split.
            end(float): index of ending during train/val split.
        Returns:
            None (this function does save a file-list .csv file to self.file_list_path)
        """

        # get data split based on begin and end indices.
        data_dirs_subset = self.split_raw_data(data_dirs, begin, end)

        # generate a list of unique raw-data file names
        filename_list = []
        for i in range(len(data_dirs_subset)):
            filename_list.append(data_dirs_subset[i]['subject'])
        filename_list = list(set(filename_list))  # ensure all indexes are unique

        # generate a list of all preprocessed / chunked data files
        file_list = []
        # print("cached path:",self.cached_path,filename_list)
        # print(data_dirs_subset)
        for fname in filename_list:
            processed_file_data = list(glob.glob(self.cached_path + os.sep + "subject{0}_*_input*.npy".format(fname)))
            file_list += processed_file_data

        if not file_list:
            raise ValueError(self.dataset_name,
                             'File list empty. Check preprocessed data folder exists and is not empty.')

        file_list_df = pd.DataFrame(file_list, columns=['input_files'])
        os.makedirs(os.path.dirname(self.file_list_path), exist_ok=True)
        file_list_df.to_csv(self.file_list_path)  # save file list to .csv
    
    @staticmethod
    def read_video(dir_path):
        """Reads a video file, returns frames(T,H,W,3)"""
        try:
            avi_files = glob.glob(os.path.join(dir_path, '*.avi'))
            VidObj = cv2.VideoCapture(avi_files[0])
            lux = avi_files[0].split(os.sep)[-1].split('_')[0][3:]
            success, frame = VidObj.read()
            frames = list()
            while success:
                frame = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2RGB)
                frame = np.asarray(frame)
                frames.append(frame)
                success, frame = VidObj.read()
        except Exception as e:
            print(f"Error in reading {dir_path} folder video: {e}")
        return np.asarray(frames),lux
    
    @staticmethod
    def read_wave(dir_path):
        """Reads a ppg signal file."""
        try:
            ppg_files = glob.glob(os.path.join(dir_path, '*.mat'))
            print(len(ppg_files))
            if len(ppg_files) > 0:
                ppg = sio.loadmat(ppg_files[0])
                if ppg['PPG'][0][0][1].reshape(-1) is None:
                    ppg_files = glob.glob(os.path.join(dir_path,"*_wave.csv"))
                    if len(ppg_files) > 0:
                        with open(ppg_files[0],'r') as f:
                            data = f.readlines()
                            rppg = [eval(d) for d in data]
                            return np.array(rppg)
                return ppg['PPG'][0][0][1].reshape(-1)
            else:
                ppg_files = glob.glob(os.path.join(dir_path,"*_wave.csv"))
                if len(ppg_files) > 0:
                    with open(ppg_files[0],'r') as f:
                        data = f.readlines()
                        rppg = [eval(d) for d in data]
                        return np.array(rppg)
        except Exception as e:
            print(f"Error in reading {dir_path} folder mat file : {e}")
    
    def load_preprocessed_data(self):
        """ Loads the preprocessed data listed in the file list.

        Args:
            None
        Returns:
            None
        """
        file_list_path = self.file_list_path  # get list of files in
        file_list_df = pd.read_csv(file_list_path)
        inputs_temp = file_list_df['input_files'].tolist()
        inputs = []
        for each_input in inputs_temp:
            info = each_input.split(os.sep)[-1].split('_')
            light = float(info[1][1:])
            
            if (light in self.info.LIGHT):
                inputs.append(each_input)
        if not inputs:
            raise ValueError(self.dataset_name + ' dataset loading data error!')
        inputs = sorted(inputs)  # sort input file name list
        labels = [input_file.replace("input", "label") for input_file in inputs]
        self.inputs = inputs
        self.labels = labels
        self.preprocessed_data_len = len(inputs)
    

if __name__ == "__main__":
    BUAAMIHRLoader("BUAAMIHR","/data2/liufy/rPPG/BUAA-MIHR/",)