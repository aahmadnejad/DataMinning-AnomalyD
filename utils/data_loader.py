import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import pickle

class TimeSeriesDataset(Dataset):
    def __init__(self, data, labels, window_size=100):
        self.data = data
        self.labels = labels
        self.window_size = window_size
        
    def __len__(self):
        return len(self.data) - self.window_size + 1
    
    def __getitem__(self, idx):
        x = torch.FloatTensor(self.data[idx:idx + self.window_size])
        y = torch.FloatTensor(self.labels[idx:idx + self.window_size])
        return x, y

def load_dataset(dataset_name, data_path="./Datasets"):
    if dataset_name == "MSL":
        train_data = np.load(f"{data_path}/MSL/MSL_train.npy")
        test_data = np.load(f"{data_path}/MSL/MSL_test.npy")
        test_labels = np.load(f"{data_path}/MSL/MSL_test_label.npy")
        
    elif dataset_name == "SMAP":
        train_data = np.load(f"{data_path}/SMAP/SMAP_train.npy")
        test_data = np.load(f"{data_path}/SMAP/SMAP_test.npy")
        test_labels = np.load(f"{data_path}/SMAP/SMAP_test_label.npy")
        
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    test_data = scaler.transform(test_data)
    
    train_labels = np.zeros(train_data.shape[0])
    
    return train_data, test_data, train_labels, test_labels, scaler

def create_data_loaders(dataset_name, window_size=100, batch_size=64):
    train_data, test_data, train_labels, test_labels, scaler = load_dataset(dataset_name)
    
    train_dataset = TimeSeriesDataset(train_data, train_labels, window_size)
    test_dataset = TimeSeriesDataset(test_data, test_labels, window_size)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    
    return train_loader, test_loader, scaler

def get_data_dims(dataset_name):
    train_data, _, _, _, _ = load_dataset(dataset_name)
    return train_data.shape[1]