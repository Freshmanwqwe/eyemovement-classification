import torch
import json
from torch.utils.data import Dataset
from config import Config

class EyeDataset(Dataset):
    def __init__(self, data_path, exp_name):
        self.root_dir = data_path
        self.exp_name = exp_name
        with open(data_path, 'r', encoding='utf-8') as file:
            data_load = json.load(file)
        self.data = []
        for item in data_load:
            if item['label'][Config.LABEL_NAME] == "/":
                continue
            self.data.append(item)
    
    def __getitem__(self, index):
        data = []
        for item in self.data[index]['data'][self.exp_name]:
            if item == "-" or item == "":
                data.append(0)
            else:
                data.append(float(item))
        label = 0 if float(self.data[index]['label'][Config.LABEL_NAME]) >= 26 else 1
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
    
    def __len__(self):
        return len(self.data)
    