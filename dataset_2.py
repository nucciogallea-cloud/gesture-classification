import os
import pandas as pd
import torch
from torch.utils.data import Dataset

class GestureDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): cartella contenente le sottocartelle delle classi (train/test)
            transform (callable, optional): trasformazioni da applicare ai dati
        """
        self.root_dir = root_dir
        self.transform = transform
        self.data = []
        self.labels = []

        # Class map deterministica
        self.class_map = {cls_name: idx for idx, cls_name in enumerate(sorted(os.listdir(root_dir)))}

        # Carica tutti i CSV
        for cls_name, label in self.class_map.items():
            cls_folder = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_folder):
                continue
            for file_name in os.listdir(cls_folder):
                if file_name.endswith(".csv"):
                    file_path = os.path.join(cls_folder, file_name)
                    df = pd.read_csv(file_path).dropna()
                    if df.shape[0] > 0:
                        self.data.append(df.values)
                        self.labels.append(label)

        print(f"Numero di sample: {len(self.data)}, shape esempio: {self.data[0].shape}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sequence = torch.tensor(self.data[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.transform:
            sequence = self.transform(sequence)
        return sequence, label
