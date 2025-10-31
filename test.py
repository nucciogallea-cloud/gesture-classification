import os
import pandas as pd
import torch
from torch.utils.data import Dataset

class GestureDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Directory con le sottocartelle dei target (es. train o test)
            transform (callable, optional): Trasformazioni da applicare ai dati
        """
        self.root_dir = root_dir
        self.transform = transform
        self.data = []
        self.labels = []

        # Ordiniamo le classi alfabeticamente per garantire determinismo
        class_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_map = {cls_name: idx for idx, cls_name in enumerate(class_names)}

        # Carica tutti i CSV
        for cls_name, label in self.class_map.items():
            cls_folder = os.path.join(root_dir, cls_name)
            for file_name in sorted(os.listdir(cls_folder)):  # ordinamento deterministico dei file
                if file_name.endswith(".csv"):
                    file_path = os.path.join(cls_folder, file_name)
                    df = pd.read_csv(file_path).dropna()
                    if df.shape[0] > 0:
                        self.data.append(df.values)
                        self.labels.append(label)

        print(f"Numero di sample: {len(self.data)}")
        print(f"Class map: {self.class_map}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sequence = torch.tensor(self.data[idx], dtype=torch.float32)  # shape: seq_len x num_features
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.transform:
            sequence = self.transform(sequence)
        return sequence, label


