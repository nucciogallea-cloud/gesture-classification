import os
import pandas as pd
import torch
from torch.utils.data import Dataset

class GestureDataset(Dataset):
    def __init__(self, root_dir, classes=None, transform=None):
        """
        Dataset per gesture recognition dai CSV.
        Args:
            root_dir (str): percorso alla cartella 'train' o 'test'
            classes (list, optional): lista delle classi da considerare
            transform (callable, optional): trasformazione opzionale sui dati
        """
        self.root_dir = root_dir
        self.transform = transform
        self.data = []
        self.labels = []

        # Se non specificato, prendo tutte le sottocartelle
        if classes is None:
            classes = sorted(os.listdir(root_dir))
        self.classes = classes
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        # Ciclo sulle classi e CSV
        for cls_name in classes:
            cls_folder = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_folder):
                continue
            for file_name in os.listdir(cls_folder):
                if file_name.endswith(".csv"):
                    file_path = os.path.join(cls_folder, file_name)
                    df = pd.read_csv(file_path)
                    # seleziono solo colonne numeriche
                    df = df.select_dtypes(include=["float64", "int64"])
                    self.data.append(df.values.astype('float32'))
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sequence = torch.tensor(self.data[idx])  # shape: seq_len x num_features
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.transform:
            sequence = self.transform(sequence)
        return sequence, label

