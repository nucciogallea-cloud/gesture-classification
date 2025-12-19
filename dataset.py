import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class GestureDataset(Dataset):
    def __init__(self, root_dir, max_len=373, class_map=None):
        """
        Dataset per gesture recognition.
        Controlli integrati per assicurarsi che la cartella e i CSV siano corretti.
        """
        assert os.path.isdir(root_dir), f"Cartella {root_dir} non trovata!"
        
        self.root_dir = root_dir
        self.max_len = max_len
        self.data = []
        self.labels = []

        # Se non viene passato class_map, lo creiamo
        if class_map is None:
            self.class_map = {cls: idx for idx, cls in enumerate(sorted(os.listdir(root_dir)))}
        else:
            self.class_map = class_map

        for cls_name, label in self.class_map.items():
            cls_folder = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_folder):
                continue

            for file_name in os.listdir(cls_folder):
                if file_name.endswith(".csv"):
                    file_path = os.path.join(cls_folder, file_name)
                    df = pd.read_csv(file_path).dropna()
                    if len(df) == 0:
                        continue

                    seq = df.to_numpy(dtype="float32")

                    if len(seq) > self.max_len:
                        seq = seq[:self.max_len]
                    else:
                        pad = np.zeros((self.max_len - len(seq), seq.shape[1]), dtype="float32")
                        seq = np.vstack([seq, pad])

                    self.data.append(seq)
                    self.labels.append(label)

        assert len(self.data) > 0, "Nessun dato trovato nel dataset!"
        print(f"Dataset caricato: {len(self.data)} samples, shape esempio: {self.data[0].shape}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)
