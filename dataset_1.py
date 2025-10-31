import os
import pandas as pd
import torch
from torch.utils.data import Dataset

class GestureDataset(Dataset):
    def __init__(self, root_dir, transform=None, preload=False):
        """
        Args:
            root_dir (string): Directory con le sottocartelle dei target (es. train o test)
            transform (callable, optional): Trasformazioni da applicare ai dati
            preload (bool): Se True, carica tutti i CSV in memoria (più veloce ma più RAM)
        """
        self.root_dir = root_dir
        self.transform = transform
        self.preload = preload

        self.data = []
        self.labels = []
        self.file_paths = []

        # 🔒 Classi ordinate alfabeticamente → mappatura deterministica
        class_names = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_map = {cls_name: idx for idx, cls_name in enumerate(class_names)}

        # 🔁 Scansiona tutte le sottocartelle
        for cls_name, label in self.class_map.items():
            cls_folder = os.path.join(root_dir, cls_name)
            for file_name in os.listdir(cls_folder):
                if file_name.endswith(".csv"):
                    file_path = os.path.join(cls_folder, file_name)
                    self.file_paths.append(file_path)
                    self.labels.append(label)

                    # Se preload=True, carica subito in memoria
                    if self.preload:
                        df = pd.read_csv(file_path).dropna()
                        if df.shape[0] > 0:
                            self.data.append(df.values)
                        else:
                            self.data.append(None)  # placeholder

        print(f"📂 Dataset caricato da: {root_dir}")
        print(f"🔢 Classi trovate ({len(self.class_map)}): {self.class_map}")
        print(f"📈 Numero totale di sample: {len(self.file_paths)}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.preload and self.data[idx] is not None:
            sequence_data = self.data[idx]
        else:
            # Caricamento lazy dal file CSV
            file_path = self.file_paths[idx]
            df = pd.read_csv(file_path).dropna()
            sequence_data = df.values

        sequence = torch.tensor(sequence_data, dtype=torch.float32)  # [seq_len, num_features]

        if self.transform:
            sequence = self.transform(sequence)

        return sequence, label


# 💡 Esempio di utilizzo in Colab:
# train_path = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/train"
# dataset = GestureDataset(root_dir=train_path, preload=False)
# sequence, label = dataset[0]
# print(sequence.shape, label)
