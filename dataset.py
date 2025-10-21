import torch
from sklearn.preprocessing import StandardScaler
import pandas as pd

class GestureDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path):
        # Carica i dati
        self.data = pd.read_csv(csv_path)
        
        # Supponiamo che la colonna target sia l'ultima
        self.features = self.data.iloc[:, :-1].values  # Tutte le colonne tranne l'ultima
        self.labels = self.data.iloc[:, -1].values  # L'ultima colonna è la target label
        
        # Standardizzazione dei dati (features)
        self.scaler = StandardScaler()
        self.features = self.scaler.fit_transform(self.features)  # Standardizza le features
        
        # Conversione in tensori
        self.features = torch.tensor(self.features, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
