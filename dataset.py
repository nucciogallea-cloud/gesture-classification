import torch
from torch.utils.data import Dataset
import pandas as pd
from sklearn.preprocessing import LabelEncoder

class GestureDataset(Dataset):
    def __init__(self, csv_path):
        #caricamento del CSV in un dataframe pandas
        self.df = pd.read_csv(csv_path)
        
        #separazione delle features dalla colonna target
        self.features = self.df.drop('target', axis=1).values.astype('float32')
        
        #encoding delle etichette 
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(self.df['target'])
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx])
        y = torch.tensor(self.labels[idx]).long()
        return x, y
