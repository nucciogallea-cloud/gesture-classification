import os                      #per navigare nelle cartelle
import pandas as pd            #per leggere i file CSV
import numpy as np             #per operazioni numeriche e padding
import torch                   
from torch.utils.data import Dataset  #base class per i dataset PyTorch

#creazione classe custom per il dataset
class GestureDataset(Dataset):
    def __init__(self, root_dir, max_len=373, class_map=None):
        """
        Dataset per gesture recognition.
        -root_dir: cartella principale contenente sottocartelle delle classi
        -max_len: lunghezza massima sequenze, per padding/troncamento
        -class_map: mappa {nome_classe: indice} per mantenere ordine coerente
        """
        #controllo che la cartella esista
        assert os.path.isdir(root_dir), f"Cartella {root_dir} non trovata!"
        
        self.root_dir = root_dir   #salvataggio cartella principale
        self.max_len = max_len     #salvataggio lunghezza massima
        self.data = []             #lista dove saranno salvate le sequenze
        self.labels = []           #lista dove saranno salvate le label corrispondenti

        #se non viene fornita una mappa delle classi, viene creata automaticamente
        if class_map is None:
            #ordiniamo alfabeticamente i nomi delle classi per avere label deterministiche
            self.class_map = {cls: idx for idx, cls in enumerate(sorted(os.listdir(root_dir)))}
        else:
            self.class_map = class_map

        #iteriamo su ogni classe
        for cls_name, label in self.class_map.items():
            cls_folder = os.path.join(root_dir, cls_name)  #percorso della sottocartella
            if not os.path.isdir(cls_folder):             #skip se non esiste
                continue

            #iteriamo su tutti i file CSV nella sottocartella
            for file_name in os.listdir(cls_folder):
                if file_name.endswith(".csv"):          #consideriamo solo CSV
                    file_path = os.path.join(cls_folder, file_name)
                    df = pd.read_csv(file_path).dropna()  # rimozione righe con NaN
                    if len(df) == 0:                     #skip se file vuoto
                        continue

                    #conversione del DataFrame in numpy array float32
                    seq = df.to_numpy(dtype="float32")

                    #se la sequenza è più lunga di max_len, troncamento
                    if len(seq) > self.max_len:
                        seq = seq[:self.max_len]
                    else:
                        #se più corta, aggiungiamo padding di zeri
                        pad = np.zeros((self.max_len - len(seq), seq.shape[1]), dtype="float32")
                        seq = np.vstack([seq, pad])  # concatenazione verticale

                    #aggiungiamo sequenza e label alle liste
                    self.data.append(seq)
                    self.labels.append(label)

        #controllo finale: il dataset non deve essere vuoto
        assert len(self.data) > 0, "Nessun dato trovato nel dataset!"
        # Informazioni generali sul dataset
        print(f"Dataset caricato: {len(self.data)} samples, shape esempio: {self.data[0].shape}")

    def __len__(self):
        # Restituisce il numero di sample
        return len(self.data)

    def __getitem__(self, idx):
        #restituisce la sequenza e la label come tensori PyTorch
        return torch.tensor(self.data[idx], dtype=torch.float32), \
               torch.tensor(self.labels[idx], dtype=torch.long)

