import torch
from dataset import GestureDataset

# Modifica questo percorso con quello corretto su Google Drive
train_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/train"

# Crea il dataset
dataset = GestureDataset(root_dir=train_folder)

# Controlla il numero di sample caricati
print(f"Numero di sample: {len(dataset)}\n")

# Mostra il primo sample
if len(dataset) > 0:
    sequence, label = dataset[0]
    print("Shape della sequenza:", sequence.shape)  # seq_len x num_features
    print("Label:", label)
else:
    print("Nessun dato trovato nel percorso specificato.")
