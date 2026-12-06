import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import confusion_matrix
from src.data.dataset import GestureDataset
from src.models.rnn_model import GestureSimpleRNN


#impostazione device

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU se disponibile, altrimenti CPU
print(f"Device: {device}")

#configurazioni dataset

test_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/test"  #cartella con dati di test
batch_size = 8  #dimensione batch per DataLoader


#Caricamento checkpoint modello

ckpt = torch.load("/content/drive/MyDrive/gesture_rnn.pth", map_location=device)  # carica checkpoint salvato
class_map = ckpt["class_map"]        # mappa delle classi salvata
input_size = ckpt["input_size"]      #numero di feature in input
max_len = ckpt["max_len"]            # lunghezza sequenza massima

#creazione modello e caricamento pesi
model = GestureSimpleRNN(input_size=input_size, num_classes=len(class_map)).to(device)
model.load_state_dict(ckpt["model_state"])  #carica i pesi salvati
model.eval()  #modalità valutazione (disabilita dropout/batchnorm)


#dataset e DataLoader per test

test_dataset = GestureDataset(test_folder, max_len=max_len, class_map=class_map)  # dataset test con padding coerente
test_loader = DataLoader(test_dataset, batch_size=batch_size)  #dataLoader senza shuffle per test


#valutazione del modello

all_y = []      # lista per salvare le labels vere
all_pred = []   # lista per salvare le predizioni del modello

with torch.no_grad():  # disabilita il calcolo dei gradienti
    for x, y in test_loader:  # ciclo sui batch
        x, y = x.to(device), y.to(device)  # porta dati su GPU/CPU
        out = model(x)                     # forward pass
        preds = out.argmax(dim=1)          # classe predetta per ogni sample
        all_y.extend(y.cpu().numpy())      # aggiunge labels vere alla lista
        all_pred.extend(preds.cpu().numpy())  # aggiunge predizioni alla lista


#calcolo metriche
acc = 100 * np.mean(np.array(all_y) == np.array(all_pred))  #accuracy in percentuale
print(f"Test accuracy: {acc:.2f}%")

# confusion matrix 
print("Confusion matrix:")
print(confusion_matrix(all_y, all_pred))

