import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import random
import numpy as np
from dataset import GestureDataset       #import del dataset personalizzato
from rnn_model import GestureSimpleRNN  #import del modello RNN semplice

#impostazione seed per riproducibilità

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True   #per riproducibilità su GPU
torch.backends.cudnn.benchmark = False

#scelta del device (GPU se disponibile, altrimenti CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


#configurazioni

train_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/train"  #cartella train
batch_size = 8
num_epochs = 20
learning_rate = 0.001
max_len = 373  #lunghezza massima delle sequenze (padding/troncamento)


#Dataset e DataLoader

dataset = GestureDataset(train_folder, max_len=max_len)   #creazione dataset
input_size = dataset[0][0].shape[1]                       #numero di feature per timestep
num_classes = len(dataset.class_map)                      #numero classi

#split train/validation
train_len = int(0.8 * len(dataset))
val_len = len(dataset) - train_len
train_ds, val_ds = random_split(dataset, [train_len, val_len])

#dataLoader per batch
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=batch_size)


#modello, loss, optimizer
model = GestureSimpleRNN(input_size=input_size, num_classes=num_classes).to(device)  #modello RNN
criterion = nn.CrossEntropyLoss()  #loss per classificazione multi-classe
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)  #ottimizzatore Adam


#training loop
for epoch in range(num_epochs):
    model.train()       # modalità training
    train_loss = 0

    for x, y in train_loader:           #ciclo sui batch
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()           #reset dei gradienti
        out = model(x)                  #forward pass
        loss = criterion(out, y)        #calcolo loss
        loss.backward()                 #backpropagation
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  #clipping gradienti per stabilità
        optimizer.step()                #aggiornamento pesi
        train_loss += loss.item()       #accumulo loss

    train_loss /= len(train_loader)     #media loss train

    
    #validation
    
    model.eval()                        #modalità evaluation
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():               #disabilita gradiente
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            val_loss += criterion(out, y).item()   #loss validation
            preds = out.argmax(dim=1)              #predizione classe
            correct += (preds == y).sum().item()   #conteggio correct
            total += y.size(0)                     #numero totale sample

    val_loss /= len(val_loader)           # media loss validation
    val_acc = 100 * correct / total       # accuracy validation
    print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f} "
          f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.2f}%")


#salvataggio modello
torch.save({
    "model_state": model.state_dict(),  #pesi del modello
    "class_map": dataset.class_map,     #mappa classi
    "input_size": input_size,           #input_size per future inferenze
    "max_len": max_len                  #lunghezza sequenze
}, "/content/drive/MyDrive/gesture_rnn.pth")
print("Training completato, modello salvato su Drive!")

