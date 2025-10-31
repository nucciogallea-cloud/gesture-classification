import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset_2 import GestureDataset
from model_2 import GestureRNN
import random
import numpy as np

# -----------------------------
# 1. Seed per riproducibilità
# -----------------------------
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -----------------------------
# 2. Configurazioni
# -----------------------------
train_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/train"
batch_size = 8
learning_rate = 0.001
num_epochs = 20
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 3. Dataset e DataLoader
# -----------------------------
train_dataset = GestureDataset(train_folder)
input_size = train_dataset[0][0].shape[1]  # dinamico
num_classes = len(train_dataset.class_map)

g = torch.Generator()
g.manual_seed(seed)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    generator=g
)

# -----------------------------
# 4. Modello, Loss, Optimizer
# -----------------------------
model = GestureRNN(input_size=input_size, hidden_size=128, num_layers=2, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# -----------------------------
# 5. Training loop
# -----------------------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for sequences, labels in train_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # stabilizza LSTM
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

# -----------------------------
# 6. Salvataggio modello
# -----------------------------
torch.save(model.state_dict(), "gesture_rnn.pth")
print("Modello salvato come gesture_rnn.pth")
