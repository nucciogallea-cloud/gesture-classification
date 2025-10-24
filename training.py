import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import GestureDataset
from model import GestureRNN

# -----------------------------
# Configurazioni
# -----------------------------
train_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/train"  # cartella train su Drive
batch_size = 8
learning_rate = 0.001
num_epochs = 20
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Dataset e DataLoader
# -----------------------------
train_dataset = GestureDataset(train_folder)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# -----------------------------
# Modello, Loss, Optimizer
# -----------------------------
model = GestureRNN(input_size=174, hidden_size=128, num_layers=2, num_classes=4).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# -----------------------------
# Training loop
# -----------------------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for sequences, labels in train_loader:
        sequences = sequences.float().to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

# -----------------------------
# Salvataggio del modello
# -----------------------------
torch.save(model.state_dict(), "gesture_rnn.pth")
print("Modello salvato come gesture_rnn.pth")

