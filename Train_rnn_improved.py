import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset_2 import GestureDataset
from RNN_improved import GestureRNNImproved
import random
import numpy as np

# -----------------------------
# 1. Impostare seed per riproducibilità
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
num_epochs = 50
patience = 10  # Early stopping se la validation accuracy non migliora per 5 epoche
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 3. Dataset e DataLoader
# -----------------------------
full_dataset = GestureDataset(train_folder)
num_train = int(len(full_dataset) * 0.8)
num_val = len(full_dataset) - num_train
train_dataset, val_dataset = random_split(
    full_dataset, [num_train, num_val], generator=torch.Generator().manual_seed(seed)
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# -----------------------------
# 4. Modello, Loss, Optimizer, Scheduler
# -----------------------------
model = GestureRNNImproved(input_size=174, hidden_size=128, num_layers=1, num_classes=4).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

# -----------------------------
# 5. Training loop con validation e early stopping
# -----------------------------
best_val_acc = 0.0
epochs_no_improve = 0

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for sequences, labels in train_loader:
        sequences = sequences.float().to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_train_loss = running_loss / len(train_loader)

    # -----------------------------
    # Validation
    # -----------------------------
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for sequences, labels in val_loader:
            sequences = sequences.float().to(device)
            labels = labels.to(device)
            
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_val_loss = val_loss / len(val_loader)
    val_acc = 100 * correct / total
    
    print(f"Epoch [{epoch+1}/{num_epochs}]  Train Loss: {avg_train_loss:.4f}  Val Loss: {avg_val_loss:.4f}  Val Acc: {val_acc:.2f}%")

    # -----------------------------
    # Early stopping basato sulla validation accuracy
    # -----------------------------
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "gesture_rnn_bidirectional.pth")

        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping al epoch {epoch+1}")
            break

    # -----------------------------
    # Scheduler step e log manuale del learning rate
    # -----------------------------
    old_lr = optimizer.param_groups[0]['lr']
    scheduler.step(avg_val_loss)

    new_lr = optimizer.param_groups[0]['lr']
    if new_lr != old_lr:
        print(f"Learning rate ridotto: {old_lr:.6f} -> {new_lr:.6f}")

print("Training completato. Modello migliore salvato come gesture_rnn_bidirectional.pth")

        
