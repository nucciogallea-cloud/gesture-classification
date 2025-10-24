import torch
from torch.utils.data import DataLoader
from dataset import GestureDataset
from model import GestureRNN

# -----------------------------
# Configurazioni
# -----------------------------
test_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/test"  # cartella test su Drive
batch_size = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Dataset e DataLoader
# -----------------------------
test_dataset = GestureDataset(test_folder)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# -----------------------------
# Modello
# -----------------------------
model = GestureRNN(input_size=174, hidden_size=128, num_layers=2, num_classes=4).to(device)
model.load_state_dict(torch.load("gesture_rnn.pth", map_location=device))
model.eval()

# -----------------------------
# Valutazione
# -----------------------------
correct = 0
total = 0

with torch.no_grad():
    for sequences, labels in test_loader:
        sequences = sequences.float().to(device)
        labels = labels.to(device)
        
        outputs = model(sequences)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Accuratezza sul test set: {accuracy:.2f}%")
