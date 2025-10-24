import torch
from torch.utils.data import DataLoader
from dataset import GestureDataset
from model import GestureRNN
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

# Impostazioni deterministiche per cuDNN
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -----------------------------
# 2. Configurazioni
# -----------------------------
test_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/test"
batch_size = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 3. Dataset e DataLoader
# -----------------------------
test_dataset = GestureDataset(test_folder)

# DataLoader deterministico
g = torch.Generator()
g.manual_seed(seed)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,  # di solito shuffle=False per test
    generator=g
)

# -----------------------------
# 4. Modello
# -----------------------------
model = GestureRNN(input_size=174, hidden_size=128, num_layers=2, num_classes=4).to(device)
model.load_state_dict(torch.load("gesture_rnn.pth", map_location=device))
model.eval()  # modalità valutazione

# -----------------------------
# 5. Valutazione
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
