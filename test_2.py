import torch
from torch.utils.data import DataLoader
from dataset_2 import GestureDataset
from model_2 import GestureRNN
import random
import numpy as np
from sklearn.metrics import confusion_matrix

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
test_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/test"
batch_size = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 3. Dataset e DataLoader
# -----------------------------
test_dataset = GestureDataset(test_folder)
input_size = test_dataset[0][0].shape[1]
num_classes = len(test_dataset.class_map)

g = torch.Generator()
g.manual_seed(seed)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    generator=g
)

# -----------------------------
# 4. Modello
# -----------------------------
model = GestureRNN(input_size=input_size, hidden_size=128, num_layers=2, num_classes=num_classes).to(device)
model.load_state_dict(torch.load("gesture_rnn.pth", map_location=device))
model.eval()

# -----------------------------
# 5. Valutazione
# -----------------------------
all_labels = []
all_preds = []

with torch.no_grad():
    for sequences, labels in test_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)
        
        outputs = model(sequences)
        _, predicted = torch.max(outputs, 1)
        
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

accuracy = 100 * (np.array(all_preds) == np.array(all_labels)).mean()
print(f"Accuratezza sul test set: {accuracy:.2f}%")

# Confusion matrix (opzionale)
cm = confusion_matrix(all_labels, all_preds)
print("Confusion matrix:")
print(cm)
