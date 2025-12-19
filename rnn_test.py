import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import confusion_matrix
from dataset import GestureDataset
from rnn_model import GestureSimpleRNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# -----------------------------
# Configurazioni
# -----------------------------
test_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/test"
batch_size = 8

# -----------------------------
# Caricamento checkpoint
# -----------------------------
ckpt = torch.load("/content/drive/MyDrive/gesture_rnn.pth", map_location=device)
class_map = ckpt["class_map"]
input_size = ckpt["input_size"]
max_len = ckpt["max_len"]

model = GestureSimpleRNN(input_size=input_size, num_classes=len(class_map)).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

# -----------------------------
# Dataset e DataLoader
# -----------------------------
test_dataset = GestureDataset(test_folder, max_len=max_len, class_map=class_map)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# -----------------------------
# Valutazione
# -----------------------------
all_y = []
all_pred = []

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        preds = out.argmax(dim=1)
        all_y.extend(y.cpu().numpy())
        all_pred.extend(preds.cpu().numpy())

acc = 100 * np.mean(np.array(all_y) == np.array(all_pred))
print(f"Test accuracy: {acc:.2f}%")
print("Confusion matrix:")
print(confusion_matrix(all_y, all_pred))
