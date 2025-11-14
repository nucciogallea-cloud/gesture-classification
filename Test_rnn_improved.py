import torch
from torch.utils.data import DataLoader
from dataset_2 import GestureDataset
from RNN_improved import GestureRNNImproved
import random
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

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
test_folder = "/content/drive/MyDrive/DYLEM-GRID_Cleaned/test"
batch_size = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ["Classe1", "Classe2", "Classe3", "Classe4"]  # sostituire con nomi reali

# -----------------------------
# 3. Dataset e DataLoader
# -----------------------------
test_dataset = GestureDataset(test_folder)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# -----------------------------
# 4. Modello
# -----------------------------
model = GestureRNNImproved(input_size=174, hidden_size=128, num_layers=1, num_classes=4).to(device)
model.load_state_dict(torch.load("gesture_rnn_bidirectional.pth", map_location=device))

model.eval()

# -----------------------------
# 5. Valutazione
# -----------------------------
all_labels = []
all_preds = []

with torch.no_grad():
    for sequences, labels in test_loader:
        sequences = sequences.float().to(device)
        labels = labels.to(device)

        outputs = model(sequences)
        _, predicted = torch.max(outputs.data, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

# Calcolo accuracy generale
accuracy = 100 * np.sum(np.array(all_labels) == np.array(all_preds)) / len(all_labels)
print(f"Numero di sample: {len(test_dataset)}, shape esempio: {test_dataset[0][0].shape}")
print(f"Accuratezza sul test set: {accuracy:.2f}%")

# Confusion matrix
conf_matrix = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

# Report dettagliato (precision, recall, f1-score per classe)
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names))
