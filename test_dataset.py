from dataset import GestureDataset
from torch.utils.data import DataLoader

# Percorso alla cartella train
train_dir = "DYLEM-GRID-cleaned/train"

# Lista delle classi
classes = ["zoom", "waving", "finger_wagging", "air_quotes"]

# Crea il dataset
dataset = GestureDataset(root_dir=train_dir, classes=classes)

# Controlla lunghezza dataset
print(f"Numero di sample: {len(dataset)}")

# Prendi un sample a caso
sequence, label = dataset[0]
print(f"Shape della sequenza: {sequence.shape}")
print(f"Label: {label}")

# Usa DataLoader per vedere un batch
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
for batch_seq, batch_labels in dataloader:
    print(f"Batch shape: {batch_seq.shape}")
    print(f"Batch labels: {batch_labels}")
    break  # Basta un batch per test
