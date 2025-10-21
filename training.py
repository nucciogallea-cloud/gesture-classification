import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import GestureDataset 
from model import FNN  # O come hai chiamato la tua rete nel model.py

def train_model(csv_path, input_size, hidden_size, output_size, batch_size=32, lr=0.01, epochs=20):
    #caricamento del dataset
    dataset = GestureDataset(csv_path)
    
    #viene effettuato il dataLoader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    #instanziamento del modello
    model = FNN(input_size, hidden_size, output_size)
    
    #definizione della la loss e dell'ottimizzatore
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    #loop di training
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(dataloader):.4f}")
    
    #salvataggio del modello
    torch.save(model.state_dict(), "model.pth")
    print("Training completato e modello salvato come model.pth")

if __name__ == "__main__":
    csv_path = "DYLEM-GRID_Statistic.csv"
    input_size = 696
    hidden_size = 128
    output_size = 4
    train_model(csv_path, input_size, hidden_size, output_size)
