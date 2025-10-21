import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import GestureDataset 
from model import FeedForwardNN

def train_model(csv_path, input_size, hidden_size, output_size, batch_size=32, lr=0.01, epochs=20):
    #caricamento del dataset 
    dataset = GestureDataset(csv_path)
    
    #divisione del dataset in train (80%) e test (20%)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    #dataLoader per train e test
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    #inizializzazione modello, loss, ottimizzatore
    model = FeedForwardNN(input_size, hidden_size, output_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    #loop di training
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        avg_train_loss = running_loss / len(train_loader)
        
        #fase di test dopo ogni epoca
        model.eval()
        correct = 0
        total = 0
        test_loss = 0.0
        with torch.no_grad():
            for inputs, labels in test_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                test_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_test_loss = test_loss / len(test_loader)
        accuracy = 100 * correct / total
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f} - Test Loss: {avg_test_loss:.4f} - Test Accuracy: {accuracy:.2f}%")
    
    # salvataggio del modello
    torch.save(model.state_dict(), "model.pth")
    print("Training completato e modello salvato come model.pth")

if __name__ == "__main__":
    csv_path = "DYLEM-GRID_Statistic.csv"
    input_size = 696
    hidden_size = 128
    output_size = 4
    train_model(csv_path, input_size, hidden_size, output_size)

