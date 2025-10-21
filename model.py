import torch
import torch.nn as nn
import torch.nn.functional as F

class FeedForwardNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(FeedForwardNN, self).__init__()
        # Primo layer hidden
        self.fc1 = nn.Linear(input_size, hidden_size)
        # Secondo layer hidden
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        # Output layer
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Passaggio attraverso il primo hidden layer con ReLU
        x = F.relu(self.fc1(x))
        # Passaggio attraverso il secondo hidden layer con ReLU
        x = F.relu(self.fc2(x))
        # Passaggio attraverso l'output layer
        x = self.fc3(x)
        return x

