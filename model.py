import torch
import torch.nn as nn
import torch.nn.functional as F

class FeedForwardNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(FeedForwardNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)# primo layer hidden
        self.fc2 = nn.Linear(hidden_size, output_size)# output layer

    def forward(self, x):
        x = F.relu(self.fc1(x))#attivazione ReLU sul primo layer
        x = self.fc2(x)#output 
        return x
