import torch
import torch.nn as nn

class GestureSimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, num_classes=4):
        super(GestureSimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # RNN semplice
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        
        # Fully connected per classificazione
        self.fc = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        # x: [batch_size, seq_len, input_size]
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out
