import torch
import torch.nn as nn

class GestureRNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, num_classes=4, dropout=0.3):
        super(GestureRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer con dropout tra layer
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0)
        
        # Fully connected per classificazione
        self.fc = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        # x: [batch_size, seq_len, input_size]
        out, _ = self.rnn(x)  # h0/c0 inizializzati a zero automaticamente
        out = out[:, -1, :]   # ultimo timestep
        out = self.fc(out)
        return out
