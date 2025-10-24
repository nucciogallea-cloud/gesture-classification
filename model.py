import torch
import torch.nn as nn

class GestureRNN(nn.Module):
    def __init__(self, input_size=174, hidden_size=128, num_layers=2, num_classes=4, dropout=0.2):
        super(GestureRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # RNN layer (puoi usare LSTM o GRU)
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        
        # Fully connected per classificazione
        self.fc = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        # x: [batch_size, seq_len, input_size]
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.rnn(x, (h0, c0))  # out: [batch_size, seq_len, hidden_size]
        
        # Prendiamo solo l'output dell'ultimo timestep
        out = out[:, -1, :]  # [batch_size, hidden_size]
        out = self.fc(out)   # [batch_size, num_classes]
        return out
