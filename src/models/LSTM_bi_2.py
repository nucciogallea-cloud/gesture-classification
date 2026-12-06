import torch
import torch.nn as nn

class GestureRNN(nn.Module):
    def __init__(self, input_size, hidden_size=192, num_layers=2, num_classes=4, dropout=0.25):
        super(GestureRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM bidirezionale con dropout tra layer
        self.rnn = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # MLP intermedio con BatchNorm
        self.fc1 = nn.Linear(hidden_size * 2, 128)  # *2 perché bidirezionale
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        # x: [batch_size, seq_len, input_size]
        out, _ = self.rnn(x)  # h0/c0 inizializzati a zero automaticamente
        out = out[:, -1, :]   # prende l'ultimo timestep
        
        out = self.fc1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out
