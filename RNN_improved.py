import torch
import torch.nn as nn

class GestureRNNImproved(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, num_classes=4, dropout=0.3, bidirectional=True):
        super(GestureRNNImproved, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        #RNN con dropout e bidirezionalità
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            nonlinearity='tanh',
            bidirectional=bidirectional
        )

        #layerNorm sul timestep finale per stabilizzare l'addestramento
        self.ln = nn.LayerNorm(hidden_size * self.num_directions)

        # Fully connected finale per classificazione
        self.fc = nn.Linear(hidden_size * self.num_directions, num_classes)

    def forward(self, x):
        # x: [batch_size, seq_len, input_size]
        out, _ = self.rnn(x)  # h0 inizializzato a zero automaticamente
        out = out[:, -1, :]   # prendere l'output dell'ultimo timestep
        out = self.ln(out)
        out = self.fc(out)
        return out
