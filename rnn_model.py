import torch
import torch.nn as nn

class GestureSimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, num_classes=4):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, h_n = self.rnn(x)
        return self.fc(h_n[-1])

if __name__ == "__main__":
    # Controllo rapido del modello
    x = torch.randn(2, 373, 174)  # batch_size=2, seq_len=373, input_size=174
    model = GestureSimpleRNN(input_size=174)
    y = model(x)
    assert y.shape == (2, 4), f"Output shape sbagliata: {y.shape}"
    print("Model test passed!")
