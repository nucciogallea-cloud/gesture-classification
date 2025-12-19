import torch                 #pyTorch principale
import torch.nn as nn        #moduli neural network (RNN, Linear, ecc.)

#classe del modello RNN semplice per gesture recognition
class GestureSimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, num_classes=4):
        """
        Costruisce un RNN semplice con:
        -input_size: numero di feature per timestep
        -hidden_size: dimensione dello stato nascosto
        -num_layers: numero di layer RNN
        -num_classes: numero di classi da predire
        """
        super().__init__()  #inizializza la classe base nn.Module

        #RNN semplice: batch_first=True perché input shape sarà [batch, seq_len, input_size]
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)

        #fully connected layer finale per mappare hidden_state -> classi
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        x: tensore [batch_size, seq_len, input_size]
        """
        #RNN restituisce (output_seq, h_n)
        #- output_seq: [batch, seq_len, hidden_size], tutti gli hidden states
        #- h_n: [num_layers, batch, hidden_size], hidden state finale di ciascun layer
        _, h_n = self.rnn(x)

        #prendiamo l'ultimo hidden state dell'ultimo layer e lo passiamo al fully connected
        #h_n[-1]: [batch, hidden_size]
        return self.fc(h_n[-1]) #output shape: [batch, num_classes]

#test rapido del modello
if __name__ == "__main__":
    #creazione di un batch fittizio per controllare il forward
    x = torch.randn(2, 373, 174)  # batch_size=2, seq_len=373, input_size=174

    #creazione modello
    model = GestureSimpleRNN(input_size=174)

    #forward pass
    y = model(x)

    #controllo che l'output abbia la shape corretta: [batch, num_classes]
    assert y.shape == (2, 4), f"Output shape sbagliata: {y.shape}"

    print("Model test passed!")  #messaggio conferma che tutto è ok

