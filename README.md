# Confronto RNN vs LSTM

Questo progetto implementa e confronta un modello RNN e un modello LSTM bidirezionale su un dataset sequenziale.

## File del progetto

### Dataset
- `dataset.py`  
  Caricamento e preprocessing del dataset.

### Modello LSTM bidirezionale
- `lstm_bi_2.py`  
  Definizione del modello LSTM bidirezionale.
- `train_bi_2.py`  
  Script di addestramento del modello LSTM.
- `test_bi_2.py`  
  Script di test e valutazione del modello LSTM.

### Modello RNN
- `rnn_model.py`  
  Definizione del modello RNN.
- `rnn_train.py`  
  Script di addestramento del modello RNN.
- `rnn_test.py`  
  Script di test e valutazione del modello RNN.

## Note
I dati sequenziali per RNN e LSTM sono troppo grandi per essere caricati direttamente su Colab.
Per questo motivo, il dataset è stato caricato su Google Drive.
I percorsi nel codice (train_folder, test_folder) devono essere aggiornati se si vuole usare un dataset locale o un’altra posizione.
Per usare Colab: montare Google Drive (from google.colab import drive; drive.mount('/content/drive')) e verificare che i percorsi puntino alle cartelle corrette.
L'addestramento dei modelli (soprattutto il modello della lstm) è computazionalmente costoso e può richiedere diverse ore.
