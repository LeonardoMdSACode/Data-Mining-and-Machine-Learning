import torch
import torch.nn as nn
import time

# Configurações de entrada
input_size = 100   # Dimensão das features (ex: embedding)
hidden_size = 256  # Dimensão interna
seq_len = 50       # Comprimento da sequência
batch_size = 64
device = torch.device("cpu")  # Usando CPU para consistência


def benchmark_layer(layer_type, name):
    model = layer_type(input_size, hidden_size, batch_size).to(device)
    input_data = torch.randn(seq_len, batch_size, input_size).to(device)

    # Contagem de parâmetros
    params = sum(p.numel() for p in model.parameters())

    # Warm-up
    for _ in range(10):
        model(input_data)

    # Medição de tempo
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.MSELoss()
    target = torch.randn(seq_len, batch_size, hidden_size)

    start_time = time.time()
    for _ in range(100):
        optimizer.zero_grad()
        output, _ = model(input_data)
        loss = criterion(output, target)
        loss.backward()  # Medindo o cálculo do gradiente
        optimizer.step()
    end_time = time.time()

    avg_time = (end_time - start_time) / 100
    print(f"--- {name} ---")
    print(f"Parâmetros: {params:,}")
    print(f"Tempo médio (Forward + Backward): {avg_time:.6f}s\n")


benchmark_layer(nn.LSTM, "LSTM")
benchmark_layer(nn.GRU, "GRU")
