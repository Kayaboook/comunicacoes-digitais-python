import numpy as np
import matplotlib.pyplot as plt
import math

# Parametros base do professor
N = 100000
A = 1.0
limiar = 0.0

Eb_No_dB = np.arange(-6, 11, 2)
eb_no = 10.0 ** (Eb_No_dB / 10.0)

# Energia media por bit no sinal diferencial (+/-A)
eb = A ** 2

# Geracao aleatoria de bits (0 ou 1)
bn = np.random.randint(0, 2, size=N)

# ============= Modulador Diferencial / NRZI (com for e if/else) =============
# Bit '1' -> muda o nivel em relacao ao anterior; Bit '0' -> mantem o nivel
sm = np.zeros(N)
nivel_anterior = -A

for i in range(N):
    if bn[i] == 1:
        nivel_atual = -nivel_anterior
    else:
        nivel_atual = nivel_anterior
    sm[i] = nivel_atual
    nivel_anterior = nivel_atual

ber = []
for ebno_val in eb_no:
    # Ruido AWGN
    sigma = np.sqrt(eb / (2.0 * ebno_val))
    ruido = sigma * np.random.randn(N)
    s_rx = sm + ruido

    # ============= Desmodulador Diferencial (com for e if/else) =============
    # Primeiro comparamos cada amostra com o limiar para obter os niveis detetados (+/-A),
    # e depois comparamos com o nivel anterior detetado para recuperar o bit
    niveis_hat = np.zeros(N)
    for i in range(N):
        if s_rx[i] > limiar:
            niveis_hat[i] = A
        else:
            niveis_hat[i] = -A

    bn_hat = np.zeros(N, dtype=int)
    prev_hat = -A
    for i in range(N):
        if niveis_hat[i] != prev_hat:
            bn_hat[i] = 1
        else:
            bn_hat[i] = 0
        prev_hat = niveis_hat[i]

    # Contagem de erros de bit
    erros = 0
    for i in range(N):
        if bn[i] != bn_hat[i]:
            erros = erros + 1

    ber.append(erros / N)

ber = np.array(ber)

# Funcao Q(x) em Python puro usando math.erfc
q_func = np.vectorize(lambda x: 0.5 * math.erfc(x / math.sqrt(2.0)))

# Probabilidade de erro teorica da tabela para NRZI (Diferencial): 2 * Q(sqrt(2 * eb / n0))
pb_teorica = 2.0 * q_func(np.sqrt(2.0 * eb_no))

# Grafico BER vs Eb/N0 (dB)
plt.figure(figsize=(8, 5))
plt.semilogy(Eb_No_dB, pb_teorica, "r-", lw=2, label="Teórica (NRZI / Diferencial)")
plt.semilogy(Eb_No_dB, ber, "ks", markersize=6, label="Simulada (Diferencial)")
plt.title("Canal AWGN — Código Diferencial (NRZI)")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()