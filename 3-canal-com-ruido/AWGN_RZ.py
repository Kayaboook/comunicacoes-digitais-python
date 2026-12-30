import numpy as np
import matplotlib.pyplot as plt
import math

# Parametros base do professor
N = 100000
A = 1.0
limiar = A / 2.0

Eb_No_dB = np.arange(-6, 11, 2)
eb_no = 10.0 ** (Eb_No_dB / 10.0)

# Energia media por bit no RZ-Unipolar (0 e A em meia duracao)
eb = 0.5 * (A ** 2)

# Geracao aleatoria de bits (0 ou 1)
bn = np.random.randint(0, 2, size=N)

# ============= Modulador RZ  =============
# Guardamos o valor da primeira metade (onde o bit '1' tem amplitude A)
sm = np.zeros(N)
for i in range(N):
    if bn[i] == 1:
        sm[i] = A
    else:
        sm[i] = 0.0

ber = []
for ebno_val in eb_no:
    # Ruido AWGN
    sigma = np.sqrt(eb / (2.0 * ebno_val))
    ruido = sigma * np.random.randn(N)
    s_rx = sm + ruido

    # ============= Desmodulador  =============
    bn_hat = np.zeros(N, dtype=int)
    for i in range(N):
        if s_rx[i] > limiar:
            bn_hat[i] = 1
        else:
            bn_hat[i] = 0

    # Contagem de erros de bit
    erros = 0
    for i in range(N):
        if bn[i] != bn_hat[i]:
            erros = erros + 1

    ber.append(erros / N)

ber = np.array(ber)

# Funcao Q(x) em Python puro usando math.erfc
q_func = np.vectorize(lambda x: 0.5 * math.erfc(x / math.sqrt(2.0)))

# Probabilidade de erro teorica da tabela para RZ-Unipolar
pb_teorica = q_func(np.sqrt(eb_no))

# Grafico BER vs Eb/N0 (dB)
plt.figure(figsize=(8, 5))
plt.semilogy(Eb_No_dB, pb_teorica, "r-", lw=2, label="Teórica (RZ-Unipolar)")
plt.semilogy(Eb_No_dB, ber, "ks", markersize=6, label="Simulada (RZ)")
plt.title("Canal AWGN — Código RZ")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()