import numpy as np
import matplotlib.pyplot as plt
import math

# Parametros base do professor
N = 100000
A = 1.0
limiar = A / 2.0

Eb_No_dB = np.arange(-6, 11, 2)
eb_no = 10.0 ** (Eb_No_dB / 10.0)

# Energia media por bit no AMI (0 para '0', +/-A alternado para '1')
eb = 0.5 * (A ** 2)

# Geracao aleatoria de bits (0 ou 1)
bn = np.random.randint(0, 2, size=N)

# ============= Modulador AMI (com for e if/else) =============
sm = np.zeros(N)
proximo_sinal = 1

for i in range(N):
    if bn[i] == 1:
        sm[i] = proximo_sinal * A
        proximo_sinal = -proximo_sinal
    else:
        sm[i] = 0.0

ber = []
for ebno_val in eb_no:
    # Ruido AWGN
    sigma = np.sqrt(eb / (2.0 * ebno_val))
    ruido = sigma * np.random.randn(N)
    s_rx = sm + ruido

    # ============= Desmodulador AMI (com for e if/else) =============
    bn_hat = np.zeros(N, dtype=int)
    for i in range(N):
        if s_rx[i] > limiar or s_rx[i] < -limiar:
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

# Probabilidade de erro teorica da tabela para AMI: (3/2) * Q(sqrt(eb / n0))
pb_teorica = (3.0 / 2.0) * q_func(np.sqrt(eb_no))

# Grafico BER vs Eb/N0 (dB)
plt.figure(figsize=(8, 5))
plt.semilogy(Eb_No_dB, pb_teorica, "r-", lw=2, label="Teórica (AMI)")
plt.semilogy(Eb_No_dB, ber, "ks", markersize=6, label="Simulada (AMI)")
plt.title("Canal AWGN — Código AMI")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()