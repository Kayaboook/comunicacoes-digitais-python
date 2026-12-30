import numpy as np
import matplotlib.pyplot as plt
import math

N = 100000
A = 1.0

Eb_No_dB = np.arange(-6, 11, 2)
eb_no = 10.0 ** (Eb_No_dB / 10.0)
eb = 2.0 * (A ** 2)

bn = np.random.randint(0, 2, size=N)

# ==========================
sm1 = np.zeros(N)   # 1.a metade do bit
sm2 = np.zeros(N)   # 2.a metade do bit
nivel_um = -1

for i in range(N):
    if bn[i] == 1:
        nivel_um = -nivel_um
        sm1[i] = nivel_um * A
        sm2[i] = nivel_um * A
    else:
        sm1[i] = -A
        sm2[i] = A

# Padroes possiveis no recetor: (1.a metade, 2.a metade, bit)
padroes = [(-A, A, 0), (A, A, 1), (-A, -A, 1)]

ber = []
for ebno_val in eb_no:
    # Ruido AWGN independente em cada metade
    sigma = np.sqrt(eb / (2.0 * ebno_val))
    r1 = sm1 + sigma * np.random.randn(N)
    r2 = sm2 + sigma * np.random.randn(N)

    # ============================================================
    bn_hat = np.zeros(N, dtype=int)
    for i in range(N):
        melhor_bit = 0
        menor_dist = (r1[i] - padroes[0][0]) ** 2 + (r2[i] - padroes[0][1]) ** 2
        for p in range(1, len(padroes)):
            dist = (r1[i] - padroes[p][0]) ** 2 + (r2[i] - padroes[p][1]) ** 2
            if dist < menor_dist:
                menor_dist = dist
                melhor_bit = padroes[p][2]
        bn_hat[i] = melhor_bit

    # Contagem de erros de bit
    erros = 0
    for i in range(N):
        if bn[i] != bn_hat[i]:
            erros = erros + 1

    ber.append(erros / N)

ber = np.array(ber)

# Funcao Q(x) em Python puro usando math.erfc
q_func = np.vectorize(lambda x: 0.5 * math.erfc(x / math.sqrt(2.0)))

# Curva da tabela usada no ficheiro original: (3/2) * Q(sqrt(2 * eb / n0))
pb_tabela = (3.0 / 2.0) * q_func(np.sqrt(2.0 * eb_no))
# Aproximacao para o recetor implementado (distancia minima 2A entre padroes):
# '0' tem dois vizinhos e '1' tem um -> Pb ~ (3/2) * Q(sqrt(eb / n0))
pb_recetor = (3.0 / 2.0) * q_func(np.sqrt(eb_no))

plt.figure(figsize=(8, 5))
plt.semilogy(Eb_No_dB, pb_tabela, "r-", lw=2, label="Teórica (tabela): 3/2·Q(√(2Eb/N0))")
plt.semilogy(Eb_No_dB, pb_recetor, "b--", lw=2, label="Aprox. recetor: 3/2·Q(√(Eb/N0))")
plt.semilogy(Eb_No_dB, ber, "ks", markersize=6, label="Simulada (CMI corrigido)")
plt.title("Canal AWGN — Código CMI (versão corrigida)")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()
