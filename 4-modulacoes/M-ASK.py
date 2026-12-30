import numpy as np
import matplotlib.pyplot as plt
import math

# Parametros da modulacao M-ASK (4-ASK: M = 4, k = 2)
M = 4
k = int(math.log2(M))
N_simbolos = 50000

Eb_No_dB = np.arange(0, 11, 2)
eb_no = 10.0 ** (Eb_No_dB / 10.0)

EbNober_dB = np.arange(-4, 15, 0.5)
ebnober = 10.0 ** (EbNober_dB / 10.0)

# Geracao aleatoria de simbolos sn em {0, 1, ..., M-1} com ciclo for
sn = np.zeros(N_simbolos, dtype=int)
aleatorios = np.random.randint(0, M, size=N_simbolos)
for i in range(N_simbolos):
    sn[i] = aleatorios[i]

# Niveis simetricos de amplitude M-ASK: ex. [-3, -1, +1, +3] para M = 4
niveis_ask = []
for idx in range(M):
    amp = 2 * idx - (M - 1)
    niveis_ask.append(float(amp))

# ============= Modulador M-ASK  =============
sm = np.zeros(N_simbolos, dtype=float)
for i in range(N_simbolos):
    simb = sn[i]
    sm[i] = niveis_ask[simb]

# Energia media por simbolo Es e por bit Eb = Es / k
soma_pot = 0.0
for i in range(N_simbolos):
    soma_pot = soma_pot + (sm[i] ** 2)
es = soma_pot / N_simbolos
eb = es / k

# Funcao auxiliar simples para converter um simbolo (0..M-1) em k bits (lista de 0/1)
def simbolo_para_bits(simbolo, num_bits):
    bits = []
    val = int(simbolo)
    for b in range(num_bits - 1, -1, -1):
        if val >= (1 << b):
            bits.append(1)
            val = val - (1 << b)
        else:
            bits.append(0)
    return bits

bits_constelacao = []
for m_idx in range(M):
    bits_constelacao.append(simbolo_para_bits(m_idx, k))

ber = []
for ebno_val in eb_no:
    no = eb / ebno_val
    sigma_comp = math.sqrt(no / 2.0)

    # Canal AWGN (ruido na componente do sinal)
    ruido = sigma_comp * np.random.randn(N_simbolos)
    yn = sm + ruido

    # ============= Desmodulador M-ASK por minima distancia  =============
    sn_hat = np.zeros(N_simbolos, dtype=int)
    for i in range(N_simbolos):
        melhor_simb = 0
        menor_dist = abs(yn[i] - niveis_ask[0])
        for m_idx in range(1, M):
            dist = abs(yn[i] - niveis_ask[m_idx])
            if dist < menor_dist:
                menor_dist = dist
                melhor_simb = m_idx
        sn_hat[i] = melhor_simb

    # Contagem de erros de bit comparando sn e sn_hat com ciclos for
    erros_bits = 0
    total_bits = N_simbolos * k
    for i in range(N_simbolos):
        bits_tx = bits_constelacao[sn[i]]
        bits_rx = bits_constelacao[sn_hat[i]]
        for b_idx in range(k):
            if bits_tx[b_idx] != bits_rx[b_idx]:
                erros_bits = erros_bits + 1

    ber.append(erros_bits / total_bits)

ber = np.array(ber)

# Funcao Q(x) em Python puro usando math.erfc
q_func = np.vectorize(lambda x: 0.5 * math.erfc(x / math.sqrt(2.0)))

# Formula da tabela para M-ASK: 2 * ((M - 1) / (k * M)) * Q(sqrt(2 * (3 * k / (M^2 - 1)) * (eb/n0)))
fator_pe = 2.0 * ((M - 1.0) / (k * M))
arg_q = np.sqrt(2.0 * (3.0 * k / ((M ** 2) - 1.0)) * ebnober)
pb_teorica = fator_pe * q_func(arg_q)

# Grafico BER vs Eb/N0 (dB)
plt.figure(figsize=(8, 5))
plt.semilogy(EbNober_dB, pb_teorica, "r-", lw=2, label=f"Teórica ({M}-ASK)")
plt.semilogy(Eb_No_dB, ber, "bs", markersize=6, label=f"Simulada ({M}-ASK)")
plt.title(f"Canal AWGN — Modulação {M}-ASK (k = {k})")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.ylim(1e-5, 1.1)
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()