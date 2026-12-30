import numpy as np
import matplotlib.pyplot as plt
import math

# Parametros da modulacao M-FSK (2-FSK / BFSK: M = 2, k = 1; podes mudar M para 4, 8...)
M = 2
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

# ============= Modulador M-FSK ortogonal =============
# Cada simbolo m ativa a posicao m de um vetor ortogonal de M ramos (energia Es = 1.0)
sm = np.zeros((N_simbolos, M), dtype=float)
for i in range(N_simbolos):
    simb = sn[i]
    for m_idx in range(M):
        if m_idx == simb:
            sm[i, m_idx] = 1.0
        else:
            sm[i, m_idx] = 0.0

# Energia media por simbolo Es e por bit Eb = Es / k
es = 1.0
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

    # Canal AWGN nos M ramos ortogonais
    ruido = sigma_comp * np.random.randn(N_simbolos, M)
    yn = sm + ruido

    # ============= Desmodulador M-FSK por maior resposta nos M ramos (com for e if/else) =============
    sn_hat = np.zeros(N_simbolos, dtype=int)
    for i in range(N_simbolos):
        melhor_simb = 0
        maior_valor = yn[i, 0]
        for m_idx in range(1, M):
            if yn[i, m_idx] > maior_valor:
                maior_valor = yn[i, m_idx]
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

# Formula da tabela para M-FSK: (M/2) * Q(sqrt(k * (eb/n0)))
fator_pe = M / 2.0
arg_q = np.sqrt(k * ebnober)
pb_teorica = fator_pe * q_func(arg_q)

# Grafico BER vs Eb/N0 (dB)
plt.figure(figsize=(8, 5))
plt.semilogy(EbNober_dB, pb_teorica, "r-", lw=2, label=f"Teórica ({M}-FSK)")
plt.semilogy(Eb_No_dB, ber, "gs", markersize=6, label=f"Simulada ({M}-FSK)")
plt.title(f"Canal AWGN — Modulação {M}-FSK (k = {k})")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.ylim(1e-5, 1.1)
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()