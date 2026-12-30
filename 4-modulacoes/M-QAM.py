import numpy as np
import matplotlib.pyplot as plt
import math

# Parametros da modulacao M-QAM (16-QAM: M = 16, k = 4)
M = 16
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

# Construcao da constelacao quadrada M-QAM (eixos I e Q com niveis impares)
n_lado = int(math.sqrt(M))
niveis = []
for idx in range(n_lado):
    nivel = 2 * idx - (n_lado - 1)
    niveis.append(float(nivel))

constelacao = np.zeros(M, dtype=complex)
idx_simbolo = 0
for i_q in range(n_lado):
    for i_i in range(n_lado):
        constelacao[idx_simbolo] = niveis[i_i] + 1j * niveis[i_q]
        idx_simbolo = idx_simbolo + 1

# ============= Modulador M-QAM  =============
sm = np.zeros(N_simbolos, dtype=complex)
for i in range(N_simbolos):
    simb = sn[i]
    sm[i] = constelacao[simb]

# Energia media por simbolo Es e por bit Eb = Es / k
soma_pot = 0.0
for i in range(N_simbolos):
    soma_pot = soma_pot + (abs(sm[i]) ** 2)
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

# Pre-calcula os bits correspondentes a cada simbolo da constelacao
bits_constelacao = []
for m_idx in range(M):
    bits_constelacao.append(simbolo_para_bits(m_idx, k))

ber = []
for ebno_val in eb_no:
    no = eb / ebno_val
    sigma_comp = math.sqrt(no / 2.0)

    # Canal AWGN complexo
    ruido_real = sigma_comp * np.random.randn(N_simbolos)
    ruido_imag = sigma_comp * np.random.randn(N_simbolos)
    yn = sm + (ruido_real + 1j * ruido_imag)

    # ============= Desmodulador M-QAM por minima distancia (com for e if/else) =============
    sn_hat = np.zeros(N_simbolos, dtype=int)
    for i in range(N_simbolos):
        melhor_simb = 0
        menor_dist = abs(yn[i] - constelacao[0]) ** 2
        for m_idx in range(1, M):
            dist = abs(yn[i] - constelacao[m_idx]) ** 2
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

# Formula da tabela para M-QAM: (4/k) * (1 - 1/sqrt(M)) * Q(sqrt((3*k/(M-1)) * (eb/n0)))
fator_pe = (4.0 / k) * (1.0 - 1.0 / math.sqrt(M))
arg_q = np.sqrt((3.0 * k / (M - 1.0)) * ebnober)
pb_teorica = fator_pe * q_func(arg_q)

# Grafico BER vs Eb/N0 (dB)
plt.figure(figsize=(8, 5))
plt.semilogy(EbNober_dB, pb_teorica, "r-", lw=2, label=f"Teórica ({M}-QAM)")
plt.semilogy(Eb_No_dB, ber, "bd", markersize=6, label=f"Simulada ({M}-QAM)")
plt.title(f"Canal AWGN — Modulação {M}-QAM (k = {k})")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.ylim(1e-5, 1.1)
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()