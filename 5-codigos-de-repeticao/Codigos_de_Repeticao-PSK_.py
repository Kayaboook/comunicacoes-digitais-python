import numpy as np
import matplotlib.pyplot as plt
import math

# ============= Parametros da Modulacao M-PSK (2-PSK / BPSK: M = 2, k = 1) =============
M = 2
k = int(math.log2(M))
lista_n = [1, 3, 5]

N_bits_orig = 24000
Eb_No_dB = np.arange(-2, 11, 2)
eb_no = 10.0 ** (Eb_No_dB / 10.0)

EbNober_dB = np.arange(-4, 11, 0.5)
ebnober = 10.0 ** (EbNober_dB / 10.0)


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


# Construcao da constelacao M-PSK
constelacao = np.zeros(M, dtype=complex)
for m_idx in range(M):
    if M > 2:
        angulo = 2.0 * math.pi * m_idx / M + (math.pi / 4.0)
    else:
        angulo = 2.0 * math.pi * m_idx / M
    constelacao[m_idx] = math.cos(angulo) + 1j * math.sin(angulo)

bits_const = []
for m_idx in range(M):
    bits_const.append(simbolo_para_bits(m_idx, k))

# Geracao aleatoria de bits originais bn (0 ou 1)
aleatorios = np.random.randint(0, 2, size=N_bits_orig)
bn = np.zeros(N_bits_orig, dtype=int)
for i in range(N_bits_orig):
    if aleatorios[i] == 1:
        bn[i] = 1
    else:
        bn[i] = 0

q_func = np.vectorize(lambda x: 0.5 * math.erfc(x / math.sqrt(2.0)))
fator_seno = math.sin(math.pi / M) ** 2

plt.figure(figsize=(9, 5.5))
cores = ["b", "g", "m"]
marcadores = ["o", "s", "^"]

for idx_n in range(len(lista_n)):
    n_rep = lista_n[idx_n]
    R = 1.0 / n_rep

    # 1. Codificacao por repeticao n_rep vezes (com for e if/else)
    N_cod = N_bits_orig * n_rep
    cn = np.zeros(N_cod, dtype=int)
    pos_c = 0
    for i in range(N_bits_orig):
        bit_atual = bn[i]
        for r_idx in range(n_rep):
            cn[pos_c] = bit_atual
            pos_c = pos_c + 1

    # Ajuste para multiplo de k bits por simbolo
    N_simbolos = N_cod // k
    N_cod_util = N_simbolos * k
    N_bits_util = N_cod_util // n_rep

    # 2. Mapeamento de k bits para simbolos M-PSK
    sn = np.zeros(N_simbolos, dtype=int)
    sm = np.zeros(N_simbolos, dtype=complex)
    soma_pot = 0.0

    for s_idx in range(N_simbolos):
        simb_val = 0
        for b_idx in range(k):
            bit_c = cn[s_idx * k + b_idx]
            simb_val = simb_val * 2 + bit_c
        sn[s_idx] = simb_val
        sm[s_idx] = constelacao[simb_val]
        soma_pot = soma_pot + (abs(sm[s_idx]) ** 2)

    es = soma_pot / N_simbolos
    eb_info = es / k
   # a energia por bit de INFORMACAO e Eb = Ec / R = n * Ec,
# porque cada bit de informacao e enviado n vezes. Antes estava eb_info * R,
    # o que reduzia o ruido n^2 vezes e dava uma BER simulada demasiado otimista.
    eb_cod = eb_info / R

    ber_sim = []
    for ebno_val in eb_no:
        sigma = math.sqrt(eb_cod / (2.0 * ebno_val))
        ruido = sigma * (np.random.randn(N_simbolos) + 1j * np.random.randn(N_simbolos))
        yn = sm + ruido

        # 3. Desmodulacao M-PSK por minima distancia (com for e if/else)
        sn_hat = np.zeros(N_simbolos, dtype=int)
        for s_idx in range(N_simbolos):
            melhor_m = 0
            menor_dist = abs(yn[s_idx] - constelacao[0]) ** 2
            for m_idx in range(1, M):
                dist = abs(yn[s_idx] - constelacao[m_idx]) ** 2
                if dist < menor_dist:
                    menor_dist = dist
                    melhor_m = m_idx
            sn_hat[s_idx] = melhor_m

        # Conversao de simbolos estimados para bits codificados cn_hat
        cn_hat = np.zeros(N_cod_util, dtype=int)
        pos_b = 0
        for s_idx in range(N_simbolos):
            lista_b = bits_const[sn_hat[s_idx]]
            for b_idx in range(k):
                cn_hat[pos_b] = lista_b[b_idx]
                pos_b = pos_b + 1

        # 4. Descodificacao por maioria em blocos de tamanho n_rep (com for e if/else)
        bn_hat = np.zeros(N_bits_util, dtype=int)
        for i in range(N_bits_util):
            soma_uns = 0
            for r_idx in range(n_rep):
                if cn_hat[i * n_rep + r_idx] == 1:
                    soma_uns = soma_uns + 1
            if soma_uns > (n_rep / 2.0):
                bn_hat[i] = 1
            else:
                bn_hat[i] = 0

        # Contagem de erros de bit
        erros = 0
        for i in range(N_bits_util):
            if bn[i] != bn_hat[i]:
                erros = erros + 1

        ber_sim.append(erros / N_bits_util)

    ber_sim = np.array(ber_sim)

    # Curva teorica da repeticao (CalcRepetir) para M-PSK (com fator 1/k para M=2, como no codigo do professor)
    if M == 2:
        aux = 1.0
    else:
        aux = 2.0
    p_bit_cod = (aux / k) * q_func(np.sqrt(2.0 * k * fator_seno * R * ebnober))
    e_corr = (n_rep - 1) // 2
    comb_val = math.comb(n_rep, e_corr + 1)
    ber_rep_teorica = comb_val * (p_bit_cod ** (e_corr + 1))

    cor = cores[idx_n]
    marc = marcadores[idx_n]
    plt.semilogy(EbNober_dB, ber_rep_teorica, color=cor, linestyle="-", lw=2, label=f"Teórica {M}-PSK (Rep n={n_rep})")
    plt.semilogy(Eb_No_dB, ber_sim, color=cor, marker=marc, linestyle="None", markersize=6, label=f"Simulada {M}-PSK (Rep n={n_rep})")

plt.title(f"Modulação {M}-PSK com Códigos de Repetição (n = 1, 3 e 5)")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.ylim(1e-5, 1.1)
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()