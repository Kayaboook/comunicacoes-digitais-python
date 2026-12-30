import numpy as np
import matplotlib.pyplot as plt
import math

# Parametros da modulacao M-PSK (BPSK: M = 2, k = 1)
M = 2
k = int(math.log2(M))
N_simbolos = 100000

Eb_No_dB = np.arange(0, 9, 2)
eb_no = 10.0 ** (Eb_No_dB / 10.0)

EbNober_dB = np.arange(-4, 13, 0.5)
ebnober = 10.0 ** (EbNober_dB / 10.0)

# Geracao aleatoria de simbolos sn em {0, 1} com ciclo for
sn = np.zeros(N_simbolos, dtype=int)
aleatorios = np.random.randint(0, M, size=N_simbolos)
for i in range(N_simbolos):
    if aleatorios[i] == 1:
        sn[i] = 1
    else:
        sn[i] = 0

# ============= Modulador M-PSK =============
# Simbolo 0 -> fase 0 rad (+1 + 0j); Simbolo 1 -> fase pi rad (-1 + 0j)
sm = np.zeros(N_simbolos, dtype=complex)
for i in range(N_simbolos):
    if sn[i] == 0:
        angulo = 0.0
    else:
        angulo = math.pi
    sm[i] = math.cos(angulo) + 1j * math.sin(angulo)

# Energia media por bit: Eb = Es / k (aqui Es = 1.0, k = 1)
es = 1.0
eb = es / k

ber = []
for ebno_val in eb_no:
    no = eb / ebno_val
    sigma_comp = math.sqrt(no / 2.0)

    # Canal AWGN complexo
    ruido_real = sigma_comp * np.random.randn(N_simbolos)
    ruido_imag = sigma_comp * np.random.randn(N_simbolos)
    yn = sm + (ruido_real + 1j * ruido_imag)

    # ============= Desmodulador M-PSK =============
    # Decisao pela parte real (projecao no eixo I)
    sn_hat = np.zeros(N_simbolos, dtype=int)
    for i in range(N_simbolos):
        if np.real(yn[i]) >= 0.0:
            sn_hat[i] = 0
        else:
            sn_hat[i] = 1

    
    erros = 0
    for i in range(N_simbolos):
        if sn[i] != sn_hat[i]:
            erros = erros + 1

    ber.append(erros / N_simbolos)

ber = np.array(ber)

# Funcao Q(x) em Python puro usando math.erfc
q_func = np.vectorize(lambda x: 0.5 * math.erfc(x / math.sqrt(2.0)))

# Formula para M-PSK: (2/k) * Q(sqrt(2 * k * sin^2(pi/M) * (eb/n0)))
fator_seno = math.sin(math.pi / M) ** 2
# para M = 2 a expressao exata e Q(sqrt(2*Eb/N0)) (Torres, eq. 3.58);
# o fator 2 da eq. 3.59 so se aplica como aproximacao para M > 2 (como no Codigos_de_Repeticao-PSK.py)
if M == 2:
    aux = 1.0
else:
    aux = 2.0
pb_teorica = (aux / k) * q_func(np.sqrt(2.0 * k * fator_seno * ebnober))

# Grafico BER vs Eb/N0 (dB)
plt.figure(figsize=(8, 5))
plt.semilogy(EbNober_dB, pb_teorica, "r-", lw=2, label=f"Teórica ({M}-PSK)")
plt.semilogy(Eb_No_dB, ber, "bs", markersize=6, label=f"Simulada ({M}-PSK)")
plt.title(f"Canal AWGN — Modulação {M}-PSK (k = {k})")
plt.xlabel("Eb / N0 (dB)")
plt.ylabel("Probabilidade de Erro (BER)")
plt.ylim(1e-5, 1.1)
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()