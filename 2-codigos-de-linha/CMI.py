import numpy as np
import matplotlib.pyplot as plt

bits = [1, 1, 0, 1, 1, 0, 0, 0]
tau = 1.0
A = 5.0
n_por_bit = 100

dt = tau / n_por_bit
t = np.arange(0, len(bits) * tau, dt)

# Sinal CMI simples:
# bit 0 -> -A na 1.a metade e +A na 2.a metade
# bit 1 -> nivel constante alternando entre +A e -A
cmi = np.zeros(len(t))
nivel_um = -1  # comeca com -1 para o 1.o bit '1' ficar em +A

for i in range(len(bits)):
    inicio = i * n_por_bit
    meio = inicio + (n_por_bit // 2)
    fim = (i + 1) * n_por_bit

    if bits[i] == 0:
        cmi[inicio:meio] = -A
        cmi[meio:fim] = A
    else:
        nivel_um = -nivel_um
        cmi[inicio:fim] = nivel_um * A

# Espectro bilateral (FFT)
M = len(cmi)
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))
espectro = np.abs(np.fft.fftshift(np.fft.fft(cmi) / M))

# Envoltorio teorico associado a transicoes de meia duracao (tau/2)
env = np.abs(np.sinc(f * tau / 2.0) * np.sin(np.pi * f * tau / 2.0))
env = env * (np.max(espectro) / np.max(env))

# Graficos: Tempo + Frequencia
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

ax1.plot(t, cmi, color="black", lw=2.2)
ax1.set_title("Coded Mark Inversion (CMI) - Tempo")
ax1.set_xlabel("Tempo (s)")
ax1.set_ylabel("Amplitude")
ax1.grid(True, alpha=0.4)

ax2.stem(f, espectro, linefmt="black", markerfmt="ko", basefmt=" ", label="|CMI(f)|")
ax2.plot(f, env, "r--", lw=1.5, label="Envoltorio")
ax2.set_title("Coded Mark Inversion (CMI) - Frequencia")
ax2.set_xlabel("Frequencia (Hz)")
ax2.set_ylabel("Magnitude")
ax2.set_xlim(-3.5, 3.5)
ax2.set_ylim(bottom=0)
ax2.grid(True, alpha=0.4)
ax2.legend()

plt.tight_layout()
plt.show()