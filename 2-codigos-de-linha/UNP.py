import numpy as np
import matplotlib.pyplot as plt

bits = [1, 1, 0, 1, 1, 0, 0, 0]
tau = 1.0
A = 5.0
n_por_bit = 100

dt = tau / n_por_bit
t = np.arange(0, len(bits) * tau, dt)

# Sinal Unipolar simples-----comeca tudo a zero
unp = np.zeros(len(t))

for i in range(len(bits)):
    if bits[i] == 1:
        inicio = i * n_por_bit
        fim = (i + 1) * n_por_bit
        unp[inicio:fim] = A


M = len(unp)
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))
espectro = np.abs(np.fft.fftshift(np.fft.fft(unp) / M))

env = np.abs(np.sinc(f * tau))
env = env * (np.max(espectro) / np.max(env))


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

ax1.plot(t, unp, color="black", lw=2.2)
ax1.set_title("Unipolar (UNP) - Tempo")
ax1.set_xlabel("Tempo (s)")
ax1.set_ylabel("Amplitude")
ax1.grid(True, alpha=0.4)

ax2.stem(f, espectro, linefmt="black", markerfmt="ko", basefmt=" ", label="|UNP(f)|")
ax2.plot(f, env, "r--", lw=1.5, label="Envoltorio")
ax2.set_title("Unipolar (UNP) - Frequencia")
ax2.set_xlabel("Frequencia (Hz)")
ax2.set_ylabel("Magnitude")
ax2.set_xlim(-2.5, 2.5)
ax2.set_ylim(bottom=0)
ax2.grid(True, alpha=0.4)
ax2.legend()

plt.tight_layout()
plt.show()