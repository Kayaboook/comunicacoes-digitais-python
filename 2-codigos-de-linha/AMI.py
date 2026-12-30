import numpy as np
import matplotlib.pyplot as plt

bits = [1, 1, 0, 1, 1, 0, 0, 0]
tau = 1.0
A = 5.0
n_por_bit = 100

dt = tau / n_por_bit
t = np.arange(0, len(bits) * tau, dt)

# Sinal AMI simples: 0 para bit 0, alternando +A e -A para cada bit 1
ami = np.zeros(len(t))
proximo_sinal = 1  # comeca com +1 (ou seja, +A no primeiro '1')

for i in range(len(bits)):
    inicio = i * n_por_bit
    fim = (i + 1) * n_por_bit
    if bits[i] == 1:
        ami[inicio:fim] = proximo_sinal * A
        proximo_sinal = -proximo_sinal  # inverte para o proximo bit '1'

# Espectro bilateral (FFT)
M = len(ami)
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))
espectro = np.abs(np.fft.fftshift(np.fft.fft(ami) / M))

# Envoltorio teorico associado ao pulso de duracao tau
env = np.abs(np.sinc(f * tau))
env = env * (np.max(espectro) / np.max(env))

# Graficos: Tempo + Frequencia
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

ax1.plot(t, ami, color="black", lw=2.2)
ax1.set_title("Alternate Mark Inversion (AMI) - Tempo")
ax1.set_xlabel("Tempo (s)")
ax1.set_ylabel("Amplitude")
ax1.grid(True, alpha=0.4)

ax2.stem(f, espectro, linefmt="black", markerfmt="ko", basefmt=" ", label="|AMI(f)|")
ax2.plot(f, env, "r--", lw=1.5, label="Envoltorio")
ax2.set_title("Alternate Mark Inversion (AMI) - Frequencia")
ax2.set_xlabel("Frequencia (Hz)")
ax2.set_ylabel("Magnitude")
ax2.set_xlim(-2.5, 2.5)
ax2.set_ylim(bottom=0)
ax2.grid(True, alpha=0.4)
ax2.legend()

plt.tight_layout()
plt.show()