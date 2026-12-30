import numpy as np
import matplotlib.pyplot as plt

# Parametros
b = 6
N = 2**b          # 64 s
tau = 1.0        # largura do pulso (s)
Ts = 2.0         # periodo de amostragem (s) -> fs = 0.5 Hz
fs = 1.0 / Ts
fm = 3.0 / N     # 0.046875 Hz 
A = 5.0
DC = 5.0

# Sinais no tempo
t = np.linspace(0, N, 4096, endpoint=False)
dt = t[1] - t[0]

sinal_original = A * np.cos(2 * np.pi * fm * t) + DC
rec = np.zeros_like(t)
for inst in np.arange(0, N, Ts):
    rec[(t >= inst) & (t < inst + tau)] = 1.0

pam_natural = sinal_original * rec

# Espectro bilateral com stem
M = len(pam_natural)
S_pam = np.fft.fft(pam_natural) / M
espectro = np.abs(np.fft.fftshift(S_pam))
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))

mask = espectro > 1e-4 * np.max(espectro)


plt.figure(figsize=(10, 3))
plt.plot(t, rec, color='red', linewidth=1.5)
plt.title("Comboio de impulsos retangulares rec(t)")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.ylim(-0.2, 1.3)
plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(10, 4))
plt.plot(t, sinal_original, color='blue', linewidth=1.5, label="Sinal sinusoidal")
plt.plot(t, pam_natural, color='red', linewidth=1.5, label="PAM natural")
plt.title("PAM de amostragem natural")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.figure(figsize=(10, 4))
plt.plot(t, sinal_original, color='blue', linewidth=1.5, label="Sinal sinusoidal")
plt.plot(t, pam_natural, color='red', linewidth=1.5, label="PAM natural")
plt.title("PAM de amostragem natural")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.figure(figsize=(10, 4.5))
plt.stem(f[mask], espectro[mask], linefmt="navy", markerfmt="bo", basefmt=" ", label="|S_PAM(f)|")
plt.title("Espectro bilateral da PAM natural")
plt.xlabel("Frequencia (Hz)")
plt.ylabel("Amplitude")
plt.xlim(-1.5, 1.5)
plt.ylim(bottom=0)
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()