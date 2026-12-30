import numpy as np
import matplotlib.pyplot as plt


b = 6
N = 2**b          
tau = 0.5        
A = 5.0         

Ts_1 = 1.0       
Ts_2 = 2.0       

t = np.linspace(0, N, 4096, endpoint=False)
dt = t[1] - t[0]

def gerar_trem_pulsos(t, N, Ts, tau, amp):
    sinal = np.zeros_like(t)
    for inst in np.arange(0, N, Ts):
        sinal[(t >= inst) & (t < inst + tau)] = amp
    return sinal

x1 = gerar_trem_pulsos(t, N, Ts_1, tau, A)
x2 = gerar_trem_pulsos(t, N, Ts_2, tau, A)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

ax1.plot(t, x1, color="navy", lw=1.6, label=f"Ts = {Ts_1} s (fs = {1/Ts_1:.1f} Hz)")
ax1.set_title(f"Sequencia retangular 1 — Ts = {Ts_1} s, tau = {tau} s")
ax1.set_ylabel("Amplitude")
ax1.set_ylim(-0.5, A + 1.2)
ax1.grid(True, alpha=0.4)
ax1.legend(loc="upper right")

ax2.plot(t, x2, color="darkred", lw=1.6, label=f"Ts = {Ts_2} s (fs = {1/Ts_2:.1f} Hz)")
ax2.set_title(f"Sequencia retangular 2 — Ts = {Ts_2} s, tau = {tau} s")
ax2.set_xlabel("Tempo (s)")
ax2.set_ylabel("Amplitude")
ax2.set_ylim(-0.5, A + 1.2)
ax2.set_xlim(0, 12)
ax2.grid(True, alpha=0.4)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.show()


M = len(t)
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))

esp1 = np.abs(np.fft.fftshift(np.fft.fft(x1) / M))
esp2 = np.abs(np.fft.fftshift(np.fft.fft(x2) / M))

env1 = (tau / Ts_1) * A * np.abs(np.sinc(f * tau))
env2 = (tau / Ts_2) * A * np.abs(np.sinc(f * tau))

mask1 = esp1 > 1e-4 * np.max(esp1)
mask2 = esp2 > 1e-4 * np.max(esp2)

fig, (ef1, ef2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

ef1.stem(f[mask1], esp1[mask1], linefmt="navy", markerfmt="bo", basefmt=" ", label="|X1(f)|")
ef1.plot(f, env1, "--c", lw=1.3, label="Envoltorio sinc")
ef1.set_title(f"Espectro para Ts = {Ts_1} s (raias espacadas de {1/Ts_1:.1f} Hz)")
ef1.set_ylabel("Amplitude")
ef1.set_ylim(bottom=0)
ef1.grid(True, alpha=0.4)
ef1.legend(loc="upper right")

ef2.stem(f[mask2], esp2[mask2], linefmt="darkred", markerfmt="ro", basefmt=" ", label="|X2(f)|")
ef2.plot(f, env2, "--m", lw=1.3, label="Envoltorio sinc")
ef2.set_title(f"Espectro para Ts = {Ts_2} s (raias espacadas de {1/Ts_2:.1f} Hz)")
ef2.set_xlabel("Frequencia (Hz)")
ef2.set_ylabel("Amplitude")
ef2.set_xlim(-3.0, 3.0)
ef2.set_ylim(bottom=0)
ef2.grid(True, alpha=0.4)
ef2.legend(loc="upper right")

plt.tight_layout()
plt.show()