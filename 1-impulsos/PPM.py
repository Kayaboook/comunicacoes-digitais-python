import numpy as np
import matplotlib.pyplot as plt

# Parametros do exercicio
b = 6
N = 2**b         # 64 s
Ts = 2.0         # periodo de repeticao / amostragem (s) -> fs = 0.5 Hz
fs = 1.0 / Ts
fm = 3.0 / N     # 0.046875 Hz (3 ciclos em 64 s,
A = 5.0
DC = 5.0

t = np.linspace(0, N, 4096, endpoint=False)
dt = t[1] - t[0]

# 1. Moduladora e portadora triangular (0 a 10)
moduladora = A * np.cos(2 * np.pi * fm * t) + DC
portadora = (1.0 - np.abs(2.0 * ((fs * t) % 1.0) - 1.0)) * 10.0

# 2. PWM intermediario (0 ou 10)
pwm = np.zeros_like(t)
pwm[moduladora > portadora] = 10.0

# 3. Flancos descendentes do PWM
flancos_desc = pwm[:-1] > pwm[1:]
t_flancos = t[:-1][flancos_desc]

# 4. Sinal PPM: pulsos curtos de largura fixa e amplitude 10
largura_ppm = 0.10
ppm = np.zeros_like(t)
for tf in t_flancos:
    ppm[(t >= tf) & (t < tf + largura_ppm)] = 10.0
#---------------------------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

ax1.plot(t, moduladora, color="navy", lw=1.8, label="Moduladora m(t)")
ax1.plot(t, portadora, color="darkorange", lw=1.2, alpha=0.85, label="Portadora triangular")
ax1.set_title("Moduladora e Portadora no tempo")
ax1.set_ylabel("Amplitude")
ax1.grid(True, alpha=0.4)
ax1.legend(loc="upper right")

ax2.plot(t, pwm, color="gray", lw=1.1, alpha=0.65, label="PWM")
ax2.plot(t, ppm, color="magenta", lw=1.6, label="PPM")
ax2.plot(t_flancos, np.zeros_like(t_flancos), "ro", markersize=4, label="Flancos descendentes")
ax2.set_title("Sinal PPM gerado a partir dos flancos descendentes do PWM")
ax2.set_xlabel("Tempo (s)")
ax2.set_ylabel("Amplitude")
ax2.set_xlim(0, 16)
ax2.grid(True, alpha=0.4)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.show()
#--------------------------------------------------------------------------------------------------
M = len(ppm)
S_ppm = np.fft.fft(ppm) / M
espectro = np.abs(np.fft.fftshift(S_ppm))
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))
# Filtra apenas componentes relevantes para evitar "relva" numerica
limite = 1e-1 * np.max(espectro)
idx = espectro > limite
fig, (ef1, ef2) = plt.subplots(2, 1, figsize=(11, 6))
# Janela 1: Banda base (em torno de 0 Hz)
ef1.stem(f[idx], espectro[idx], linefmt="magenta", markerfmt="mo", basefmt=" ")
ef1.set_title("Espectro PPM — Banda base (em torno de 0 Hz)")
ef1.set_ylabel("|S_PPM(f)|")
ef1.set_xlim(-0.35, 0.35)
ef1.set_ylim(bottom=0)
ef1.grid(True, alpha=0.4)
# Janela 2: Em torno de +fs (0.5 Hz)
ef2.stem(f[idx], espectro[idx], linefmt="magenta", markerfmt="mo", basefmt=" ")
ef2.axvline(fs, color="black", linestyle="--", lw=1.0, alpha=0.7, label=f"fs = {fs} Hz")
ef2.set_title(f"Espectro PPM — Detalhe em torno de +fs ({fs} Hz)")
ef2.set_xlabel("Frequência (Hz)")
ef2.set_ylabel("|S_PPM(f)|")
ef2.set_xlim(fs - 0.3, fs + 0.3)
ef2.set_ylim(bottom=0)
ef2.grid(True, alpha=0.4)
ef2.legend(loc="upper right")

plt.tight_layout()
plt.show()