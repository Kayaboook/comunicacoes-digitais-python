import numpy as np
import matplotlib.pyplot as plt

# Parametros do exercicio anterior
b = 6
N = 2**b          # 64 s
tau = 1.0        # largura do pulso de referencia (s)
Ts = 2.0         # periodo de amostragem / portadora (s) -> fs = 0.5 Hz
fs = 1.0 / Ts
fm = 3.0 / N     
A = 5.0
DC = 5.0

# Eixo temporal
t = np.linspace(0, N, 4096, endpoint=False)
dt = t[1] - t[0]

# Moduladora (varia entre 0 e 10)
moduladora = A * np.cos(2 * np.pi * fm * t) + DC

portadora = (1 - np.abs(2 * ((fs * t) % 1) - 1)) * 10

pwm = np.zeros_like(t)
pwm[moduladora > portadora] = 10

M = len(pwm)
S_pwm = np.fft.fft(pwm) / M
espectro_pwm = np.abs(np.fft.fftshift(S_pwm))
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))

# Filtra apenas raias acima do ruido numerico para nitidez
mask = espectro_pwm > 1e-2 * np.max(espectro_pwm)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

# Moduladora e portadora no mesmo grafico
ax1.plot(t, moduladora, color="navy", lw=1.8, label="Moduladora m(t)")
ax1.plot(t, portadora, color="darkorange", lw=1.4, label="Portadora triangular p(t)")
ax1.set_title("Moduladora e Portadora no mesmo grafico")
ax1.set_ylabel("Amplitude")
ax1.set_ylim(-0.5, 11.5)
ax1.grid(True, alpha=0.4)
ax1.legend(loc="upper right")

# Sinal PWM
ax2.plot(t, pwm, color="darkred", lw=1.4, label="Sinal PWM")
ax2.set_title("Sinal PWM no tempo")
ax2.set_xlabel("Tempo (s)")
ax2.set_ylabel("Amplitude")
ax2.set_ylim(-0.5, 11.5)
ax2.set_xlim(0, 16)
ax2.grid(True, alpha=0.4)
ax2.legend(loc="upper right")

plt.tight_layout()

plt.figure(figsize=(11, 4.5))
plt.stem(
    f[mask], espectro_pwm[mask], linefmt="darkred", markerfmt="ro", basefmt=" ", label="|S_PWM(f)|",)
plt.title("Espectro bilateral do sinal PWM")
plt.xlabel("Frequencia (Hz)")
plt.ylabel("|S_PWM(f)|")
plt.xlim(-0.7, 0.7)
plt.ylim(bottom=0)
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()