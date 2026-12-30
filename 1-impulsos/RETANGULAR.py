import numpy as np
import matplotlib.pyplot as plt

# Parametros base (mesma linha do exercicio anterior)
b = 6
N = 2**b          # 64 s
Ts = 2.0         # periodo de repeticao / bit (s)
A = 5.0          # amplitude do pulso

tau_1 = 0.5      # pulso mais estreito (s)
tau_2 = 1.0      # pulso mais largo (s)

t = np.linspace(0, N, 4096, endpoint=False)
dt = t[1] - t[0]

def gerar_trem_pulsos(t, Ts, tau, amp):
    sinal = np.zeros_like(t)
    for inst in np.arange(0, N, Ts):
        sinal[(t >= inst) & (t < inst + tau)] = amp
    return sinal

x1 = gerar_trem_pulsos(t, Ts, tau_1, A)
x2 = gerar_trem_pulsos(t, Ts, tau_2, A)

def metricas_pulso(amp, tau, Ts, sinal, dt):
    energia_pulso = (amp**2) * tau
    potencia_media = np.mean(sinal**2)          # equivalente a (amp**2) * (tau / Ts)
    bw_nulo = 1.0 / tau                         # 1o zero da sinc (Hz)
    bw_3db = 0.443 / tau                       
    return energia_pulso, potencia_media, bw_nulo, bw_3db

E1, P1, B1_nulo, B1_3db = metricas_pulso(A, tau_1, Ts, x1, dt)
E2, P2, B2_nulo, B2_3db = metricas_pulso(A, tau_2, Ts, x2, dt)

print(f"Pulso 1 (tau = {tau_1} s): E = {E1:.2f} J | P_med = {P1:.2f} W | B_1o_zero = {B1_nulo:.2f} Hz | B_-3dB = {B1_3db:.3f} Hz")
print(f"Pulso 2 (tau = {tau_2} s): E = {E2:.2f} J | P_med = {P2:.2f} W | B_1o_zero = {B2_nulo:.2f} Hz | B_-3dB = {B2_3db:.3f} Hz")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

ax1.plot(t, x1, color="navy", lw=1.6, label=f"Pulso retangular (tau = {tau_1} s)")
ax1.set_title(f"Sequencia 1 — tau = {tau_1} s (E = {E1:.2f} J, P_med = {P1:.2f} W)")
ax1.set_ylabel("Amplitude")
ax1.set_ylim(-0.5, A + 1.2)
ax1.grid(True, alpha=0.4)
ax1.legend(loc="upper right")

ax2.plot(t, x2, color="darkred", lw=1.6, label=f"Pulso retangular (tau = {tau_2} s)")
ax2.set_title(f"Sequencia 2 — tau = {tau_2} s (E = {E2:.2f} J, P_med = {P2:.2f} W)")
ax2.set_xlabel("Tempo (s)")
ax2.set_ylabel("Amplitude")
ax2.set_ylim(-0.5, A + 1.2)
ax2.set_xlim(0, 14)
ax2.grid(True, alpha=0.4)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.show()

M = len(t)
f = np.fft.fftshift(np.fft.fftfreq(M, d=dt))

esp1 = np.abs(np.fft.fftshift(np.fft.fft(x1) / M))
esp2 = np.abs(np.fft.fftshift(np.fft.fft(x2) / M))

env1 = (tau_1 / Ts) * A * np.abs(np.sinc(f * tau_1))
env2 = (tau_2 / Ts) * A * np.abs(np.sinc(f * tau_2))

mask1 = esp1 > 1e-4 * np.max(esp1)
mask2 = esp2 > 1e-4 * np.max(esp2)

fig, (ef1, ef2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

ef1.stem(f[mask1], esp1[mask1], linefmt="navy", markerfmt="bo", basefmt=" ", label="|X1(f)|")
ef1.plot(f, env1, "--c", lw=1.3, label="Envoltorio sinc")
ef1.set_title(f"Espectro tau = {tau_1} s (1.o zero em +- {B1_nulo:.2f} Hz)")
ef1.set_ylabel("Amplitude")
ef1.set_ylim(bottom=0)
ef1.grid(True, alpha=0.4)
ef1.legend(loc="upper right")

ef2.stem(f[mask2], esp2[mask2], linefmt="darkred", markerfmt="ro", basefmt=" ", label="|X2(f)|")
ef2.plot(f, env2, "--m", lw=1.3, label="Envoltorio sinc")
ef2.set_title(f"Espectro tau = {tau_2} s (1.o zero em +- {B2_nulo:.2f} Hz)")
ef2.set_xlabel("Frequencia (Hz)")
ef2.set_ylabel("Amplitude")
ef2.set_xlim(-2.5, 2.5)
ef2.set_ylim(bottom=0)
ef2.grid(True, alpha=0.4)
ef2.legend(loc="upper right")

plt.tight_layout()
plt.show()