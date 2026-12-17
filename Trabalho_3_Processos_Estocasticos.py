# Trabalho 3 - Processos Estocásticos
# Simulação, filtragem e análise espectral de sinais periódicos.

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate, periodogram, find_peaks, lfilter
from scipy.io.wavfile import write

F0 = 440
Fs = 10_000
T = 3
N = int(T * Fs)
omega = 2 * np.pi * F0
rng = np.random.default_rng(42)

PASTA = Path(__file__).resolve().parent / "resultados_trabalho3"
PASTA.mkdir(exist_ok=True)


def fac(sinal, lag_max=500):
    # FAC não normalizada, com denominador N 
    n = len(sinal)
    R = correlate(sinal, sinal, mode="full", method="fft")
    return R[n-1:n+lag_max] / n


def picos_dep(f, dep):
    # Selecionar os dois maiores máximos locais do periodograma.
    indices, _ = find_peaks(dep)
    maiores = indices[np.argsort(dep[indices])[-2:]]
    return np.sort(f[maiores])


def snr(original, estimado):
    return 10 * np.log10(np.mean(original**2) / np.mean((original-estimado)**2))


def exponencial(sinal, alfa):
    # y[n] = alfa*x[n] + (1-alfa)*y[n-1]
    return lfilter([alfa], [1, -(1-alfa)], sinal)


def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(PASTA / f"{nome}.png", dpi=300, bbox_inches="tight")


########################################################## %% Questão 1.1 - Simulação do sinal periódico
t = np.arange(N) / Fs
x = np.sin(10 * omega * t) * np.sin(omega * t)
trecho = t < 0.01  # Primeiros 10 ms.

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t[trecho], x[trecho], ".-")
ax.set(title="Sinal periódico original", xlabel="Tempo (s)", ylabel="Amplitude")
salvar(fig, "01_sinal_original")


########################################################## %% Questão 1.2 - Função de autocorrelação
Rx = fac(x)
lags = np.arange(len(Rx))
# Buscar a repetição de maior correlação até 250 atrasos.
lag_periodo = np.argmax(Rx[1:251]) + 1

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(lags, Rx)
ax.scatter(lag_periodo, Rx[lag_periodo], color="red",
           label=f"Pico de repetição: {lag_periodo} amostras")
ax.set(title="FAC do sinal original", xlabel="Lag (amostras)",
       ylabel="Amplitude da FAC")
ax.legend()
salvar(fig, "02_fac_original")

######################################################### %% Questão 1.3 - Densidade espectral de potência
f, dep_x = periodogram(x, fs=Fs, detrend=False, scaling="density")
freq_x = picos_dep(f, dep_x)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(f, dep_x)
for freq in freq_x:
    i = np.argmin(np.abs(f - freq))
    ax.scatter(f[i], dep_x[i], label=f"{freq:.0f} Hz")
ax.set(title="DEP do sinal original", xlabel="Frequência (Hz)",
       ylabel="Densidade de potência (amplitude²/Hz)")
ax.legend()
salvar(fig, "03_dep_original")


######################################################### %% Questão 1.4 - Verificação da identidade trigonométrica
# sin(A)*sin(B) = [cos(A-B)-cos(A+B)]/2
x_equivalente = 0.5 * (np.cos(9*omega*t) - np.cos(11*omega*t))
assert np.allclose(x, x_equivalente, atol=1e-10)

resultados = [
    "QUESTÃO 1 - Sinal periódico",
    f"Amostras: {N} | Fs: {Fs} Hz | Duração: {T} s",
    f"Potência do sinal: {np.mean(x**2):.6f}",
    f"Período fundamental contínuo: {1/F0:.9f} s",
    f"Período contínuo em amostras: {Fs/F0:.6f}",
    f"Pico de repetição da FAC: {lag_periodo} amostras ({lag_periodo/Fs:.6f} s)",
    f"Frequências estimadas pela DEP: {freq_x} Hz",
    f"Frequências teóricas: {9*F0} e {11*F0} Hz",
    f"Erro máximo da identidade: {np.max(np.abs(x-x_equivalente)):.2e}",
]


#################################################### %% Questão 2.1 - Adição de ruído branco gaussiano
var_ruido = 0.01
ruido = rng.normal(0, np.sqrt(var_ruido), N)
xr = x + ruido

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t[trecho], x[trecho], label="Original")
ax.plot(t[trecho], xr[trecho], label="Ruidoso", alpha=0.8)
ax.set(title="Comparação temporal", xlabel="Tempo (s)", ylabel="Amplitude")
ax.legend()
salvar(fig, "04_sinal_ruidoso")


################################################### %% Questões 2.2 e 2.3 - Áudios e filtragem passa-baixa

alfas = np.arange(1, 100) / 100
snrs = np.array([snr(x, exponencial(xr, a)) for a in alfas])
alfa_otimo = alfas[np.argmax(snrs)]

xf = exponencial(xr, alfa_otimo)
snr_antes = snr(x, xr)
snr_depois = snr(x, xf)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(alfas, snrs)
ax.scatter(alfa_otimo, snr_depois, color="red", label=f"Alfa = {alfa_otimo:.2f}")
ax.axhline(snr_antes, linestyle="--", color="gray", label="SNR antes do filtro")
ax.set(title="Seleção do coeficiente de suavização", xlabel="Alfa", ylabel="SNR (dB)")
ax.legend()
salvar(fig, "05_otimizacao_alfa")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t[trecho], x[trecho], label="Original")
ax.plot(t[trecho], xr[trecho], label="Ruidoso", alpha=0.6)
ax.plot(t[trecho], xf[trecho], "--", label="Filtrado")
ax.set(title="Comparação temporal após a filtragem", xlabel="Tempo (s)", ylabel="Amplitude")
ax.legend()
salvar(fig, "06_sinal_filtrado")

# Exportar com ganho comum para evitar saturação e manter a comparação.
audios = {"sinal_original": x, "sinal_ruidoso": xr, "sinal_filtrado": xf}
ganho = 0.99 / max(1, max(np.max(np.abs(s)) for s in audios.values()))
for nome, sinal in audios.items():
    write(PASTA / f"{nome}.wav", Fs, np.round(sinal * ganho * 32767).astype(np.int16))


######################################################### %% Questão 2.4 - Comparação da FAC e da DEP
Rr, Rf = fac(xr), fac(xf)

fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for eixo, R, nome in zip(ax, [Rx, Rr, Rf], ["Original", "Ruidoso", "Filtrado"]):
    eixo.plot(lags, R)
    eixo.set(title=f"FAC - {nome}", ylabel="Amplitude")
ax[-1].set_xlabel("Lag (amostras)")
salvar(fig, "07_comparacao_fac")

_, dep_r = periodogram(xr, fs=Fs, detrend=False, scaling="density")
_, dep_f = periodogram(xf, fs=Fs, detrend=False, scaling="density")
freq_r, freq_f = picos_dep(f, dep_r), picos_dep(f, dep_f)

fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)
# Escala logarítmica para visualizar os picos e o piso espectral.
for eixo, d, nome in zip(ax, [dep_x, dep_r, dep_f], ["Original", "Ruidoso", "Filtrado"]):
    eixo.semilogy(f, np.maximum(d, 1e-14))
    eixo.set(title=f"DEP - {nome}", ylabel="Potência/Hz")
ax[-1].set_xlabel("Frequência (Hz)")
salvar(fig, "08_comparacao_dep")

resultados += [
    "\nQUESTÃO 2 - Ruído e filtragem",
    f"Variância amostral do ruído: {np.var(ruido):.6f}",
    f"Filtro: suavização exponencial | Alfa ótimo no grid: {alfa_otimo:.2f}",
    f"SNR antes: {snr_antes:.6f} dB",
    f"SNR depois: {snr_depois:.6f} dB",
    f"Ganho de SNR: {snr_depois-snr_antes:.6f} dB",
    f"FAC(0) original: {Rx[0]:.6f}",
    f"FAC(0) ruidoso: {Rr[0]:.6f}",
    f"FAC(0) filtrado: {Rf[0]:.6f}",
    f"Picos da DEP original: {freq_x} Hz",
    f"Picos da DEP ruidosa: {freq_r} Hz",
    f"Picos da DEP filtrada: {freq_f} Hz",
]

resumo = "\n".join(resultados)
print(resumo)
(PASTA / "resultados_numericos.txt").write_text(resumo, encoding="utf-8")
print(f"\nArquivos gerados em: {PASTA}")
plt.show()
