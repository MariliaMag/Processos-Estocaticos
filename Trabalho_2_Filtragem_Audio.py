
# Trabalho 2 - Processos Estocásticos: Filtragem Passa-Baixa de Sinais de Áudio

from pathlib import Path
import wave
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import lfilter

ARQUIVO = Path(__file__).with_name("audio.wav")
PASTA = ARQUIVO.parent / "resultados_trabalho2"
PASTA.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def snr(original, estimado):
    # O erro inclui ruído residual e distorção causada pelo filtro.
    potencia_sinal = np.mean(original**2)
    potencia_erro = np.mean((original - estimado)**2)
    return 10 * np.log10(potencia_sinal / potencia_erro) if potencia_erro else np.inf


def exponencial(x, alfa):
    # y[t] = alfa*x[t] + (1-alfa)*y[t-1], com estado inicial nulo.
    return lfilter([alfa], [1, -(1-alfa)], x, axis=0)


def media_movel(x, L):
    # Média móvel causal de L amostras, com preenchimento inicial por zeros.
    return lfilter(np.ones(L)/L, [1], x, axis=0)


def salvar_figura(fig, nome):
    fig.tight_layout()
    fig.savefig(PASTA / f"{nome}.png", dpi=300, bbox_inches="tight")

################################################ %% Tarefa 1 - Leitura e caracterização do áudio

with wave.open(str(ARQUIVO), "rb") as info:
    bits = info.getsampwidth() * 8
    canais = info.getnchannels()

Fs, dados = wavfile.read(ARQUIVO)
# Converter PCM inteiro para amplitude em [-1, 1], sem normalização pelo pico.
if dados.dtype == np.uint8:
    x = (dados.astype(float) - 128) / 128
else:
    x = dados.astype(float) / 2**(np.iinfo(dados.dtype).bits - 1)

N = len(x)
duracao = N / Fs
if duracao <= 5:
    raise ValueError("O áudio deve ter duração superior a 5 segundos.")
if not np.any(x):
    raise ValueError("O áudio está silencioso; grave uma frase.")

tempo = np.arange(N) / Fs
print("\nTarefa 1 - Propriedades do áudio")
print(f"Duração: {duracao:.3f} s | Taxa: {Fs} Hz | Bits: {bits} | Canais: {canais}")
print(f"Amostras por canal: {N}")

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(tempo, x, linewidth=.6)
ax.set(title="Áudio original", xlabel="Tempo (s)", ylabel="Amplitude")
salvar_figura(fig, "01_audio_original")


##################################################### %% Tarefa 2 - Adição de ruído branco gaussiano

var_ruido = 0.5
ruido = rng.normal(0, np.sqrt(var_ruido), x.shape)
xr = x + ruido
snr_entrada = snr(x, xr)

print("\nTarefa 2 - Contaminação")
print(f"Variância do ruído gerado: {np.var(ruido):.6f}")
print(f"SNR do áudio ruidoso: {snr_entrada:.3f} dB")

# Mesmo trecho inicial para otimizar os dois filtros;
corte = int(0.3 * N)
if not np.any(x[:corte]) or not np.any(x[corte:]):
    raise ValueError("Os dois trechos precisam conter áudio não silencioso.")
x_ini, xr_ini = x[:corte], xr[:corte]

fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
ax[0].plot(tempo, x, linewidth=.6)
ax[0].set(title="Sinal original", ylabel="Amplitude")
ax[1].plot(tempo, xr, linewidth=.6)
ax[1].set(title="Sinal contaminado", xlabel="Tempo (s)", ylabel="Amplitude")
salvar_figura(fig, "02_audio_ruidoso")


#################################################### %% Tarefa 3 - Suavização exponencial

# Grid de busca: alfa pertence ao intervalo aberto (0, 1).
alfas = np.arange(1, 100) / 100
snrs_exp = np.array([snr(x_ini, exponencial(xr_ini, a)) for a in alfas])
alfa_otimo = alfas[np.argmax(snrs_exp)]

y_exp = exponencial(xr, alfa_otimo)
snr_exp = snr(x, y_exp)
snr_exp_teste = snr(x[corte:], y_exp[corte:])

print("\nTarefa 3 - Suavização exponencial")
print(f"Alfa ótimo: {alfa_otimo:.2f}")
print(f"SNR inicial: {snrs_exp.max():.3f} dB")
print(f"SNR restante: {snr_exp_teste:.3f} dB | SNR completa: {snr_exp:.3f} dB")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(alfas, snrs_exp)
ax.scatter(alfa_otimo, snrs_exp.max(), color="red", label="Ótimo")
ax.set(title="Otimização da suavização exponencial", xlabel="Alfa", ylabel="SNR (dB)")
ax.legend()
salvar_figura(fig, "03_grid_alfa")


#################################################### %% Tarefa 4 - Médias móveis

janelas = np.arange(1, 51)
snrs_mm = np.array([snr(x_ini, media_movel(xr_ini, L)) for L in janelas])
L_otimo = janelas[np.argmax(snrs_mm)]

y_mm = media_movel(xr, L_otimo)
snr_mm = snr(x, y_mm)
snr_mm_teste = snr(x[corte:], y_mm[corte:])

print("\nTarefa 4 - Médias móveis")
print(f"L ótimo: {L_otimo}")
print(f"SNR inicial: {snrs_mm.max():.3f} dB")
print(f"SNR restante: {snr_mm_teste:.3f} dB | SNR completa: {snr_mm:.3f} dB")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(janelas, snrs_mm, marker=".")
ax.scatter(L_otimo, snrs_mm.max(), color="red", label="Ótimo")
ax.set(title="Otimização da média móvel", xlabel="Janela L (amostras)", ylabel="SNR (dB)")
ax.legend()
salvar_figura(fig, "04_grid_janela")


#################################################### %% Tarefa 5 - Comparação e robustez

if snr_exp_teste >= snr_mm_teste:
    melhor = "Suavização exponencial"
    filtro = lambda sinal: exponencial(sinal, alfa_otimo)
else:
    melhor = "Médias móveis"
    filtro = lambda sinal: media_movel(sinal, L_otimo)

potencias = np.linspace(0.5, 1.0, 11)
ruido_base = rng.normal(0, 1, x.shape)
snr_antes, snr_depois = [], []

for potencia in potencias:
    ruidoso = x + np.sqrt(potencia) * ruido_base
    recuperado = filtro(ruidoso)
    snr_antes.append(snr(x, ruidoso))
    snr_depois.append(snr(x, recuperado))

print("\nTarefa 5 - Robustez")
print(f"Melhor filtro: {melhor}")
print("Potência | SNR entrada (dB) | SNR saída (dB)")
for p, antes, depois in zip(potencias, snr_antes, snr_depois):
    print(f"{p:.2f}     | {antes:16.3f} | {depois:14.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(potencias, snr_antes, "o--", label="Antes da filtragem")
ax.plot(potencias, snr_depois, "o-", label=melhor)
ax.set(title="Robustez ao ruído", xlabel="Potência do ruído", ylabel="SNR (dB)")
ax.grid(alpha=.3)
ax.legend()
salvar_figura(fig, "05_robustez")


################################################### %% Exportação para comparação auditiva

audios = {"original": x, "ruidoso": xr, "exponencial": y_exp, "media_movel": y_mm}
ganho = 0.99 / max(1, max(np.max(np.abs(s)) for s in audios.values()))
for nome, sinal in audios.items():
    pcm = np.round(sinal * ganho * 32767).astype(np.int16)
    wavfile.write(PASTA / f"{nome}.wav", Fs, pcm)

np.savetxt(PASTA / "robustez.csv", np.column_stack([potencias, snr_antes, snr_depois]),
           delimiter=";", header="potencia;snr_entrada_db;snr_saida_db", comments="")

resumo = [
    f"Duração: {duracao:.3f} s; Fs: {Fs} Hz; bits: {bits}; canais: {canais}; N: {N}",
    f"Variância amostral do ruído: {np.var(ruido):.6f}",
    f"SNR entrada completa: {snr_entrada:.3f} dB",
    f"SNR entrada trecho restante: {snr(x[corte:], xr[corte:]):.3f} dB",
    f"Alfa ótimo: {alfa_otimo:.2f}; SNR otimização: {snrs_exp.max():.3f} dB",
    f"SNR exponencial restante: {snr_exp_teste:.3f} dB; completa: {snr_exp:.3f} dB",
    f"L ótimo: {L_otimo}; SNR otimização: {snrs_mm.max():.3f} dB",
    f"SNR média móvel restante: {snr_mm_teste:.3f} dB; completa: {snr_mm:.3f} dB",
    f"Melhor filtro: {melhor}",
]
(PASTA / "resultados_numericos.txt").write_text("\n".join(resumo), encoding="utf-8")
print(f"\nArquivos gerados em: {PASTA}")
plt.show()
