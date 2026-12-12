
# Trabalho 1 - Processos Estocásticos | AR(2) e Yule-Walker

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz
from scipy.stats import norm, probplot

N = 10_000
a1, a2 = 0.8, -0.4
var_ruido = 1.0
tau_max = 50
rng = np.random.default_rng(42)


def gerar_ar2():
    ruido = rng.normal(0, np.sqrt(var_ruido), 2 * N)
    x = np.zeros(2 * N)
    x[:2] = ruido[:2]
    for t in range(2, 2 * N):
        x[t] = a1 * x[t-1] + a2 * x[t-2] + ruido[t]
    return x[N:]


def fac(x):
    n = len(x)
    produtos = np.array([x[:n-k] @ x[k:] for k in range(tau_max + 1)])
    return produtos / n, produtos / produtos[0]


def predizer(x, a):
    return a[0] * x[1:-1] + a[1] * x[:-2]


####################################################### %% Tarefa 1 - Simulação do AR(2)

assert N > 1000 and var_ruido > 0
assert abs(a1) < 1 - a2 and abs(a2) < 1, "Processo não estacionário."

x = gerar_ar2()
t = np.arange(1, 1001)

plt.figure(figsize=(11, 4))
plt.stem(t, x[:1000], markerfmt=".", basefmt="k-")
plt.title("Tarefa 1 - Realização AR(2)")
plt.xlabel("Instante de tempo")
plt.ylabel("Amplitude")
plt.tight_layout()


#################################################### %% Tarefa 2 - Média e variância amostrais

media = np.mean(x)
variancia = np.var(x, ddof=1)  # Denominador N-1, como var(x) no MATLAB.

print("\nTarefa 2 - Estatísticas amostrais")
print(f"Média: {media:.6f}")
print(f"Variância: {variancia:.6f}")


# ################################################## %% Tarefa 3 - Função de autocorrelação

Rx, rho = fac(x)
lags = np.arange(tau_max + 1)

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].stem(lags, Rx)
ax[0].set(title="FAC não normalizada", ylabel="Rx(τ)")
ax[1].stem(lags, rho)
ax[1].set(title="FAC normalizada", xlabel="Atraso τ", ylabel="ρ(τ)")
fig.tight_layout()


################################################## %% Tarefa 4 - Distribuição das amplitudes

z = np.linspace(x.min(), x.max(), 300)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(x, bins=40, density=True, alpha=0.7, label="Histograma")
ax[0].plot(z, norm.pdf(z, media, np.sqrt(variancia)), label="Normal ajustada")
ax[0].set(title="Distribuição das amplitudes", xlabel="Amplitude", ylabel="Densidade")
ax[0].legend()
probplot(x, dist="norm", plot=ax[1])
ax[1].set(title="Gráfico Q-Q normal", xlabel="Quantis teóricos", ylabel="Quantis amostrais")
fig.tight_layout()


################################################ %% Tarefa 5 - Estimação por Yule-Walker

z = rho[:3]
R = toeplitz(z[:2])
r = z[1:]
a_hat = np.linalg.solve(R, r)

print("\nTarefa 5 - Yule-Walker")
for nome, real, estimado in zip(["a1", "a2"], [a1, a2], a_hat):
    print(f"{nome}: real={real:.4f}, estimado={estimado:.4f}, erro={abs(real-estimado):.4f}")


############################################## %% Tarefa 6 - Resíduos dos dados de treino

x_hat = predizer(x, a_hat)
e = x[2:] - x_hat
_, rho_e = fac(e)
std_e = np.std(e, ddof=1)

print("\nTarefa 6 - Resíduos")
print(f"Média: {np.mean(e):.6f}")
print(f"Variância: {std_e**2:.6f}")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].stem(lags, rho_e)
ax[0].set(title="FAC dos resíduos", xlabel="Atraso τ", ylabel="ρe(τ)")
ax[1].hist(e, bins=40)
ax[1].set(title="Histograma dos resíduos", xlabel="Resíduo", ylabel="Frequência")
ax[2].scatter(x_hat, x[2:], s=5, alpha=0.25)
lim = [min(x_hat.min(), x.min()), max(x_hat.max(), x.max())]
ax[2].plot(lim, lim, "r--")
ax[2].set(title="Valores medidos versus preditos", xlabel="Predito", ylabel="Medido",
          xlim=lim, ylim=lim)
ax[2].set_aspect("equal")
fig.tight_layout()


######################################### %% Tarefa 7 - Detecção de anomalias
# Nova realização, sem reestimar os coeficientes.

x_teste = gerar_ar2()
sigma = np.std(x_teste, ddof=1)
# Excluir os dois primeiros índices, pois não possuem predição.
indices = rng.choice(np.arange(2, N), size=100, replace=False)
# Garantir magnitude estritamente superior a 5 desvios padrão.
x_teste[indices] = rng.choice([-1, 1], 100) * sigma * rng.uniform(5.01, 7, 100)

real = np.zeros(N, dtype=bool)
real[indices] = True
real = real[2:]

# Detectar pelo erro absoluto; k=3 é uma escolha, não requisito do tutorial.
e_teste = x_teste[2:] - predizer(x_teste, a_hat)
limiar = 3 * std_e
detectada = np.abs(e_teste) > limiar

VP = np.sum(real & detectada)
FN = np.sum(real & ~detectada)
FP = np.sum(~real & detectada)
VN = np.sum(~real & ~detectada)

print("\nTarefa 7 - Detecção de anomalias")
print(f"VP={VP}, FN={FN}, FP={FP}, VN={VN}")
print(f"Taxa de detecção: {VP/(VP+FN):.2%}")
print(f"Acurácia: {(VP+VN)/(N-2):.2%}")
print(f"Taxa de falsos positivos: {FP/(FP+VN):.2%}")
print(f"Fração de alarmes falsos: {FP/(FP+VP):.2%}" if FP+VP else "Fração de alarmes falsos: indefinida")
print(f"Taxa de falsos negativos: {FN/(FN+VP):.2%}")

tempo = np.arange(3, N + 1)
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(np.arange(1, N+1), x_teste, linewidth=0.7)
ax[0].scatter(indices+1, x_teste[indices], c="red", s=12, label="Anomalias reais")
ax[0].set(title="Sinal de teste contaminado", ylabel="Amplitude")
ax[0].legend()
ax[1].plot(tempo, e_teste, linewidth=0.7)
ax[1].axhline(limiar, color="orange", linestyle="--", label="Limiar")
ax[1].axhline(-limiar, color="orange", linestyle="--")
ax[1].scatter(tempo[detectada], e_teste[detectada], c="red", s=10, label="Detecções")
ax[1].set(title="Erros de predição e detecções", xlabel="Instante de tempo", ylabel="Erro")
ax[1].legend()
fig.tight_layout()

plt.show()
