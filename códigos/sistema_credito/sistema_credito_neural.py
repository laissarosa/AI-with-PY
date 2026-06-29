# ─────────────────────────────────────────────────
# Sistema de Análise de Crédito — SEMEAR 2026
# ─────────────────────────────────────────────────
import numpy as np

# ──────────────────────────────────────────────────
# Dados de treino
# [renda_mensal (em mil), dividas_ativas, score_0_a_10]
# ──────────────────────────────────────────────────
X = np.array([
    [2.0, 5, 3.0],
    [8.0, 1, 8.0],
    [4.0, 3, 5.0],
    [9.0, 0, 9.0],
    [1.5, 6, 2.0],
    [7.0, 1, 7.5],
    [3.0, 4, 4.0],
    [10.0, 0, 9.5],

    [2.5, 4, 3.5],
    [8.5, 1, 8.5],
    [3.5, 5, 4.0],
    [6.5, 2, 7.0],
    [1.8, 6, 2.5],
    [7.5, 1, 8.0],
    [2.2, 5, 3.0],
    [9.2, 0, 9.0],

    [4.5, 3, 5.5],
    [8.8, 1, 8.7],
    [2.0, 6, 2.8],
    [6.8, 2, 7.2],
    [3.2, 4, 4.5],
    [9.5, 0, 9.8],
    [1.7, 7, 2.0],
    [7.2, 1, 7.8],

    [2.8, 5, 3.2],
    [8.1, 0, 8.3],
    [3.8, 4, 4.8],
    [6.9, 2, 7.1],
    [1.9, 6, 2.4],
    [9.0, 0, 9.2],
    [2.4, 5, 3.4],
    [7.8, 1, 8.2],

    [4.2, 3, 5.1],
    [8.7, 1, 8.8],
    [3.1, 4, 4.2],
    [6.3, 2, 6.8],
    [1.6, 7, 2.1],
    [9.3, 0, 9.4],
    [2.7, 5, 3.6],
    [7.4, 1, 7.9],

    [4.8, 3, 5.7],
    [8.9, 0, 9.0],
    [2.3, 5, 3.1],
    [6.7, 2, 7.0],
    [3.4, 4, 4.6],
    [9.7, 0, 9.9],
    [1.4, 7, 1.8],
    [7.6, 1, 8.1],

    [2.6, 5, 3.3],
    [8.3, 1, 8.4]
])

y = np.array([
    [0],[1],[0],[1],[0],[1],[0],[1],
    [0],[1],[0],[1],[0],[1],[0],[1],
    [0],[1],[0],[1],[0],[1],[0],[1],
    [0],[1],[0],[1],[0],[1],[0],[1],
    [0],[1],[0],[1],[0],[1],[0],[1],
    [0],[1],[0],[1],[0],[1],[0],[1],
    [0],[1]
])

# ──────────────────────────────────────────────────
# Normalização — guarda o X_max para reusar
# ──────────────────────────────────────────────────
X_max  = X.max(axis=0)
X_norm = X / X_max

def normalizar(entrada):
    """Reutiliza o X_max do treino — mesma escala sempre."""
    return np.array(entrada) / X_max

# ──────────────────────────────────────────────────
# Funções de ativação
# ──────────────────────────────────────────────────
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_deriv(z):
    s = sigmoid(z)
    return s * (1 - s)

# ──────────────────────────────────────────────────
# Forward pass — função reutilizável
# ──────────────────────────────────────────────────
def forward(X_entrada):
    """Recebe dados já normalizados, retorna probabilidade."""
    Z1 = X_entrada @ W1 + b1
    A1 = sigmoid(Z1)
    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)
    return A1, A2

# ──────────────────────────────────────────────────
# Pesos iniciais — arquitetura 3 → 4 → 1
# ──────────────────────────────────────────────────
np.random.seed(42)
W1 = np.random.randn(3, 4) * 0.5
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1) * 0.5
b2 = np.zeros((1, 1))

# ──────────────────────────────────────────────────
# Treinamento — usa forward() aqui também
# ──────────────────────────────────────────────────
taxa_aprendizado = 0.5
epocas = 1000

print("Iniciando treinamento...\n")

for epoca in range(epocas):

    A1, A2 = forward(X_norm)         

    erro = y - A2
    loss = np.mean(erro ** 2)

    dA2 = -2 * erro / len(y)
    dZ2 = dA2 * sigmoid_deriv(A1 @ W2 + b2)
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * sigmoid_deriv(X_norm @ W1 + b1)
    dW1 = X_norm.T @ dZ1
    db1 = dZ1.sum(axis=0, keepdims=True)

    W2 -= taxa_aprendizado * dW2
    b2 -= taxa_aprendizado * db2
    W1 -= taxa_aprendizado * dW1
    b1 -= taxa_aprendizado * db1

    if (epoca + 1) % 100 == 0:
        print(f"  Época {epoca+1:4d} | Erro: {loss:.4f}")

# ──────────────────────────────────────────────────
# Avaliação
# ──────────────────────────────────────────────────
_, A2_final = forward(X_norm)        
previsoes = (A2_final >= 0.5).astype(int)
acuracia  = np.mean(previsoes == y) * 100
print(f"\nAcurácia final: {acuracia:.1f}%\n")

# ──────────────────────────────────────────────────
# Interação com o usuário
# ──────────────────────────────────────────────────
print(" Sistema de Análise de Crédito\n")
renda   = float(input("Renda mensal (em mil R$):   "))
dividas = float(input("Número de dívidas ativas:   "))
score   = float(input("Score de crédito (0 a 10):  "))

entrada_norm = normalizar([[renda, dividas, score]])  
_, saida = forward(entrada_norm)                       
prob = saida[0][0]

print(f"\n Probabilidade de aprovação: {prob*100:.1f}%")
if prob >= 0.5:
    print("Crédito APROVADO!")
else:
    print(" Crédito NEGADO!")
