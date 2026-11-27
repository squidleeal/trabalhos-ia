import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


dados = load_breast_cancer()

X = dados.data

y = (dados.target == 0).astype(int)

print("Base de dados carregada com sucesso!")
print("Quantidade de amostras:", X.shape[0])
print("Quantidade de características:", X.shape[1])

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDivisão dos dados:")
print("Dados de treinamento:", len(X_treino))
print("Dados de teste:", len(X_teste))


modelo = Pipeline([
    ("normalizacao", StandardScaler()),

    ("rede_neural", MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        max_iter=1000,
        random_state=42,
        early_stopping=True
    ))
])


print("\nIniciando treinamento...")

modelo.fit(X_treino, y_treino)

print("Treinamento concluído!")


previsoes = modelo.predict(X_teste)



acuracia = accuracy_score(y_teste, previsoes)

precisao = precision_score(y_teste, previsoes)

recall = recall_score(y_teste, previsoes)

f1 = f1_score(y_teste, previsoes)

print("\n========== RESULTADOS ==========")

print(f"Acurácia:  {acuracia:.4f}")
print(f"Precisão:  {precisao:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")


print("\n========== RELATÓRIO DE CLASSIFICAÇÃO ==========")

print(classification_report(
    y_teste,
    previsoes,
    target_names=["Benigno", "Maligno"]
))


matriz = confusion_matrix(y_teste, previsoes)

print("\n========== MATRIZ DE CONFUSÃO ==========")
print(matriz)

visualizacao = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Benigno", "Maligno"]
)

visualizacao.plot(cmap="Blues")

plt.title("Matriz de Confusão - Rede Neural MLP")
plt.show()

rede = modelo.named_steps["rede_neural"]

plt.plot(rede.loss_curve_)

plt.title("Evolução do Erro durante o Treinamento")
plt.xlabel("Épocas")
plt.ylabel("Erro (Loss)")
plt.grid()

plt.show()
