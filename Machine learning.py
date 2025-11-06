#importações de bibliotecas
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

# 1)  Carregar dataset
dados = pd.read_csv("dataset.csv")

# 2) Remover linhas que não tenham satisfação do cliente
dados = dados.dropna(subset=["Satisfação"]).copy()

# 3) Remover a coluna com o nome do cliente
if "Nome do cliente" in dados.columns:
    dados = dados.drop(columns=["Nome do cliente"])

# 4) Mapeamento das colunas
tipos_de_comida = {"Carne": 1,
                   "Frango": 2,
                   "Lasanha": 3
                    }
atendimento = {"Sim" : 1,
              "Não": 0
              }
satisfacao = {"Satisfeito" : 1,
              "Insatisfeito" : 0
              }

# 5) Substituição e conversão númerica dentro do dataset
dados["Prato"] = dados["Prato"].replace(tipos_de_comida).infer_objects(copy=False).astype("float")
dados["Atendimento"] = dados["Atendimento"].replace(atendimento).infer_objects(copy=False).astype("float")
dados["Satisfação"] = dados["Satisfação"].replace(satisfacao).infer_objects(copy=False).astype("float")

# 6) Dividir entre X (Input) e Y (Target)
X = dados[["Prato","Gasto", "Atendimento"]]
y = dados["Satisfação"]

# 7) Separar entre treino e teste (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43)

# 8) Criar e treinar o modelo
modelo = RandomForestClassifier(random_state=43)
modelo.fit(X_train, y_train)

# 9) Avaliar o modelo
y_pred = modelo.predict(X_test)

acuracia = accuracy_score(y_test, y_pred)
precisao = precision_score(y_test, y_pred)
matriz = confusion_matrix(y_test, y_pred)

print(f"Acurácia do modelo: {acuracia}")
print(f"Precisão do modelo: {precisao}")
print("\nMatriz de confusão[ [TN FP] [FN TP] ]")
print(matriz)

# 10) Fazer uma nova previsão
novo = {"Prato" : "Frango", "Gasto" : 50, "Atendimento" : "Não"}
novo_enc =  pd.DataFrame([[
    tipos_de_comida[novo["Prato"]],
    novo["Gasto"],
    atendimento[novo["Atendimento"]]
]], columns=X.columns)

pred = modelo.predict(novo_enc)[0]
resultado = "Satisfeito" if pred == 1 else "Insatisfeito"
print(f"\nO modelo preve que o cliente ficará: {resultado}")