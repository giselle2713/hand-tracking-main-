import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

print("1. Cargando modelo y datos reales...")
# Cargar el modelo
with open("modelo_señas.pkl", 'rb') as f:
    modelo = pickle.load(f)

# Cargar los datos del CSV
df = pd.read_csv("asl_landmarks_final.csv")

# Separar datos
y_real = df['label']
X_real = df.drop(columns=['label'])

print("2. Analizando predicciones (esto puede tardar unos segundos)...")
y_pred = modelo.predict(X_real)

# 3. Crear la Matriz de Confusión
cm = confusion_matrix(y_real, y_pred)

# 4. Graficar de forma elegante
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='g', cmap='Greens', 
            xticklabels=modelo.classes_, 
            yticklabels=modelo.classes_)

plt.title("Matriz de Confusión: ¿Qué letras entiende mejor mi IA?")
plt.xlabel("Letra que predijo la IA")
plt.ylabel("Letra que hiciste tú realmente")
plt.show()