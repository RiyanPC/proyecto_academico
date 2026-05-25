import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs('predictor_academico/modelos', exist_ok=True)

datos = pd.read_csv(
    'predictor_academico/dataset/estudiantes.csv'
)

x= datos[
    [
    'horas_estudio', 
    'asistencia',
    'nota'
    ]
]
y= datos['aprobado']
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

modelo = LogisticRegression()
modelo.fit(x_scaled, y)

joblib.dump(modelo, 'predictor_academico/modelos/modelo.pkl')
joblib.dump(scaler, 'predictor_academico/modelos/scaler.pkl')

print("modelo entrenado y guardado correctamente")