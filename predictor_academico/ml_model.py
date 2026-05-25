import joblib
import numpy as np

modelo = joblib.load('predictor_academico/modelos/modelo.pkl')
scaler = joblib.load('predictor_academico/modelos/scaler.pkl')

def predecir(horas_estudio, asistencia, nota):
    datos = np.array([[horas_estudio, asistencia, nota]])
    datos_scaled = scaler.transform(datos)
    prediccion = modelo.predict(datos_scaled)
    probabilidad = modelo.predict_proba(datos_scaled)
    return int(prediccion[0]), round(probabilidad[0][1] * 100, 2)