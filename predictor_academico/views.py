from django.shortcuts import render
from .ml_model import predecir

def index(request):
    resultado = None
    probabilidad = None

    if request.method == 'POST':
        horas_estudio = int(request.POST['horas_estudio'])
        asistencia = int(request.POST['asistencia'])
        nota = int(request.POST['nota'])

        resultado, probabilidad = predecir(horas_estudio, asistencia, nota)

    return render(request, 'index.html', {'resultado': resultado, 'probabilidad': probabilidad})