"""Descarga el conjunto Bike Sharing (UCI, CC BY 4.0) y genera datos/bike_sharing_dia.csv
con nombres en español y variables en unidades reales.

Fuente: Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894
Uso: python datos/preparar_datos.py [ruta_opcional_al_zip_descargado]
"""
import io
import os
import sys
import urllib.request
import zipfile

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bike_sharing_dia.csv")

if len(sys.argv) > 1:                      # ZIP ya descargado manualmente desde UCI
    z = zipfile.ZipFile(sys.argv[1])
else:
    with urllib.request.urlopen(URL) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
d = pd.read_csv(z.open("day.csv"))

# En los datos, season = 1 cubre del 21 de diciembre al 20 de marzo (invierno del hemisferio norte),
# aunque el Readme de UCI lo rotula como "springer". Se nombra según las fechas reales.
estaciones = {1: "Invierno", 2: "Primavera", 3: "Verano", 4: "Otoño"}
climas = {1: "Despejado", 2: "Nublado o neblina", 3: "Lluvia o nieve ligera", 4: "Lluvia fuerte"}

df = pd.DataFrame({
    "fecha": d["dteday"],
    "estacion": d["season"].map(estaciones),
    "anio": 2011 + d["yr"],
    "mes": d["mnth"],
    "feriado": d["holiday"],
    "dia_semana": d["weekday"],            # 0 = domingo ... 6 = sábado
    "dia_laborable": d["workingday"],
    "clima": d["weathersit"].map(climas),
    "temperatura_c": (d["temp"] * 41).round(2),
    "sensacion_termica_c": (d["atemp"] * 50).round(2),
    "humedad_pct": (d["hum"] * 100).round(1),
    "viento_kmh": (d["windspeed"] * 67).round(2),
    "usuarios_casuales": d["casual"],      # fuga de información: casuales + registrados = alquileres_total
    "usuarios_registrados": d["registered"],
    "alquileres_total": d["cnt"],
})
df.to_csv(SALIDA, index=False, encoding="utf-8")
print("Guardado:", SALIDA, df.shape)
