# ¿Cuántas bicicletas se alquilarán mañana?

Proyecto integrador · Machine Learning y Deep Learning · Universidad Peruana Unión (UPG Ingeniería y Arquitectura)

**Autor:** Marvin Joel Aguilar Tunco (trabajo individual)

## Problema

Un sistema de bicicletas públicas necesita saber cuántas bicicletas se alquilarán cada día para planificar la flota, la redistribución entre estaciones y el personal. Predecimos el **total de alquileres del día** (`alquileres_total`, regresión) a partir del calendario (estación, mes, año, día de la semana, feriado, día laborable) y del clima (temperatura, sensación térmica, humedad, viento, tipo de clima). Métrica principal: **RMSE** en bicicletas por día.

## Datos

- **Fuente:** Fanaee-T, H. (2013). *Bike Sharing* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. Licencia **CC BY 4.0**. Sin datos personales.
- **Dimensión:** 731 días (2011-2012) del sistema Capital Bikeshare (Washington D. C.), 11 predictores.
- `datos/bike_sharing_dia.csv` se genera con `python datos/preparar_datos.py`: renombra las variables al español y las devuelve a unidades reales (°C, %, km/h).
- Se excluyen `fecha` (identificador) y `usuarios_casuales` y `usuarios_registrados`, cuya suma es exactamente la respuesta (**fuga de información**).

## Estructura

```
proyecto-ml-bikesharing/
├── README.md
├── requirements.txt
├── datos/
│   ├── bike_sharing_dia.csv
│   └── preparar_datos.py
├── notebooks/
│   ├── S01_Producto1.ipynb
│   └── S03_Avance_no_lineal_no_supervisado.ipynb
├── resultados/
│   ├── producto1/
│   └── semana3/          (fig01…fig11, tabla1…tabla5)
└── informes/
    ├── Producto1_Informe.pdf
    └── S03_Interpretaciones.docx
```

## Cómo ejecutar

1. `pip install -r requirements.txt`
2. Abrir los notebooks desde la carpeta `notebooks/` y ejecutar todo. Leen `../datos/bike_sharing_dia.csv`; en Colab leen la URL *raw* de este repositorio.

**Abrir en Colab:** [Producto 1](https://colab.research.google.com/github/marvin-aguilar/proyecto-ml-bikesharing/blob/main/notebooks/S01_Producto1.ipynb) · [Semana 3](https://colab.research.google.com/github/marvin-aguilar/proyecto-ml-bikesharing/blob/main/notebooks/S03_Avance_no_lineal_no_supervisado.ipynb)

## Semana 1 · Producto 1 (k-NN de referencia)

El k-NN (k = 15) reduce el RMSE de prueba de ≈ 2 000 (modelo trivial, la media) a ≈ 1 004 bicicletas/día (R² = 0.75). El k óptimo varía entre 3 y 15 según la semilla, así que elegirlo con una sola partición no es confiable. [Notebook](notebooks/S01_Producto1.ipynb) · [Informe](informes/Producto1_Informe.pdf)

## Semana 3 · Modelos no lineales y estructura de los datos

- La **SVM con kernel radial** es el mejor modelo: RMSE de validación cruzada de 716 frente a 841 bicicletas/día de la línea base Ridge, una mejora mayor que la variabilidad entre particiones (±58). En prueba: RMSE 655, R² 0.89.
- La **temperatura** domina la demanda: el árbol separa primero los días de más y menos de 17.7 °C (≈ 5 550 frente a ≈ 3 060 alquileres).
- Con **PCA**, las 16 columnas contienen unas 8 dimensiones independientes; CP1 resume «qué tan cálido es el día» y CP2 «qué tan húmedo y gris».
- **k-means con K = 4** da segmentos estables (ARI = 0.96): días cálidos de primavera-verano, días frescos de otoño, días fríos de invierno y feriados, con una demanda media que va de ≈ 3 000 a ≈ 5 650 bicicletas. Solo los feriados forman un grupo realmente separado.

[Notebook](notebooks/S03_Avance_no_lineal_no_supervisado.ipynb) · [Informe](informes/S03_Interpretaciones.docx) · [Resultados](resultados/semana3/)
