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
│   ├── S03_Avance_no_lineal_no_supervisado.ipynb
│   └── Producto2_Estudio_comparativo.ipynb
├── resultados/
│   ├── producto1/
│   ├── semana3/          (fig01…fig11, tabla1…tabla5)
│   └── producto2/        (fig01…fig06, tabla1…tabla9)
└── informes/
    ├── Producto1_Informe.pdf
    ├── S03_Interpretaciones.docx
    └── Producto2_Informe.docx
```

## Cómo ejecutar

1. `pip install -r requirements.txt`
2. Abrir los notebooks desde la carpeta `notebooks/` y ejecutar todo. Leen `../datos/bike_sharing_dia.csv`; en Colab leen la URL *raw* de este repositorio.

**Abrir en Colab:** [Producto 1](https://colab.research.google.com/github/marvin-aguilar/proyecto-ml-bikesharing/blob/main/notebooks/S01_Producto1.ipynb) · [Semana 3](https://colab.research.google.com/github/marvin-aguilar/proyecto-ml-bikesharing/blob/main/notebooks/S03_Avance_no_lineal_no_supervisado.ipynb) · [Producto 2](https://colab.research.google.com/github/marvin-aguilar/proyecto-ml-bikesharing/blob/main/notebooks/Producto2_Estudio_comparativo.ipynb)

## Semana 1 · Producto 1 (k-NN de referencia)

El k-NN (k = 15) reduce el RMSE de prueba de ≈ 2 000 (modelo trivial, la media) a ≈ 1 004 bicicletas/día (R² = 0.75). El k óptimo varía entre 3 y 15 según la semilla, así que elegirlo con una sola partición no es confiable. [Notebook](notebooks/S01_Producto1.ipynb) · [Informe](informes/Producto1_Informe.pdf)

## Semana 3 · Modelos no lineales y estructura de los datos

- La **SVM con kernel radial** es el mejor modelo: RMSE de validación cruzada de 716 frente a 841 bicicletas/día de la línea base Ridge, una mejora mayor que la variabilidad entre particiones (±58). En prueba: RMSE 655, R² 0.89.
- La **temperatura** domina la demanda: el árbol separa primero los días de más y menos de 17.7 °C (≈ 5 550 frente a ≈ 3 060 alquileres).
- Con **PCA**, las 16 columnas contienen unas 8 dimensiones independientes; CP1 resume «qué tan cálido es el día» y CP2 «qué tan húmedo y gris».
- **k-means con K = 4** da segmentos estables (ARI = 0.96): días cálidos de primavera-verano, días frescos de otoño, días fríos de invierno y feriados, con una demanda media que va de ≈ 3 000 a ≈ 5 650 bicicletas. Solo los feriados forman un grupo realmente separado.

[Notebook](notebooks/S03_Avance_no_lineal_no_supervisado.ipynb) · [Informe](informes/S03_Interpretaciones.docx) · [Resultados](resultados/semana3/)

## Producto 2 · Estudio comparativo de modelos

Línea base lineal (Ridge) y ocho modelos, con la misma validación cruzada de 5 particiones y evaluación en 183 días de prueba. RMSE en bicicletas/día:

| Modelo | RMSE CV (media ± DE) | RMSE prueba | R² prueba |
|---|---|---|---|
| Stacking (XGBoost + LightGBM + SVM RBF) | 637 ± 34 | 563 | 0.92 |
| SVM RBF | 668 ± 47 | 587 | 0.91 |
| **XGBoost (elegido)** | 668 ± 24 | 615 | 0.90 |
| LightGBM | 699 ± 22 | 618 | 0.90 |
| Gradient boosting (HistGB) | 700 ± 28 | 680 | 0.88 |
| Random forest | 718 ± 28 | 707 | 0.87 |
| Línea base (Ridge) | 842 ± 58 | 777 | 0.84 |
| k-NN | 875 ± 98 | 796 | 0.84 |
| Árbol podado | 925 ± 20 | 850 | 0.81 |

- **Seis de los ocho modelos superan a la línea base.** El stacking tiene la menor media, pero su ventaja sobre XGBoost (31 bicicletas) es menor que la variabilidad entre particiones; por eso se elige **XGBoost**, más simple y estable, con un error 21 % menor que el de Ridge.
- **Variables decisivas:** el año (crecimiento del sistema) y las condiciones térmicas. Temperatura y sensación térmica son redundantes y se deben leer juntas.
- **Dónde falla:** días con lluvia o nieve, feriados y eventos extremos (el huracán Sandy, 29 de octubre de 2012).

[Notebook](notebooks/Producto2_Estudio_comparativo.ipynb) · [Informe](informes/Producto2_Informe.docx) · [Resultados](resultados/producto2/)
