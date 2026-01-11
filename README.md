# Regresión Polinomial para Predicción de Emisiones de CO₂

## Descripción General
Este proyecto implementa un modelo de **Regresión Polinomial** para analizar y predecir emisiones de CO₂ basadas en características técnicas de vehículos.  
Utiliza un dataset real de consumo de combustible y emisiones, permitiendo visualizar relaciones no lineales entre variables como el tamaño del motor, consumo combinado y emisiones contaminantes.

El flujo del análisis incluye:
- Importación y preparación de datos
- Análisis exploratorio mediante gráficos
- Construcción del modelo polinomial
- Entrenamiento y evaluación
- Predicción sobre datos de prueba

---

## Dataset
El dataset utilizado proviene de *CO2 Emissions for New Light-Duty Vehicles*, descargado mediante:

```
curl -o FuelConsumption.csv https://.../FuelConsumptionCo2.csv
```

Variables seleccionadas:
- `ENGINESIZE`
- `CYLINDERS`
- `FUELCONSUMPTION_COMB`
- `CO2EMISSIONS`

---

## Instalación y Requisitos
Asegúrate de tener instaladas las siguientes librerías de Python:

```bash
pip install numpy pandas matplotlib scikit-learn
```

---

## Flujo del Notebook

### 1. Importación de Librerías

```python
import matplotlib.pyplot as plt
import pandas as pd
import pylab as pl
import numpy as np
%matplotlib inline
```

---

### 2. Carga de Datos

```python
df = pd.read_csv("FuelConsumption.csv")
df.head()
```

---

### 3. Selección de Variables

```python
cdf = df[['ENGINESIZE','CYLINDERS','FUELCONSUMPTION_COMB','CO2EMISSIONS']]
cdf.head(9)
```

---

### 4. Visualización del Dataset

Ejemplo: Emisiones de CO₂ vs Tamaño del Motor

```python
plt.scatter(cdf.ENGINESIZE, cdf.CO2EMISSIONS, color='blue')
plt.xlabel("Tamaño del Motor")
plt.ylabel("Emisión de CO₂")
plt.show()
```

---

### 5. División del Dataset en Entrenamiento y Prueba

```python
msk = np.random.rand(len(df)) < 0.8
train = cdf[msk]
test = cdf[~msk]
```

---

### 6. Construcción del Modelo Polinomial

```python
from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2)
train_x_poly = poly.fit_transform(train[['ENGINESIZE']])

clf = linear_model.LinearRegression()
clf.fit(train_x_poly, train['CO2EMISSIONS'])
```

---

### 7. Evaluación del Modelo

```python
from sklearn.metrics import r2_score

test_x_poly = poly.transform(test[['ENGINESIZE']])
test_y = test['CO2EMISSIONS']
test_y_pred = clf.predict(test_x_poly)

print("R2-score:", r2_score(test_y, test_y_pred))
```

---

## Resultados
El modelo permite capturar relaciones no lineales entre el tamaño del motor y las emisiones de CO₂, mejorando la precisión predictiva respecto a un modelo lineal simple.

Incluye:
- Ajuste visual mediante curva polinomial
- Métrica R² para precisión
- Comparación entre valores reales y estimados


