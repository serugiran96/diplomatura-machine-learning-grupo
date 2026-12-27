# PC3 – Grupo 8

Práctica Calificada 3 (Machine Learning para CCSS y Gestión Pública). Entrega: **domingo 27 de diciembre, 11:59 pm**, en Paideia (sube un solo integrante, un único notebook).

## Reparto en 4 partes

| Parte | Secciones del enunciado | Qué hay que hacer | Puntos | Responsable |
|---|---|---|---|---|
| **1** | 1.1 y 1.2 | Preparar los datos de pobreza. Árbol con profundidad 3 y árbol sin límite | 4 | por definir |
| **2** | 1.3 y 1.4 | Random Forest base. GridSearch con accuracy y con recall, e interpretación | 5 | por definir |
| **3** | 3.1 y 3.2 | Red convolucional con Fashion-MNIST | 6 | Cristian |
| **4** | 2.1 y 2.2 | California Housing: regresión lineal vs. red neuronal | 5 | por definir |

Ojo con la numeración: nuestra parte 3 es la sección 3 del enunciado, y la parte 4 es la sección 2.

Ninguna parte tiene que esperar a otra. La parte 2 usa los mismos datos que la 1, pero con el bloque de abajo puede empezar de una vez. En el notebook final se ordena como el enunciado: partes 1, 2, 4 y 3.

## Horario sugerido (es para hoy)

- **6:00 pm:** cada una sube su notebook a esta carpeta, ya ejecutado.
- **8:00 pm:** queda armado el notebook único y lo revisamos todos.
- **10:00 pm:** se sube a Paideia, con margen antes del cierre.

Falta decidir quién junta las partes y quién sube a Paideia.

## Archivos

| Archivo | Contenido |
|---|---|
| `PC3.pdf` | Enunciado |
| `prediccion_pobreza_peru2.csv` | Base de datos de las partes 1 y 2 (las partes 3 y 4 descargan sus datos desde el código) |
| `PC3_parte3.ipynb` | Sección 3: red convolucional |

Los demás se suben como `PC3_parte1.ipynb`, `PC3_parte2.ipynb` y `PC3_parte4.ipynb`.

## Acuerdos para que todo cuadre

- `random_state=2026` en todo. En las partes 3 y 4, además, `keras.utils.set_random_seed(2026)` justo antes de construir la red.
- Las partes 3 y 4 necesitan TensorFlow. Lo más fácil es Google Colab, que ya lo trae.
- Las respuestas van en celdas Markdown, con los números que salieron en su propio notebook. Si vuelven a correr una red, los números pueden moverse un poco, así que hay que revisar el texto.
- Al juntar todo, no hace falta volver a entrenar: se pueden copiar las celdas con sus resultados. Si se vuelve a correr, hay que revisar los números de las respuestas.
- Las partes 1 y 2 empiezan con este mismo bloque, para que los resultados se puedan comparar:

```python
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("prediccion_pobreza_peru2.csv")

y = df["PobrezaMonetaria"]
X = df.drop(columns=["PobrezaMonetaria", "IngresoMensualHogar", "GastoMensualHogar"])

columnas_num = X.select_dtypes(include="number").columns.tolist()
columnas_cat = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=2026)
```

- En la 1.3 c) hay que comparar con el árbol de profundidad 3 de la 1.2 (accuracy y AUC). La parte 1 le pasa esos dos números a la parte 2.
- En la 1.4 son 108 entrenamientos por escenario. Con `GridSearchCV(..., n_jobs=-1)` va bastante más rápido.
