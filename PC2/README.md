# PC2 – Grupo 8

Práctica Calificada 2 (Machine Learning para CCSS y Gestión Pública). Entrega: **miércoles 16 de diciembre, 11:59 pm**, en Paideia (sube un solo integrante, un único notebook).

## Archivos

| Archivo | Contenido |
|---|---|
| `boston.csv` | Base de datos (secciones 1 y 2) |
| `PC2_parte1.ipynb` | Sección 1 (datos) y 1.1: selección del grado del polinomio |

Las demás partes (1.2, 2.1 y 2.2) se suben a esta misma carpeta. Al final las juntamos en un solo notebook.

## Acuerdos para que todo cuadre

- `random_state=2026` en todo, salvo donde el enunciado pide otra semilla (en la 1.2, las semillas 0 a 9).
- Leer la base con `pd.read_csv("boston.csv")`, desde esta carpeta.
- **Grado elegido en la 1.1: 6.** Es el que se usa en la 1.2.
- **En la 1.2, usar `modelo_polinomico(6)`** y no `make_pipeline(PolynomialFeatures(6), LinearRegression())` tal cual. En scikit-learn 1.9 o más reciente, la pista del enunciado calcula mal los polinomios desde el grado 5 (en `PC2_parte1.ipynb` está explicado y comprobado). `modelo_polinomico` da el resultado correcto en cualquier versión. Para ver su versión: `import sklearn; print(sklearn.__version__)`.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression

def modelo_polinomico(d):
    """Regresión polinómica de grado d sobre lstat (estandarizando antes y después de crear las potencias)."""
    return make_pipeline(StandardScaler(),
                         PolynomialFeatures(d, include_bias=False),
                         StandardScaler(),
                         LinearRegression())
```
