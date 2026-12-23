# Riesgo crediticio con PySpark, scikit-learn y LIME

**Español** · [English](README.en.md)

<p align="center">
  <a href="https://nbviewer.org/github/Nataly-Cardenas/credit-risk-pyspark-lime/blob/main/Tarea_1_ML.ipynb"><img src="https://raw.githubusercontent.com/Nataly-Cardenas/Nataly-Cardenas/main/assets/proyectos/credit-risk-pyspark-lime.svg" width="100%" alt="Riesgo crediticio con PySpark, scikit-learn y LIME"/></a>
</p>

<p align="center">
  <a href="https://nbviewer.org/github/Nataly-Cardenas/credit-risk-pyspark-lime/blob/main/Tarea_1_ML.ipynb"><img src="https://img.shields.io/badge/Ver%20notebook-0601AB?style=for-the-badge" alt="Ver notebook"/></a>
  <img src="https://img.shields.io/badge/PySpark%203.5-2044FA?style=for-the-badge" alt="PySpark 3.5"/>
  <img src="https://img.shields.io/badge/scikit--learn-776EFE?style=for-the-badge" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/LIME-0601AB?style=for-the-badge" alt="LIME"/>
</p>

Proyecto de clasificación que busca anticipar **qué préstamos terminan en impago**, con más de 1,3 millones de créditos de Lending Club. El mismo problema se plantea en dos entornos, **scikit-learn** (una sola máquina) y **PySpark** (procesamiento distribuido), y usa **LIME** para explicar predicciones individuales.

## Hallazgos del análisis exploratorio

De los 2,26 millones de registros originales se conservan los créditos ya finalizados: **1.345.310**.

- **Uno de cada cinco terminó en impago:** 268.559 préstamos, el 19,96 %.
- **La tasa de interés es la señal más clara:** en promedio, 15,71 % en los préstamos impagos y 12,62 % en los pagados.
- **El puntaje FICO es menor en los impagos:** 692 frente a 702 de media.
- **El propósito importa:** los préstamos para pequeños negocios tienen la tasa de impago más alta.

| Grupo | Tasa de impago |
|---|:---:|
| Pequeños negocios | **29,71 %** |
| Consolidación de deuda | 21,15 % |
| Mejoras del hogar | 17,72 % |
| Vive en arriendo | 23,22 % |
| Tiene hipoteca | 17,21 % |

Son asociaciones, no causas.

## Metodología

```mermaid
flowchart LR
    A[Lending Club<br/>2,26 M registros] --> B[Créditos<br/>finalizados]
    B --> C[Análisis<br/>exploratorio]
    C --> D[scikit-learn<br/>GridSearchCV]
    C --> E[PySpark<br/>CrossValidator]
    D --> F[LIME]
    D --> G[Comparación]
    E --> G
```

| Etapa | Qué se hace |
|---|---|
| Exploración | Distribuciones, Mann-Whitney U, chi-cuadrado, correlaciones, V de Cramér y valores faltantes |
| Preprocesamiento | Imputación, escalado y codificación *one-hot* de 9 variables |
| Modelado | Random Forest en ambos entornos, con 9 combinaciones y validación cruzada de 3 particiones |
| Interpretación | LIME sobre una predicción equivocada del modelo |
| Comparación | Métricas, curvas ROC y tiempos de ejecución |

> [!NOTE]
> El notebook conserva las salidas de la exploración y del preprocesamiento. Las celdas de modelado, LIME y comparación incluyen el código, pero no sus resultados: hay que ejecutarlas para obtenerlos.

## Cómo ejecutarlo

Requiere Python 3.12, Java 17 y unos 8 GB de memoria para Spark.

```bash
git clone https://github.com/Nataly-Cardenas/credit-risk-pyspark-lime.git
cd credit-risk-pyspark-lime
pip install jupyter pyspark==3.5.3 pandas scikit-learn scipy matplotlib seaborn missingno lime
```

1. Descarga `accepted_2007_to_2018Q4.csv` desde [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
2. Cambia las rutas `KAGGLE_DIR` y `data_path` del notebook por la de tu archivo.
3. Abre `Tarea_1_ML.ipynb` y ejecuta las celdas en orden.

## Autoras

- **Nátaly Cárdenas** · [GitHub](https://github.com/Nataly-Cardenas)
- **Laura Rivera** · [GitHub](https://github.com/lauraformore)

Universidad del Norte. Asignatura: Machine Learning. Publicado originalmente como Tarea 1 en [lauraformore/Tareas_ML](https://github.com/lauraformore/Tareas_ML).

Distribuido bajo la [licencia MIT](LICENSE).
