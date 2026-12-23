# Riesgo crediticio con PySpark, scikit-learn y LIME

<details>
<summary><b>🇬🇧 Read in English</b></summary>
<br>

**Credit Risk with PySpark, scikit-learn and LIME**


<p align="center">
  <a href="https://nbviewer.org/github/Nataly-Cardenas/credit-risk-pyspark-lime/blob/main/Tarea_1_ML.ipynb"><img src="https://raw.githubusercontent.com/Nataly-Cardenas/Nataly-Cardenas/main/assets/proyectos/credit-risk-pyspark-lime-en.svg" width="100%" alt="Credit risk with PySpark, scikit-learn and LIME"/></a>
</p>

<p align="center">
  <a href="https://nbviewer.org/github/Nataly-Cardenas/credit-risk-pyspark-lime/blob/main/Tarea_1_ML.ipynb"><img src="https://img.shields.io/badge/View%20notebook-0601AB?style=for-the-badge" alt="View notebook"/></a>
  <img src="https://img.shields.io/badge/PySpark%203.5-2044FA?style=for-the-badge" alt="PySpark 3.5"/>
  <img src="https://img.shields.io/badge/scikit--learn-776EFE?style=for-the-badge" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/LIME-0601AB?style=for-the-badge" alt="LIME"/>
</p>

Classification project that aims to anticipate **which loans end in default**, using more than 1.3 million Lending Club loans. The same problem is set up in two environments, **scikit-learn** (a single machine) and **PySpark** (distributed processing), and **LIME** is used to explain individual predictions.

*The notebook is in Spanish.*

## Findings from the exploratory analysis

Out of 2.26 million original records, only finished loans are kept: **1,345,310**.

- **One in five ended in default:** 268,559 loans, 19.96%.
- **The interest rate is the clearest signal:** 15.71% on average for defaulted loans versus 12.62% for repaid ones.
- **FICO scores are lower among defaults:** a mean of 692 versus 702.
- **Purpose matters:** small business loans have the highest default rate.

| Group | Default rate |
|---|:---:|
| Small business | **29.71%** |
| Debt consolidation | 21.15% |
| Home improvement | 17.72% |
| Renters | 23.22% |
| Mortgage holders | 17.21% |

These are associations, not causes.

## Methodology

**Steps:** Lending Club (2.26 M records) → finished loans → exploratory analysis → scikit-learn (GridSearchCV) and PySpark (CrossValidator) → LIME and comparison.

| Stage | What it does |
|---|---|
| Exploration | Distributions, Mann-Whitney U, chi-square, correlations, Cramér's V and missing values |
| Preprocessing | Imputation, scaling and one-hot encoding of 9 variables |
| Modeling | Random Forest in both environments, with 9 combinations and 3-fold cross-validation |
| Interpretation | LIME on one wrong prediction of the model |
| Comparison | Metrics, ROC curves and run times |

> [!NOTE]
> The notebook keeps the outputs of the exploration and preprocessing stages. The modeling, LIME and comparison cells include the code but not their results: they must be run to obtain them.

## How to run it

Python 3.12, Java 17 and about 8 GB of memory for Spark are required.

```bash
git clone https://github.com/Nataly-Cardenas/credit-risk-pyspark-lime.git
cd credit-risk-pyspark-lime
pip install jupyter pyspark==3.5.3 pandas scikit-learn scipy matplotlib seaborn missingno lime
```

1. Download `accepted_2007_to_2018Q4.csv` from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
2. Change the `KAGGLE_DIR` and `data_path` paths in the notebook to point to your file.
3. Open `Tarea_1_ML.ipynb` and run the cells in order.

## Authors

- **Nátaly Cárdenas** · [GitHub](https://github.com/Nataly-Cardenas)
- **Laura Rivera** · [GitHub](https://github.com/lauraformore)

Universidad del Norte. Course: Machine Learning. Originally published as Assignment 1 in [lauraformore/Tareas_ML](https://github.com/lauraformore/Tareas_ML).

Distributed under the [MIT license](LICENSE).

</details>

<details open>
<summary><b>🇪🇸 Español</b></summary>
<br>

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

</details>
