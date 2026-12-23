# Credit Risk with PySpark, scikit-learn and LIME

[Español](README.md) · **English**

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

```mermaid
flowchart LR
    A[Lending Club<br/>2.26 M records] --> B[Finished<br/>loans]
    B --> C[Exploratory<br/>analysis]
    C --> D[scikit-learn<br/>GridSearchCV]
    C --> E[PySpark<br/>CrossValidator]
    D --> F[LIME]
    D --> G[Comparison]
    E --> G
```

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
