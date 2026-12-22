<p align="center">
  <img src="assets/banner.gif" alt="ML Classification Lab" width="100%">
</p>

<h1 align="center">ML Classification Lab</h1>

<p align="center">
  Choose a dataset, train two classifiers, and compare them fairly on the same test split.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-Classification-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Datasets-10-2563EB" alt="10 datasets">
  <img src="https://img.shields.io/badge/License-Apache%202.0-7C3AED" alt="Apache License 2.0">
</p>

## Overview

**ML Classification Lab** is an interactive machine-learning project built around one main example — predicting whether a student will **pass or fail** — and extended with nine additional classification datasets.

When the program starts, it displays a numbered menu. Pick a dataset and the lab will:

1. Load and clean the selected dataset.
2. Remove identifier and empty columns.
3. Encode categorical features.
4. Split the data into **80% training** and **20% testing**.
5. Train **Logistic Regression** and **Gaussian Naive Bayes**.
6. Compare Accuracy, Balanced Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.

## Main Example: Student Classification

The student dataset contains **500 students** and six predictive features:

- Study hours
- Attendance percentage
- Assignments completed
- Class participation score
- Sleep hours
- Whether the student has a tutor

`Student_ID` is removed because it is only an identifier, not a meaningful feature. The target is `Final_Result` (**Pass** or **Fail**).

| Model | Test Accuracy | Confusion Matrix |
|---|---:|---|
| Logistic Regression | **94.00%** | `[[79, 2], [4, 15]]` |
| Gaussian Naive Bayes | **94.00%** | `[[81, 0], [6, 13]]` |

Both models reach 94% accuracy, but they make different mistakes. Logistic Regression finds more passing students, while Gaussian Naive Bayes makes no false Pass predictions on this split.

## Datasets

| # | Dataset | Prediction Task |
|---:|---|---|
| 1 | Student Classification | Pass or Fail |
| 2 | Bank Marketing | Term-deposit subscription |
| 3 | Banknote Authentication | Banknote class |
| 4 | Breast Cancer | Malignant or Benign |
| 5 | Diabetes | Diabetes outcome |
| 6 | Glass Identification | Glass type |
| 7 | Online Shopper Behavior | Buyer or Non-buyer |
| 8 | Raisin | Raisin variety |
| 9 | Seeds | Wheat seed variety |
| 10 | Wine | Wine cultivar |

## Results Across All Datasets

![Model comparison](assets/model_comparison.png)

| Dataset | Logistic Regression | Gaussian Naive Bayes | Higher Accuracy |
|---|---:|---:|---|
| Student Classification | 94.00% | 94.00% | Tie |
| Bank Marketing | 82.36% | 73.00% | Logistic Regression |
| Banknote Authentication | 97.82% | 81.09% | Logistic Regression |
| Breast Cancer | 95.61% | 93.86% | Logistic Regression |
| Diabetes | 73.38% | 74.03% | Gaussian Naive Bayes |
| Glass Identification | 72.09% | 48.84% | Logistic Regression |
| Online Shopper Behavior | 93.00% | 91.00% | Logistic Regression |
| Raisin | 83.33% | 81.11% | Logistic Regression |
| Seeds | 90.48% | 85.71% | Logistic Regression |
| Wine | 97.22% | 100.00% | Gaussian Naive Bayes |

Results use an 80/20 split with `random_state=45`. Accuracy alone does not tell the whole story, especially for imbalanced or multi-class datasets, so the program also reports macro Precision, Recall, F1 Score, Balanced Accuracy, and the Confusion Matrix.

## How to Run

Clone the repository and install the requirements:

```bash
git clone https://github.com/YoussefMagedMG/ML-Classification-Lab.git
cd ML-Classification-Lab
pip install -r requirements.txt
```

Start the interactive numbered menu:

```bash
python classifier_lab.py
```

Or select a dataset directly by number or key:

```bash
python classifier_lab.py --dataset 1
python classifier_lab.py --dataset student
python classifier_lab.py --dataset wine
```

Evaluate all ten datasets and save CSV/JSON results:

```bash
python classifier_lab.py --all
```

## Project Brief

A concise PDF report is included at [ML_Classification_Lab_Brief.pdf](ML_Classification_Lab_Brief.pdf). It follows the same structure as a college project report: Introduction, Dataset Description, Model Building Steps, Evaluation Results, and Conclusion.

## Notebook

A Jupyter/Colab-friendly notebook is included at:

```text
notebooks/ml_classification_lab.ipynb
```

Change the dataset number in the notebook to explore any of the ten datasets.

## Project Structure

```text
ML-Classification-Lab/
├── assets/
│   ├── banner.gif
│   ├── banner.png
│   └── model_comparison.png
├── data/
│   └── 10 classification datasets
├── notebooks/
│   └── ml_classification_lab.ipynb
├── results/
│   ├── all_datasets_results.csv
│   └── all_datasets_results.json
├── tests/
│   └── test_classifier_lab.py
├── classifier_lab.py
├── ML_Classification_Lab_Brief.pdf
├── requirements.txt
├── LICENSE
└── README.md
```

## Technologies

- Python
- pandas
- scikit-learn
- Matplotlib
- Jupyter Notebook

## Author

**Youssef Maged** — Computer Science & AI student, developer, maker, and inventor.

- GitHub: [@YoussefMagedMG](https://github.com/YoussefMagedMG)
- LinkedIn: [Youssef Maged](https://www.linkedin.com/in/youssefmagedmg/)

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
