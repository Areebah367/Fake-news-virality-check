[README.md](https://github.com/user-attachments/files/28909213/README.md)
# Fake News Detection — ADS Final Project

A full end-to-end data science project that predicts whether a news article is **fake or real** using engineered linguistic and temporal features, culminating in a Random Forest classifier that achieves **0.99 accuracy** on the held-out test set.

---

## Problem Statement

> *"Can we predict whether a news article is fake or real based on when it was published and how emotionally charged its language is?"*

---

## Hypotheses

| # | Hypothesis | Finding |
|---|-----------|---------|
| H1 | Fake articles use higher rates of exclamation marks, question marks, and ALL CAPS words (typographic cues) | **Confirmed** — ALL CAPS rate in headlines is the single strongest predictor |
| H2 | Fake news intensity differs across political periods | **Confirmed** — temporal patterns found via statistical testing |
| H3 | Fake articles are more emotionally charged (higher VADER sentiment) | **Confirmed** — significant sentiment difference detected |
| H4 | A machine learning model can reliably distinguish fake from real news | **Confirmed** — 0.99 F1 on test set |

---

## Dataset

Three `.tsv` files (train/validation/test split):

| Split | Purpose |
|-------|---------|
| `train.tsv` | Model training |
| `validation.tsv` | Hyperparameter tuning |
| `test.tsv` | Final evaluation |

Labels are binary: **0 = Fake**, **1 = Real**. The dataset is nearly balanced across all splits (~50/50).

**Columns:** `id`, `label`, `title`, `text`, `subject`, `date`

---

## Project Structure

```
ADS_Final_Project.ipynb   # Single notebook covering all 4 milestones
README.md
```

The notebook is organized into four milestones:

### Milestone 1 — Data Cleaning
- Loaded and merged train/test/validation splits
- Removed short/malformed headlines (length ≤ 2 words)
- Handled missing values and duplicates
- Parsed and normalized the `date` column
- Dropped the `subject` column (articles in Middle-East, US_News, and Government_News categories were exclusively fake — including it would cause data leakage)
- Engineered punctuation-count features: exclamation marks, question marks, ALL CAPS word rate (for both article body and headline)

### Milestone 2 — Visualization & Statistical Analysis
- Keyword extraction (bag-of-words and bigrams) with top-5 keyword selection per label
- VADER sentiment scoring for both article titles and bodies
- Mann-Whitney U tests to verify sentiment differences between fake and real articles
- Temporal analysis of fake news intensity across political periods
- Correlation heatmap of all engineered features vs. the label
- Binned proportion charts showing how ALL CAPS rate and sentiment gap relate to the label

### Milestone 3 — Model Exploration
- Spearman correlation screening to rank feature importance
- Standardization of numerical features (required for kNN)
- Trained and compared three classifiers:

| Model | Macro F1 |
|-------|----------|
| k-Nearest Neighbors | 0.96 |
| Logistic Regression | 0.97 |
| Random Forest | **best** |

- Hyperparameter tuning via cross-validation on the validation set

### Milestone 4 — Final Evaluation
- Best model (Random Forest) evaluated on the held-out **test set**
- **Final results: 0.99 accuracy, precision, recall, and F1-score**
- All four hypotheses confirmed

---

## Features Used

| Feature | Source |
|---------|--------|
| Exclamation mark rate (text & title) | Milestone 1 |
| Question mark rate (text & title) | Milestone 1 |
| ALL CAPS word rate (text & title) | Milestone 1 |
| VADER compound sentiment (text & title) | Milestone 2 |
| Sentiment gap (title vs. body) | Milestone 2 |
| Top keywords (binary flags) | Milestone 2 |
| Publication date / temporal features | Milestone 1 |

---

## Setup & Usage

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn vaderSentiment
```

### Running the Notebook

1. Clone this repository.
2. Place `train.tsv`, `validation.tsv`, and `test.tsv` at the path referenced in the notebook (or update the path constants in the **Imports & Setup** cell).
3. Open `ADS_Final_Project.ipynb` in Jupyter or Google Colab.
4. Run all cells in order — each milestone builds on the previous one.

> **Note:** The notebook was developed in Google Colab with files stored in Google Drive. If running locally, update the `drive.mount` call and file path strings in the setup cell.

---

## Results

```
Accuracy : 0.99
Precision: 0.99
Recall   : 0.99
F1-Score : 0.99
```

Key finding: **ALL CAPS rate in headlines** is the single strongest individual predictor of fake news, outperforming raw sentiment scores.

---

## Authors

Built as the final project for an Applied Data Science course.
