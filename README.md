# Topic-Aware Stance Detection in Tweets

**Introduction to Machine Learning | American University of Beirut | Fall 2026**

**Team:** Arek Bedros Kalayjian, Rami Hassan, Naji Kharsa

## Project Overview

This project classifies English tweets as **FAVOR**, **AGAINST**, or **NONE** toward a specified target using the SemEval-2016 Task 6 (Task A) dataset.

**Research Question:** How do different machine learning algorithms and text feature representations affect stance detection performance across different topics?

We compare three classification algorithms against a majority-class baseline. Our main contribution includes implementing multiclass softmax regression from scratch using NumPy, comparing text representations, and analyzing classification errors across topics.

## Dataset and Evaluation

The dataset contains **2,814 labeled development tweets** across five targets: Atheism, Climate Change, Feminist Movement, Hillary Clinton, and Legalization of Abortion.

- Development split: 80% training (2,251 tweets), 20% validation (563 tweets).
- Official test set: 1,249 separate labeled tweets.
- Random seed: 42.

Datasets are stored locally in `data/training_data.tsv` and `data/test_data.tsv`.

Our primary evaluation metric is:

**Favg = (F1 FAVOR + F1 AGAINST) / 2**

We also examine accuracy, per-topic performance, confusion matrices, and representative classification errors.

## Models

| ID | Algorithm | Implementation |
|---|---|---|
| M0 | Majority-class baseline | scikit-learn |
| M1 | Multiclass softmax regression | From scratch, NumPy |
| M2 | Multinomial Naive Bayes | scikit-learn |
| M3 | Linear Support Vector Machine | scikit-learn |

Feature representations include Bag-of-Words unigrams, unigrams + bigrams, and TF-IDF.

## Setup and Usage

Install dependencies from the repository root:

```bash
python3 -m pip install -r requirements.txt
```

Run the experiments:

```bash
python3 src/compare_models.py
python3 src/error_analysis.py
python3 src/feature_comparison.py
python3 src/tune_models.py
python3 src/learning_curve.py
```

To reproduce the original softmax regularization and feature experiments:

```bash
python3 src/softmax.py
```

Generated results and figures are saved in `results/` and `figures/`, respectively.

## Experimental Results

Best configurations selected using validation Favg:

| Model | Best Validation Favg |
|---|---:|
| M0: Majority baseline | 0.3233 |
| M1: Softmax regression | 0.6097 |
| M2: Naive Bayes | 0.6134 |
| **M3: Linear SVM** | **0.6207** |

**Selected model:** Linear SVM with Bag-of-Words unigrams + bigrams, using C = 0.01.

### Official Test Results

The selected model was retrained on all 2,814 development tweets and evaluated on the separate 1,249-tweet official test set.

| Metric | Score |
|---|---:|
| **Test Favg** | **0.6465** |
| Test accuracy | 0.6477 |

The final evaluation was performed using:

```bash
python3 src/final_evaluation.py --test-file data/test_data.tsv --confirm-final
```

The official test set was used only after model selection. The results show that stance classification remains challenging, particularly for the **NONE** class and tweets expressing implicit or context-dependent opinions.

## References

- [Mohammad et al. (2016), SemEval-2016 Task 6: Detecting Stance in Tweets](https://aclanthology.org/S16-1003/)
- [SemEval-2016 Task 6 dataset mirror](https://github.com/emsrc/SemEval2016_T6_Stance_Detection)
- [Patra et al. (2016), Stance Detection Using Support Vector Machines](https://aclanthology.org/S16-1071/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)

*Dataset redistribution is subject to the original dataset's terms.*
