# Topic-Aware Stance Detection in Tweets

**Introduction to Machine Learning | American University of Beirut | Fall 2026**  
**Team:** Arek Bedros Kalayjian, Rami Hassan, Naji Kharsa

## Project overview

We classify English tweets as **FAVOR**, **AGAINST**, or **NONE** toward a specified target using the [SemEval-2016 Task 6 (Task A)](https://aclanthology.org/S16-1003/) dataset.

Our research investigates **how classification algorithms and text representations affect stance detection, and where different approaches succeed or fail**. The main contribution is a reproducible comparison, including a softmax regression classifier implemented from scratch with NumPy, together with topic-level and error analysis. Training-set size is a secondary investigation.

## Dataset and evaluation

The dataset contains **2,814 labeled training tweets** across five topics: Atheism, Climate Change, Feminist Movement, Hillary Clinton, and Legalization of Abortion. We use a stratified **80/20 development split** (2,251 training; 563 validation), with random seed 42. The separately released official test set is reserved for final evaluation.

Our primary metric is the official stance measure:

\[
F_{\mathrm{avg}}=\frac{F1_{\mathrm{FAVOR}}+F1_{\mathrm{AGAINST}}}{2}.
\]

We also examine accuracy, per-topic F1, and confusion matrices.

## Models

| ID | Algorithm | Implementation |
|---|---|---|
| M0 | Majority-class baseline | scikit-learn `DummyClassifier` |
| M1 | Multiclass softmax regression | **From scratch, NumPy** |
| M2 | Multinomial Naive Bayes | scikit-learn |
| M3 | Linear SVM | scikit-learn |

**Feature choices** (unigrams, unigrams + bigrams, and TF-IDF) are evaluated separately from algorithm choice.

## Setup and usage

From the repository root, install dependencies:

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

For the original from-scratch softmax training and L2 sweep:

```bash
python3 src/softmax.py
```

Scripts load `training_data.tsv` from the repository root or download it from the [dataset mirror](https://github.com/emsrc/SemEval2016_T6_Stance_Detection) if absent. Generated tables and plots are stored in `results/` and `figures/` (some older outputs may remain in the root). Source scripts are in `src/`.

**Final evaluation:** Only after fixing the chosen model and hyperparameters, obtain the official labeled test file and run `src/final_evaluation.py` as documented in that script. Do not tune models against the official test set.

## Initial validation results

These results use **unigram word counts** on the same 563-example validation set, **not the official test set**.

| Model | Validation F_avg |
|---|---:|
| M0: Majority | 0.3233 |
| **M1: Softmax (L2 = 0.01)** | **0.6018** |
| M2: Naive Bayes (alpha = 1) | 0.5895 |
| M3: Linear SVM (C = 1) | 0.5978 |

These are initial configurations, not final model rankings. Further tuning and detailed error analysis are needed.

## References

- [Mohammad et al. (2016), SemEval-2016 Task 6: Detecting Stance in Tweets](https://aclanthology.org/S16-1003/)
- [SemEval-2016 Task 6 dataset/code mirror](https://github.com/emsrc/SemEval2016_T6_Stance_Detection)
- [Patra et al. (2016), Stance Detection Using Support Vector Machines](https://aclanthology.org/S16-1071/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)

Please verify the dataset's redistribution terms before publishing copies of the data.
