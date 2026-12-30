# Fake Job Posting Detection

Predicts whether a job posting is fake, using its text and a few other columns.

## Data
Kaggle "Real / Fake Job Posting Prediction": 17,880 postings, 4.84% fake.
Download it from [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) and put `fake_job_postings.csv` next to the notebook.

## Method
1. Dropped `job_id` and removed 281 duplicate rows.
2. Split 80/20 with the same share of fake jobs in both parts.
3. TF-IDF for the text and one-hot encoding for the categories, inside one scikit-learn Pipeline.
4. Compared Logistic Regression, Linear SVM and Random Forest with 5-fold cross-validation.
5. Tuned the best one (Linear SVM, balanced class weights) with GridSearchCV.

## Model comparison (fake class, 5-fold cross-validation)

I used these scores, from the training data only, to choose the model.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Linear SVM (balanced)** | 0.849 | 0.812 | **0.829** |
| Linear SVM | 0.955 | 0.723 | 0.822 |
| Random Forest | 0.990 | 0.626 | 0.766 |
| Random Forest (balanced) | 0.984 | 0.540 | 0.696 |
| Logistic Regression (balanced) | 0.550 | 0.874 | 0.675 |
| Logistic Regression | 0.942 | 0.450 | 0.609 |

The two Linear SVMs are almost equal. I chose the balanced one because it misses fewer fake jobs.

## Final results (fake class, test set)

67 of the 171 fake test jobs reuse a description from the training data. The last row leaves
out all repeated descriptions, so it is the fairer estimate for new scams.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Always "genuine" | 0.00 | 0.00 | 0.00 |
| Random Forest | 1.00 | 0.64 | 0.78 |
| Linear SVM (balanced, C=3) | 0.89 | 0.84 | 0.86 |
| Same Linear SVM, only new descriptions | 0.81 | 0.73 | 0.77 |

## Limitations
- Only 171 fake jobs in the test set.
- One old dataset, not tested on recent postings.
- It should support a human check, not replace it.

## Run
    pip install -r requirements.txt
    jupyter notebook fake_job_postings.ipynb
