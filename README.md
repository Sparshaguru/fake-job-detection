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

## Results (fake class, test set)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Always "genuine" | 0.00 | 0.00 | 0.00 |
| Random Forest | 1.00 | 0.64 | 0.78 |
| Linear SVM (balanced, C=3) | 0.89 | 0.84 | 0.86 |
| Same Linear SVM, only new descriptions | 0.81 | 0.73 | 0.77 |

67 of the 171 fake test jobs reuse a description from the training data. The last row leaves
out all repeated descriptions, so it is the fairer estimate for new scams.

## Limitations
- Only 171 fake jobs in the test set.
- One old dataset, not tested on recent postings.
- It should support a human check, not replace it.

## Run
    pip install -r requirements.txt
    jupyter notebook fake_job_postings.ipynb