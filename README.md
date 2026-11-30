# Credit Scoring Model

## 1. Project Overview

The Credit Scoring Model is a Machine Learning project that predicts the creditworthiness of loan applicants based on their financial and personal information.

The model classifies applicants into two categories:
- Good Credit Risk
- Bad Credit Risk

This project was developed as part of the CodeAlpha Machine Learning Internship.

## 2. Problem Statement

Financial institutions need to evaluate the creditworthiness of applicants before approving loans.

This project uses Machine Learning algorithms to analyse applicant information and predict whether an applicant represents a good or bad credit risk.

## 3. Dataset

- Dataset: German Credit Data
- Source: UCI Machine Learning Repository
- Total Records: 1,000
- Input Features: 20
- Target: Credit Risk

The original target values are:
- 1 = Good Credit
- 2 = Bad Credit

For model training, these values were converted into:
- 0 = Good Credit
- 1 = Bad Credit

## 4. Machine Learning Algorithms Used

Three classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

## 5. Data Preprocessing

The following preprocessing techniques were applied:

- Handling categorical features using One-Hot Encoding.
- Scaling numerical features using StandardScaler.
- Splitting the dataset into training and testing sets.
- Using an 80:20 training and testing ratio.

## 6. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix

### Performance Comparison

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 78% | 62.5% | 75.5% |
| Precision | 66.67% | 38.46% | 64.86% |
| Recall | 53.33% | 41.67% | 40% |
| F1 Score | 59.26% | 40% | 49.48% |
| ROC-AUC | 80.40% | 56.55% | 77.70% |

### Best Performing Model

Logistic Regression achieved the best overall results among the three tested algorithms, with an accuracy of 78% and ROC-AUC score of 80.40%.

Therefore, Logistic Regression was selected as the final model.

## 7. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- VS Code

## 8. Project Structure

```text
CodeAlpha_CreditScoring/
│
├── credit_scoring.py
├── dataset/
│   ├── german.data
│   └── german.doc
│
├── models/
│   ├── credit_scoring_model.pkl
│   └── preprocessor.pkl
│
└── README.md
```

## 9. How to Run the Project

1. Clone or download this repository.
2. Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn joblib
```

3. Make sure the dataset is available inside the `dataset` folder.
4. Run the Python file:

```bash
python credit_scoring.py
```

5. The program trains the three classification models, evaluates their performance and saves the selected model and preprocessor inside the `models` folder.

## 10. Limitations

- The project uses a historical educational dataset.
- Model performance may vary with different datasets.
- The model is developed for educational purposes and is not intended for real-world loan approval decisions.

## 11. Conclusion

This project demonstrates how Machine Learning classification algorithms can be used for credit risk prediction.

By implementing and comparing Logistic Regression, Decision Tree and Random Forest, the project identifies Logistic Regression as the best-performing model among the tested algorithms.