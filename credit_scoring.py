import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.compose import ColumnTransformer


# Step 2: Load Dataset

df = pd.read_csv("dataset/german.data", sep=r"\s+", header=None)

columns = [
    "checking_account", "duration", "credit_history",
    "purpose", "credit_amount", "savings",
    "employment", "installment_rate", "personal_status",
    "other_debtors", "residence", "property",
    "age", "other_installment_plans", "housing",
    "existing_credits", "job", "dependents",
    "telephone", "foreign_worker", "credit_risk"
]

df.columns = columns


# Step 3: Explore Dataset

print("First 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nCredit Risk Distribution:")
print(df["credit_risk"].value_counts())


# Step 4: Identify Categorical Columns

categorical_columns = df.select_dtypes(
    include=["str", "object"]
).columns

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumber of Categorical Columns:")
print(len(categorical_columns))


# Step 5: Display Unique Categorical Values

print("\nUnique Values in Categorical Columns:")

for column in categorical_columns:
    print(column, ":", df[column].unique())


# Step 6: Separate Features and Target

X = df.drop("credit_risk", axis=1)

y = df["credit_risk"].map({
    1: 0,
    2: 1
})

print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Distribution:")
print(y.value_counts())


# Step 7: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


# Step 8: Identify Numerical Columns

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

print("\nNumerical Columns:")
print(numerical_columns)

print("\nNumber of Numerical Columns:")
print(len(numerical_columns))


# Step 9: Create Preprocessing Transformer

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numerical", StandardScaler(), numerical_columns)
    ]
)

print("\nPreprocessing Transformer Created Successfully!")


# Step 10: Apply Preprocessing

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("\nProcessed Training Data Shape:")
print(X_train_processed.shape)

print("\nProcessed Testing Data Shape:")
print(X_test_processed.shape)
# Step 11: Train Logistic Regression Model

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train_processed, y_train)

print("\nLogistic Regression Model Trained Successfully!")
# Step 12: Make Predictions

y_pred = logistic_model.predict(X_test_processed)

print("\nFirst 10 Predictions:")
print(y_pred[:10])

print("\nActual Values:")
print(y_test.values[:10])
# Step 13: Evaluate Logistic Regression

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nLogistic Regression Evaluation:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
# Step 14: Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
# Train Decision Tree Model
decision_tree_model = DecisionTreeClassifier(random_state=42)

decision_tree_model.fit(X_train_processed, y_train)

print("\nDecision Tree Model Trained Successfully!")
# Make Predictions using Decision Tree
y_pred_tree = decision_tree_model.predict(X_test_processed)

print("\nFirst 10 Decision Tree Predictions:")
print(y_pred_tree[:10])

print("\nFirst 10 Actual Values:")
print(y_test[:10].values)
# Evaluate Decision Tree Accuracy
tree_accuracy = accuracy_score(y_test, y_pred_tree)

print("\nDecision Tree Accuracy:", tree_accuracy)
tree_precision = precision_score(y_test, y_pred_tree)
tree_recall = recall_score(y_test, y_pred_tree)
tree_f1 = f1_score(y_test, y_pred_tree)

print("\nDecision Tree Precision:", tree_precision)
print("Decision Tree Recall:", tree_recall)
print("Decision Tree F1 Score:", tree_f1)
tree_cm = confusion_matrix(y_test, y_pred_tree)

print("\nDecision Tree Confusion Matrix:")
print(tree_cm)
# Train Random Forest Model
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest_model.fit(X_train_processed, y_train)

print("\nRandom Forest Model Trained Successfully!")
# Make Predictions using Random Forest
y_pred_rf = random_forest_model.predict(X_test_processed)

print("\nFirst 10 Random Forest Predictions:")
print(y_pred_rf[:10])

print("\nFirst 10 Actual Values:")
print(y_test[:10].values)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\nRandom Forest Accuracy:", rf_accuracy)
rf_precision = precision_score(y_test, y_pred_rf)
rf_recall = recall_score(y_test, y_pred_rf)
rf_f1 = f1_score(y_test, y_pred_rf)

print("\nRandom Forest Precision:", rf_precision)
print("Random Forest Recall:", rf_recall)
print("Random Forest F1 Score:", rf_f1)
# Logistic Regression ROC-AUC
y_prob_lr = logistic_model.predict_proba(X_test_processed)[:, 1]

lr_roc_auc = roc_auc_score(y_test, y_prob_lr)

print("\nLogistic Regression ROC-AUC:", lr_roc_auc)
# Decision Tree ROC-AUC
y_prob_tree = decision_tree_model.predict_proba(X_test_processed)[:, 1]

tree_roc_auc = roc_auc_score(y_test, y_prob_tree)

print("\nDecision Tree ROC-AUC:", tree_roc_auc)
y_prob_rf = random_forest_model.predict_proba(X_test_processed)[:, 1]

rf_roc_auc = roc_auc_score(y_test, y_prob_rf)

print("\nRandom Forest ROC-AUC:", rf_roc_auc)
# Random Forest Confusion Matrix
rf_cm = confusion_matrix(y_test, y_pred_rf)

print("\nRandom Forest Confusion Matrix:")
print(rf_cm)
# Save the trained model and preprocessor

joblib.dump(logistic_model, "models/credit_scoring_model.pkl")

joblib.dump(preprocessor, "models/preprocessor.pkl")

print("\nModel and Preprocessor Saved Successfully!")
# Load the saved model

loaded_model = joblib.load("models/credit_scoring_model.pkl")

print("\nSaved Model Loaded Successfully!")
# Load the saved preprocessor
loaded_preprocessor = joblib.load("models/preprocessor.pkl")

# Select one applicant from the testing dataset
sample_applicant = X_test.iloc[[0]]

# Transform the applicant's data
sample_processed = loaded_preprocessor.transform(sample_applicant)

# Predict credit risk
prediction = loaded_model.predict(sample_processed)[0]

# Display the result
if prediction == 0:
    print("\nPredicted Credit Risk: Good Credit")
else:
    print("\nPredicted Credit Risk: Bad Credit")
