import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# Task 1 - Student Pass/Fail Prediction Analyzer

print("\nSTUDENT PASS/FAIL PREDICTION ANALYZER")

# Create actual and predicted results
# 1 = Pass, 0 = Fail

actual = [1, 1, 0, 0, 1, 0, 1, 0, 1, 1,
          0, 1, 0, 1, 0, 0, 1, 1, 0, 1]

predicted = [1, 0, 0, 0, 1, 1, 1, 0, 1, 1,
             0, 0, 0, 1, 1, 0, 1, 1, 0, 1]

# Create DataFrame

df = pd.DataFrame({
    "Actual_Result": actual,
    "Predicted_Result": predicted
})

print("\nStudent Results:")
print(df)

# Calculate confusion matrix

cm = confusion_matrix(actual, predicted)

print("\nConfusion Matrix:")
print(cm)

# Identify TP, TN, FP and FN

TN, FP, FN, TP = cm.ravel()

print("\nTrue Positive:", TP)
print("True Negative:", TN)
print("False Positive:", FP)
print("False Negative:", FN)

# Correct and incorrect predictions

correct = TP + TN
incorrect = FP + FN

print("\nTotal Students:", len(actual))
print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

# Calculate evaluation metrics

accuracy = accuracy_score(actual, predicted)
precision = precision_score(actual, predicted)
recall = recall_score(actual, predicted)
f1 = f1_score(actual, predicted)

print("\nEvaluation Metrics:")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

# Explanation

print("\nExplanation:")
print(TP, "students were correctly predicted as Pass.")
print(TN, "students were correctly predicted as Fail.")
print(FP, "failed students were incorrectly predicted as Pass.")
print(FN, "passed students were incorrectly predicted as Fail.")

# Display confusion matrix heatmap

plt.figure(figsize=(7, 5))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"],
            yticklabels=["Fail", "Pass"])

plt.title("Student Pass/Fail Confusion Matrix")
plt.xlabel("Predicted Results")
plt.ylabel("Actual Results")
plt.tight_layout()
plt.show()


# Task 2 - Decision Tree Parameter Experiment

print("\nDECISION TREE PARAMETER EXPERIMENT")

# Load Breast Cancer dataset

dataset = load_breast_cancer()

X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = dataset.target

print("\nFirst 10 Records:")
print(X.head(10))

print("\nDataset Shape:", X.shape)

# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Different max_depth values

depth_values = [2, 3, 5, 8, 10, None]

results = []

# Train Decision Tree models

for depth in depth_values:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Make predictions

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    # Calculate accuracy

    train_accuracy = accuracy_score(y_train, train_pred)
    test_accuracy = accuracy_score(y_test, test_pred)

    results.append({
        "Max_Depth": str(depth),
        "Training_Accuracy": round(train_accuracy * 100, 2),
        "Testing_Accuracy": round(test_accuracy * 100, 2)
    })

# Create comparison table

results_df = pd.DataFrame(results)

print("\nModel Comparison Table:")
print(results_df.to_string(index=False))

# Identify the best max_depth

best_index = results_df["Testing_Accuracy"].idxmax()
best_model = results_df.loc[best_index]

print("\nBest Model:")
print("Best Max Depth:", best_model["Max_Depth"])
print("Training Accuracy:", best_model["Training_Accuracy"], "%")
print("Testing Accuracy:", best_model["Testing_Accuracy"], "%")

# Explanation

print("\nExplanation:")
print("A smaller max_depth creates a simpler Decision Tree.")
print("A very small depth may cause underfitting.")
print("A larger max_depth creates a more complex Decision Tree.")
print("A very large depth may cause overfitting.")
print("Training accuracy may be higher because the model")
print("has already learned from the training data.")
print("Testing accuracy measures performance on unseen data.")

# Training vs Testing accuracy graph

plt.figure(figsize=(9, 5))

plt.plot(
    results_df["Max_Depth"],
    results_df["Training_Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    results_df["Max_Depth"],
    results_df["Testing_Accuracy"],
    marker="s",
    label="Testing Accuracy"
)

plt.title("Decision Tree - Training vs Testing Accuracy")
plt.xlabel("Max Depth")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nBoth Tasks Completed Successfully!")