import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

print("CUSTOMER PURCHASE PREDICTION METRICS ANALYZER")

# Create customer purchase dataset
actual = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1,
          0, 1, 0, 1, 0, 0, 1, 1, 0, 1]

predicted = [1, 0, 1, 0, 0, 1, 1, 0, 1, 1,
             0, 1, 0, 1, 1, 0, 1, 0, 0, 1]

df = pd.DataFrame({
    "Actual_Purchase": actual,
    "Predicted_Purchase": predicted
})

print("\nCustomer Purchase Dataset:")
print(df)

# Confusion matrix
cm = confusion_matrix(actual, predicted)

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Positive:", tp)
print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)

# Calculate classification metrics
precision = precision_score(actual, predicted)
recall = recall_score(actual, predicted)
f1 = f1_score(actual, predicted)

print("\nPrecision Score:", round(precision, 4))
print("Recall Score:", round(recall, 4))
print("F1-Score:", round(f1, 4))

# Manual F1-Score calculation
manual_f1 = 2 * (precision * recall) / (precision + recall)

print("\nManual F1-Score:", round(manual_f1, 4))

# Compare manual and sklearn F1-Score
if round(manual_f1, 4) == round(f1, 4):
    print("Manual and sklearn F1-Scores are equal.")

# Create metrics comparison table
results = pd.DataFrame({
    "Metric": ["Precision", "Recall", "F1-Score"],
    "Score": [precision, recall, f1]
})

print("\nMetrics Comparison Table:")
print(results.round(4))

# Bar chart
plt.figure(figsize=(8, 5))

bars = plt.bar(
    results["Metric"],
    results["Score"],
    color=["skyblue", "orange", "lightgreen"]
)

plt.title("Customer Purchase Prediction Metrics")
plt.xlabel("Classification Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)

# Display values above bars
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.02,
        str(round(height, 4)),
        ha="center"
    )

plt.tight_layout()

# Conclusion
print("\nConclusion:")
print("Precision measures correct purchase predictions.")
print("Recall measures how many actual purchasing customers are identified.")
print("F1-Score provides a balance between precision and recall.")
print("F1-Score is useful when both types of prediction errors matter.")

plt.show()