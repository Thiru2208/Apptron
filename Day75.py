import pandas as pd
from sklearn.metrics import recall_score

print("CUSTOMER CHURN RECALL ANALYZER")

# Create customer churn dataset
# 1 = Customer left
# 0 = Customer stayed

actual = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1,
          0, 1, 0, 1, 0, 0, 1, 1, 0, 1]

predicted = [1, 0, 1, 0, 0, 1, 1, 0, 1, 1,
             0, 1, 0, 1, 0, 0, 1, 0, 0, 1]

df = pd.DataFrame({
    "Actual_Churn": actual,
    "Predicted_Churn": predicted
})

print("\nCustomer Churn Dataset:")
print(df)

# Calculate True Positive and False Negative
tp = 0
fn = 0

for i in range(len(actual)):
    if actual[i] == 1 and predicted[i] == 1:
        tp += 1
    elif actual[i] == 1 and predicted[i] == 0:
        fn += 1

print("\nTrue Positive:", tp)
print("False Negative:", fn)

# Calculate recall manually
manual_recall = tp / (tp + fn)

print("\nManual Recall:", round(manual_recall, 4))

# Calculate recall using sklearn
sklearn_recall = recall_score(actual, predicted)

print("Scikit-learn Recall:", round(sklearn_recall, 4))

# Compare both results
if manual_recall == sklearn_recall:
    print("\nBoth recall results are equal.")
else:
    print("\nRecall results are different.")

# Display recall percentage
print("\nRecall Percentage:", round(manual_recall * 100, 2), "%")

# Result explanation
total_left = tp + fn

print("\nResult Explanation:")
print("Total customers who actually left:", total_left)
print("Correctly identified customers:", tp)
print("Missed customers:", fn)

print("\nThe model correctly identified",
      round(manual_recall * 100, 2),
      "% of customers who actually left.")

print("\nImportance of False Negatives:")
print("False negatives are customers who actually leave")
print("but are predicted to stay.")
print("Missing these customers reduces the company's")
print("opportunity to retain them.")