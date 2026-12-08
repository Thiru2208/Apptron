
import pandas as pd
from sklearn.metrics import precision_score

print("SPAM DETECTION PRECISION ANALYZER")

# Create actual and predicted email labels
# 1 = Spam, 0 = Not Spam

actual = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1,
          0, 1, 0, 1, 0, 0, 1, 1, 0, 1]

predicted = [1, 0, 1, 0, 0, 1, 1, 0, 1, 1,
             0, 1, 0, 1, 1, 0, 1, 0, 0, 1]

# Create dataframe
df = pd.DataFrame({
    "Actual_Label": actual,
    "Predicted_Label": predicted
})

print("\nEmail Dataset:")
print(df)

# Calculate True Positive and False Positive
TP = 0
FP = 0

for i in range(len(actual)):
    if actual[i] == 1 and predicted[i] == 1:
        TP += 1

    elif actual[i] == 0 and predicted[i] == 1:
        FP += 1

print("\nTrue Positive:", TP)
print("False Positive:", FP)

# Manual precision calculation
if TP + FP != 0:
    manual_precision = TP / (TP + FP)
else:
    manual_precision = 0

print("\nManual Precision:", round(manual_precision, 4))

# Calculate precision using sklearn
sklearn_precision = precision_score(
    actual, predicted, zero_division=0
)

print("Sklearn Precision:", round(sklearn_precision, 4))

# Compare both results
if manual_precision == sklearn_precision:
    print("\nBoth precision results are equal.")
else:
    print("\nPrecision results are different.")

# Display precision percentage
percentage = manual_precision * 100

print("\nPrecision Percentage:", round(percentage, 2), "%")

# Result explanation
print("\nResult Explanation:")
print(f"{percentage:.2f}% of emails predicted as spam are actually spam.")
print("False positives represent normal emails incorrectly predicted as spam.")
