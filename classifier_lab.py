# ML Classification Lab
# Choose one dataset, then compare Logistic Regression and Gaussian Naive Bayes.

# Step 1: Import libraries and choose a dataset
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

# Each dataset has: display name, CSV file, target column, columns to remove
datasets = [
    ("Student Classification", "data/student_classification_dataset_500.csv", "Final_Result", ["Student_ID"]),
    ("Bank Marketing", "data/bank.csv", "deposit", []),
    ("Banknote Authentication", "data/banknote_authentication.csv", "class", []),
    ("Breast Cancer", "data/cancer_data.csv", "diagnosis", ["id", "Unnamed: 32"]),
    ("Diabetes", "data/diabetes.csv", "Outcome", []),
    ("Glass Identification", "data/glass_identification.csv", "Type_of_glass", []),
    ("Online Shopper Behavior", "data/online_shopper_behavior.csv", "Status", []),
    ("Raisin", "data/raisin.csv", "Class", []),
    ("Seeds", "data/seeds.csv", "Class", []),
    ("Wine", "data/wine.csv", "class", []),
]

# Run all datasets with: python classifier_lab.py --all
# Choose directly with:   python classifier_lab.py 1
if "--all" in sys.argv:
    choices = list(range(1, 11))
elif len(sys.argv) > 1 and sys.argv[1].isdigit():
    choices = [int(sys.argv[1])]
else:
    print("\nML Classification Lab")
    print("Choose a dataset:\n")
    for number, dataset in enumerate(datasets, start=1):
        print(number, "-", dataset[0])

    choice = int(input("\nEnter dataset number: "))
    choices = [choice]

for choice in choices:
    dataset_name, file_name, target_column, columns_to_remove = datasets[choice - 1]

    print("\n" + "=" * 60)
    print(dataset_name)
    print("=" * 60)

    # Step 2: Load and explore the dataset
    df = pd.read_csv(file_name)
    print(df.head())
    df.info()

    # Remove ID columns and completely empty columns
    df = df.drop(columns=[column for column in columns_to_remove if column in df.columns])
    df = df.dropna(axis=1, how="all")

    # Step 3: Separate x (features) and y (label)
    x = df.drop(columns=[target_column])
    y = df[target_column]

    # Fill missing values: median for numbers, most frequent value for text
    for column in x.columns:
        if not pd.api.types.is_numeric_dtype(x[column]):
            x[column] = x[column].fillna(x[column].mode()[0])
        else:
            x[column] = x[column].fillna(x[column].median())

    # Convert text features to numbers, like in the lecture sheets
    x = pd.get_dummies(x, drop_first=True)

    # Convert text labels to numbers if needed
    if not pd.api.types.is_numeric_dtype(y):
        y = pd.factorize(y, sort=True)[0]

    print("x shape:", x.shape)
    print("y shape:", y.shape)

    # Step 4: Split the data into training and testing sets (80% / 20%)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=45
    )
    print("Training set:", x_train.shape)
    print("Testing set:", x_test.shape)

    # Step 5: Train the two models
    logistic_model = LogisticRegression(max_iter=1000)
    logistic_model.fit(x_train, y_train)

    naive_bayes_model = GaussianNB()
    naive_bayes_model.fit(x_train, y_train)

    # Step 6: Predict labels for x_test
    logistic_predictions = logistic_model.predict(x_test)
    naive_bayes_predictions = naive_bayes_model.predict(x_test)

    # Step 7: Evaluate and compare the two models
    print("\nLogistic Regression")
    print("Accuracy:", accuracy_score(y_test, logistic_predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, logistic_predictions))
    print(classification_report(y_test, logistic_predictions, zero_division=0))

    print("\nGaussian Naive Bayes")
    print("Accuracy:", accuracy_score(y_test, naive_bayes_predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, naive_bayes_predictions))
    print(classification_report(y_test, naive_bayes_predictions, zero_division=0))
