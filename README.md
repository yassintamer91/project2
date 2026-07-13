# Iris Classification

This project contains a single Python script, [iris_classification.py](iris_classification.py), that trains and evaluates a K-Nearest Neighbors model on the built-in Iris dataset from scikit-learn.

## What it does

The script:

1. Loads the Iris dataset into a pandas DataFrame.
2. Prints basic dataset information, sample rows, class balance, and summary statistics.
3. Scales the features with `StandardScaler`.
4. Splits the data into train and test sets.
5. Searches for the best `k` value for KNN from 1 to 20.
6. Trains the final KNN model.
7. Evaluates the model with accuracy, weighted F1 score, and a classification report.
8. Saves two plots:
   - `k_tuning_curve.png`
   - `confusion_matrix.png`

## Requirements

Install the required Python packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Run

Run the script from the project folder:

```bash
python iris_classification.py
```

## Output

When the script finishes, it prints the model metrics in the terminal and writes the generated charts to the same folder as the script.

## Notes

The Iris dataset is included with scikit-learn, so no external data download is needed.