import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score,
    f1_score, roc_auc_score, average_precision_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# CONSTANTS
FILE_NAME = "PRSA_Data_Changping_20130301-20170228.csv"
PM25_THRESHOLD = 15.0
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
RANDOM_STATE = 42

RF_TREES = 100
LR_MAX_ITER = 1000

BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_BLOCK_SIZES = [12, 24, 48]

NUMERIC_WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
WEATHER_FEATURES = NUMERIC_WEATHER + ["wd"]

FEATURE_SETS = {
    "PM2.5 Only": ["PM2.5"],
    "Weather Only": WEATHER_FEATURES,
    "Combined": ["PM2.5"] + WEATHER_FEATURES
}

SELECTED_MODEL = "LR Combined"
BASELINE = "Persistence"


# Show Heading Helper Function
def show_heading(title):
    print("\n" + title.upper(), "-" * 100, sep="\n")


# Show Stats Helper Function
def show_stats(title, results):

    # Convert the model results into a table
    results_table = pd.DataFrame.from_dict(results, orient="index")
    results_table.index.name = "Model"

    # Print the model results
    show_heading(title)
    print(results_table.to_string(float_format=lambda value: f"{value:.4f}"))


# Safe Division Helper Function
def safe_divide(numerator, denominator):
    return numerator / denominator if denominator != 0 else 0.0


# Load Data Helper Function
def load_data():
    # Load the data
    data = pd.read_csv(FILE_NAME)

    # Create timestamps and sort the data chronologically
    data["timestamp"] = pd.to_datetime(data[["year", "month", "day", "hour"]])
    data = data.sort_values("timestamp").reset_index(drop=True)

    # Get the next observation's PM2.5 value and timestamp
    next_pm25 = data["PM2.5"].shift(-1)
    next_time = data["timestamp"].shift(-1)

    # Identify observations exactly one hour apart
    consecutive_hours = next_time - data["timestamp"] == pd.Timedelta(hours=1)

    # Remove observations with missing PM2.5 values
    valid_pm25 = data["PM2.5"].notna() & next_pm25.notna()
    valid_rows = consecutive_hours & valid_pm25

    data = data.loc[valid_rows].copy()

    # Create the next-hour classification labels
    # Class 1: PM2.5 above the threshold
    # Class 0: PM2.5 at or below the threshold
    data["target"] = (next_pm25.loc[valid_rows] > PM25_THRESHOLD).astype(int)

    return data


# Split Data Helper Function
def split_data(data):
    # Compute the training and validation split indices
    train_end = int(len(data) * TRAIN_RATIO)
    validation_end = int(len(data) * (TRAIN_RATIO + VALIDATION_RATIO))

    # Split the data chronologically
    train_data = data.iloc[:train_end].copy()
    validation_data = data.iloc[train_end:validation_end].copy()
    test_data = data.iloc[validation_end:].copy()

    data_splits = [
        ("Training", train_data),
        ("Validation", validation_data),
        ("Test", test_data)
    ]

    # Print the size and date range of each data split
    show_heading("Chronological Splits")

    for name, current_data in data_splits:
        start_time = current_data["timestamp"].min()
        end_time = current_data["timestamp"].max()

        print(f"{name}: {len(current_data)} rows | "
              f"{start_time} to {end_time}")

    return train_data, validation_data, test_data


# Fill Missing Weather Values Helper Function
def fill_missing_weather(train_data, validation_data, test_data):
    # Compute replacement values using only the training data
    # to prevent information leakage
    weather_medians = train_data[NUMERIC_WEATHER].median()
    wind_mode = train_data["wd"].mode().iloc[0]

    # Fill missing weather values in each data split
    for current_data in (train_data, validation_data, test_data):
        current_data[NUMERIC_WEATHER] = (
            current_data[NUMERIC_WEATHER].fillna(weather_medians)
        )

        current_data["wd"] = current_data["wd"].fillna(wind_mode)


# Create Preprocessor Helper Function
def create_preprocessor(feature_columns):
    # Standardize the PM2.5-only feature set
    if "wd" not in feature_columns:
        return StandardScaler()

    # Identify the numerical features
    numeric_features = [
        feature for feature in feature_columns if feature != "wd"
    ]

    # Standardize numerical features and encode wind direction
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        ("wind", OneHotEncoder(handle_unknown="ignore"), ["wd"])
    ])

    return preprocessor


# Create Model Helper Function
def create_model(model_factory, params, feature_columns):
    # Create the classification model
    current_model = model_factory(**params)

    # Combine preprocessing and classification
    preprocessor = create_preprocessor(feature_columns)

    return make_pipeline(preprocessor, current_model)


# Train Models Helper Function
def train_models(train_data, classification_models):
    trained_models = {}

    # Get the training labels
    y_train = train_data["target"]

    # Train each classification model with each feature set
    for title, model_factory, params in classification_models:
        for feature_name, feature_columns in FEATURE_SETS.items():

            model_name = f"{title} {feature_name}"

            # Get the training features
            X_train = train_data[feature_columns]

            # Create the current model
            current_model = create_model(
                model_factory, params, feature_columns
            )

            # Fit the training data
            current_model.fit(X_train, y_train)

            # Store the trained model and its features
            trained_models[model_name] = (current_model, feature_columns)

    return trained_models


# Get Predictions Helper Function
def get_predictions(trained_models, current_data):
    # Predict the next-hour category using the current PM2.5 category
    # as the persistence baseline
    y_persistence = (
        current_data["PM2.5"] > PM25_THRESHOLD
    ).astype(int).to_numpy()

    results = {
        BASELINE: (y_persistence, y_persistence)
    }

    # Compute predictions and positive class probabilities
    # for each trained model
    for model_name, (current_model, feature_columns) in trained_models.items():

        X_test = current_data[feature_columns]

        y_predicted = current_model.predict(X_test)
        y_scores = current_model.predict_proba(X_test)[:, 1]

        results[model_name] = (y_predicted, y_scores)

    return results


# Compute Confusion Matrix Counts Helper Function
def get_confusion_counts(y_actual, y_predicted):
    # Handle cases with no eligible observations
    if len(y_actual) == 0:
        return 0, 0, 0, 0

    # Compute the confusion matrix
    confusion_matrix_result = confusion_matrix(
        y_actual, y_predicted, labels=[0, 1]
    )

    # Return true negatives, false positives,
    # false negatives, and true positives
    return confusion_matrix_result.ravel()


# Compute Classification Metrics Helper Function
def calculate_metrics(y_actual, y_predicted, y_scores):
    # Compute the confusion matrix counts
    tn, fp, fn, tp = get_confusion_counts(y_actual, y_predicted)

    # Compute the classification metrics
    accuracy_result = accuracy_score(y_actual, y_predicted)
    precision_result = precision_score(y_actual, y_predicted, zero_division=0)
    f1_result = f1_score(y_actual, y_predicted, zero_division=0)

    roc_auc_result = roc_auc_score(y_actual, y_scores)
    average_precision_result = average_precision_score(y_actual, y_scores)

    # Compute the recall for each class
    class_0_recall = safe_divide(tn, tn + fp)
    class_1_recall = safe_divide(tp, tp + fn)

    return {
        "Accuracy": accuracy_result,
        "Precision": precision_result,
        "F1": f1_result,
        "ROC-AUC": roc_auc_result,
        "Average Precision": average_precision_result,
        "Class 0 Recall": class_0_recall,
        "Class 1 Recall": class_1_recall
    }


# Compute Upward Crossings Helper Function
def calculate_crossings(current_pm25, y_actual, y_predicted):
    # Identify observations where the current PM2.5
    # is at or below the threshold
    eligible_samples = current_pm25 <= PM25_THRESHOLD

    # Get the actual and predicted labels for eligible observations
    actual_crossings = y_actual[eligible_samples]
    predicted_crossings = y_predicted[eligible_samples]

    # Compute the confusion matrix counts for upward crossings
    tn, fp, fn, tp = map(
        int, get_confusion_counts(actual_crossings, predicted_crossings)
    )

    # Compute the number of actual and predicted crossings
    total_crossings = tp + fn
    total_predicted = tp + fp

    # Compute the upward-crossing metrics
    crossing_recall = safe_divide(tp, total_crossings)
    crossing_precision = safe_divide(tp, total_predicted)
    false_alert_rate = safe_divide(fp, tn + fp)

    return {
        "Actual": total_crossings,
        "Detected": tp,
        "Missed": fn,
        "False Alerts": fp,
        "Crossing Recall": crossing_recall,
        "Crossing Precision": crossing_precision,
        "False-Alert Rate": false_alert_rate
    }


# Compute F1 Difference Helper Function
def calculate_f1_difference(y_actual, y_model, y_persistence):
    # Compute the F1 score for each model
    model_f1 = f1_score(y_actual, y_model, zero_division=0)
    persistence_f1 = f1_score(y_actual, y_persistence, zero_division=0)

    return model_f1 - persistence_f1


# Bootstrap F1 Difference Helper Function
def bootstrap_f1_difference(y_actual, y_model, y_persistence, block_size):
    # Initialize the random number generator
    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = len(y_actual)
    differences = np.empty(BOOTSTRAP_REPETITIONS)

    # Compute the number of blocks needed for each resample
    number_of_blocks = int(np.ceil(sample_size / block_size))

    # Generate paired circular moving-block bootstrap samples
    for repetition in range(BOOTSTRAP_REPETITIONS):

        # Randomly select the starting position of each block
        start_indices = rng.integers(
            0, sample_size, size=number_of_blocks
        )

        # Generate circular blocks that wrap around the end of the data
        sampled_indices = (
            (start_indices[:, None] + np.arange(block_size)) % sample_size
        ).ravel()[:sample_size]

        # Use the same sampled observations for both models
        sampled_actual = y_actual[sampled_indices]
        sampled_model = y_model[sampled_indices]
        sampled_persistence = y_persistence[sampled_indices]

        # Compute the F1 difference for the current resample
        differences[repetition] = calculate_f1_difference(
            sampled_actual, sampled_model, sampled_persistence
        )

    # Compute the 95% bootstrap confidence interval
    lower, upper = np.percentile(differences, [2.5, 97.5])

    return lower, upper


# Show Bootstrap Results Helper Function
def show_bootstrap_results(title, y_actual, results):
    # Get the predictions for the selected model and persistence
    y_model, _ = results[SELECTED_MODEL]
    y_persistence, _ = results[BASELINE]

    # Compute the observed F1 difference
    observed_difference = calculate_f1_difference(
        y_actual, y_model, y_persistence
    )

    # Print the observed F1 difference
    show_heading(title + " F1 Uncertainty")

    print(f"Observed F1 difference ({SELECTED_MODEL} - {BASELINE}): "
          f"{observed_difference:+.6f}")

    # Compute the bootstrap confidence interval for each block size
    for block_size in BOOTSTRAP_BLOCK_SIZES:
        lower, upper = bootstrap_f1_difference(
            y_actual, y_model, y_persistence, block_size
        )

        includes_zero = (lower <= 0 <= upper)

        # Print the confidence interval results
        print(f"Block {block_size}: "
              f"95% CI [{lower:+.6f}, {upper:+.6f}] | "
              f"Includes zero: {includes_zero}")


# Evaluate Models Helper Function
def evaluate_models(title, trained_models, current_data):
    # Get the actual labels and current PM2.5 values
    y_actual = current_data["target"].to_numpy()
    current_pm25 = current_data["PM2.5"].to_numpy()

    # Get predictions for the trained models and persistence
    results = get_predictions(trained_models, current_data)

    classification_results = {}
    crossing_results = {}

    # Compute the classification and upward-crossing metrics
    # for each model
    for model_name, (y_predicted, y_scores) in results.items():

        classification_results[model_name] = calculate_metrics(
            y_actual, y_predicted, y_scores
        )

        crossing_results[model_name] = calculate_crossings(
            current_pm25, y_actual, y_predicted
        )

    # Print the classification results
    classification_columns = [
        "Accuracy", "F1", "ROC-AUC",
        "Class 0 Recall", "Class 1 Recall"
    ]

    classification_summary = {
        model_name: {
            column: metrics[column]
            for column in classification_columns
        }
        for model_name, metrics in classification_results.items()
    }

    show_stats(title + " Classification Metrics", classification_summary)

    # Print the upward-crossing results
    crossing_columns = [
        "Actual", "Detected", "False Alerts", "False-Alert Rate"
    ]

    crossing_summary = {
        model_name: {
            column: metrics[column]
            for column in crossing_columns
        }
        for model_name, metrics in crossing_results.items()
    }

    show_stats(title + " Upward Crossings", crossing_summary)

    # Compare the selected model and persistence using bootstrap intervals
    if title == "Final Test":
        show_bootstrap_results(title, y_actual, results)


# Load the data
data = load_data()

# Split the data chronologically into training, validation, and test sets
train_data, validation_data, test_data = split_data(data)

# Fill missing weather values using training data statistics
fill_missing_weather(train_data, validation_data, test_data)


classification_models = [
    # Logistic Regression using the three feature sets
    [
        "LR", LogisticRegression,
        {"max_iter": LR_MAX_ITER}
    ],

    # Random Forest using the three feature sets
    # Use random_state=42 for reproducibility across experiments
    [
        "RF", RandomForestClassifier,
        {
            "n_estimators": RF_TREES,
            "random_state": RANDOM_STATE
        }
    ]
]


# Train the six classification model configurations
trained_models = train_models(train_data, classification_models)

# Evaluate all six models and persistence using the validation data
evaluate_models("Validation", trained_models, validation_data)

# Select the combined Logistic Regression model for the final test
selected_models = {
    SELECTED_MODEL: trained_models[SELECTED_MODEL]
}

# Evaluate the selected model against persistence using the final test data
evaluate_models("Final Test", selected_models, test_data)