# Basic Information

**Code purpose:** Model training, validation, and reproducibility of experimental results for the paper

**Paper title:** Prediction Model for Knee Osteoarthritis KL Grading Integrating Feature Attention and Clinical Feature Enhancement


# Data Source

The dataset used in this study is an anonymized clinical database of knee osteoarthritis (KOA) in Microsoft Excel format (.xlsx). It includes 21 to 23 features covering demographics, anthropometric measurements, medical history, and physiological indicators. The last column stores binary KL grading labels (original grades 2 and 3, which are remapped to 0 and 1 for binary classification).


# Runtime Environment

**Programming language:** Python 3.8 or higher

**Required libraries:** torch, pandas, numpy, scikit-learn, matplotlib, openpyxl, collections


# Code Functions

## Data loading and preprocessing

Read KOA clinical data from Excel files, convert column names to string type, and impute missing values with 0 if detected.


## Label remapping

Convert original KL grade labels (2, 3) to binary labels (0, 1) for standard binary classification training.


## Feature standardization

Normalize input features using StandardScaler to stabilize neural network training.


## Stratified 5-fold cross-validation

Split the dataset with StratifiedKFold to preserve class distribution across folds and ensure reliable evaluation.


## Model definition

Construct a Transformer encoder-based classification model with an input embedding layer, multi-head self-attention, feedforward network, and sigmoid output layer for binary prediction.


## Class imbalance handling

Apply weighted BCEWithLogitsLoss with dynamically calculated positive weights to mitigate bias caused by imbalanced KOA samples.


## Model training

Train the Transformer model with the Adam optimizer and track training loss, AUC, and accuracy per epoch.


## Comprehensive evaluation

Calculate and record AUC, accuracy, recall, F1-score, RMSE, specificity, confusion matrix, and classification report for each fold.


## Result aggregation

Compute the mean and standard deviation of all metrics across 5 folds, and output the average confusion matrix and classification report.


## Visualization style

Use the ggplot style for clear, consistent plotting.


# Usage Instructions

Prepare the KOA clinical dataset in Excel format, with all columns except the last as predictive features and the last column as the KL grade label.

Modify the file_path variable in the code to the local path of your Excel dataset.

Set up a compatible Python environment and install all required dependencies.

Run the Python script directly. The code will automatically perform data preprocessing, 5-fold cross-validation, model training, and evaluation.

The program outputs fold-wise performance, confusion matrices, classification reports, and summary metrics in mean ± standard deviation format, which can be used to reproduce the experimental results reported in the paper.
