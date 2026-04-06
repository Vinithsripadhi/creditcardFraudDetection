Credit Card Fraud Detection Project

Overview

This project demonstrates a machine learning pipeline for detecting fraudulent credit card transactions. It covers data preprocessing, handling class imbalance, model building, and evaluation using Logistic Regression and XGBoost.

Frameworks & Libraries Used

Pandas: Data manipulation and analysis

NumPy: Numerical computations

Seaborn & Matplotlib: Data visualization

Scikit-learn: Preprocessing, model building, evaluation

Imbalanced-learn (SMOTE): Handling class imbalance

XGBoost: Gradient boosting classifier for fraud detection

Project Workflow

1. Data Preparation & Exploration

                 Synthetic dataset created with features (Time, V1–V10, Amount) and target (Class).

                  Fraud class imbalance simulated (5% fraud cases).

                  Visualized fraud vs non-fraud distribution using Seaborn.

2. Preprocessing

                  Split dataset into training and testing sets (70/30 split).

                     Standardized features using StandardScaler.

                     Applied SMOTE to oversample minority class (fraud) and balance dataset.

3. Model Building

Logistic Regression:
 
                    Trained on resampled dataset.
 
                    Evaluated with classification report and ROC-AUC.

XGBoost Classifier:

          Used scale_pos_weight to handle imbalance.

          Evaluated with classification report and ROC-AUC.

4. Model Evaluation

               Confusion Matrix: Visualized fraud detection performance.

               ROC Curve Comparison: Compared Logistic Regression vs XGBoost.

Metrics:

                Precision, Recall, F1-score for fraud detection.

                ROC-AUC for overall model performance.

Key Results

           Logistic Regression provided a baseline model.

           XGBoost achieved better performance in detecting fraud cases.

           ROC Curve comparison highlighted XGBoost’s superior ability to distinguish fraud vs non-fraud.



Project Title:    Credit Card Fraud Detection System

Description:

                Built an end-to-end fraud detection pipeline using Python.

                Applied SMOTE to handle class imbalance.

                Implemented Logistic Regression and XGBoost models.

                Evaluated models using classification report, confusion matrix, and ROC-AUC.

                  Visualized fraud distribution and ROC curve comparison.

Skills Demonstrated:

                     Data preprocessing & feature scaling

                     Handling imbalanced datasets

                     Machine learning model development

                     Model evaluation & visualization

Libraries: Pandas, NumPy, Scikit-learn, Imbalanced-learn, XGBoost, Seaborn, Matplotlib

           How to Present in Resume

            Place under Projects or Technical Experience.

Example:

           Credit Card Fraud Detection SystemDeveloped a machine learning pipeline to detect fraudulent transactions.

           Preprocessed data and handled class imbalance using SMOTE.

           Built and compared Logistic Regression and XGBoost models.

            Achieved improved fraud detection with ROC-AUC evaluation.

Tools: Python, Pandas, Scikit-learn, XGBoost, Seaborn.

Conclusion

            This project demonstrates practical application of machine learning for fraud detection, showcasing skills in data preprocessing, handling                     imbalanced datasets, and evaluating models. It is a strong addition to a resume for IT/Data Analyst or ML roles.
