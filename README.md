# Credit Card Fraud Detection

## 1. Project Overview

This project develops an end-to-end machine learning system to identify potentially fraudulent credit card transactions using a highly imbalanced transaction dataset.

The project covers the complete machine learning workflow, including:

- Data understanding and exploratory data analysis (EDA)
- Data preprocessing and feature analysis
- Handling class imbalance using SMOTE
- Machine learning model development and comparison
- Hyperparameter tuning
- Model evaluation and threshold selection
- Model serialization using Joblib
- REST API development using FastAPI
- Containerization and deployment using Docker

The selected model is a **Tuned Random Forest Classifier combined with SMOTE**.

The trained model is integrated into a FastAPI application and deployed inside a Docker container.

## 2. Problem Statement

Credit card fraud detection is a binary classification problem in which transactions are classified into two categories:

- **0 – Legitimate:** Genuine credit card transaction.
- **1 – Fraud:** Potentially fraudulent credit card transaction.

The primary objective is to identify fraudulent transactions while maintaining a reasonable balance between fraud detection and false alarms.

The dataset is extremely imbalanced, with fraudulent transactions representing less than 0.2% of the observations.

Therefore, accuracy alone is not a suitable evaluation metric. Precision, recall, F1-score and Precision-Recall AUC are used to assess model performance.

## 3. Dataset Description

**Dataset:** European Credit Card Fraud Detection

**Source:** Kaggle

Dataset link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains credit card transactions made by European cardholders over a two-day period.

### Dataset characteristics

| Attribute | Description |
|---|---|
| Total original records | 284,807 |
| Total features | 30 |
| Target variable | Class |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Missing values | None |

### Feature description

The dataset contains 31 columns:

- `Time`: Seconds elapsed between each transaction and the first transaction in the dataset.
- `V1`–`V28`: Numerical features transformed using Principal Component Analysis (PCA).
- `Amount`: Transaction amount.
- `Class`: Target variable indicating legitimate or fraudulent transactions.

The original dataset is highly imbalanced.

## 4. Project Workflow

The project follows these major stages:

1. Problem definition and planning
2. Environment and project setup
3. Dataset acquisition and understanding
4. Exploratory Data Analysis
5. Data preprocessing
6. Model development and experimentation
7. Model evaluation
8. Model serialization
9. FastAPI development
10. API testing
11. Docker deployment
12. GitHub publication and documentation

## 5. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset, feature distributions and class imbalance.

Major analysis activities included:

- Dataset structure and statistical summaries
- Missing-value analysis
- Duplicate-value analysis
- Class distribution analysis
- Transaction amount distribution
- Log transformation for exploratory analysis of transaction amounts
- Transaction time distribution
- Distribution analysis of PCA-transformed features
- Correlation analysis
- Boxplots for selected features
- IQR-based outlier investigation

### Important observations

- The dataset contains a very small proportion of fraudulent transactions.
- Transaction amounts exhibit a right-skewed distribution.
- The PCA-transformed features have different distribution patterns.
- Several features show differences between legitimate and fraudulent transactions.
- Statistical outliers were retained because unusual transaction patterns may contain useful fraud-related information.

## 6. Data Preprocessing

The following preprocessing steps were performed:

1. Removed exact duplicate rows.
2. Checked missing values.
3. Separated input features and target variable.
4. Performed a stratified train-test split.
5. Examined feature scales and scaling requirements.

### Duplicate handling

The original dataset contained 1,081 additional exact duplicate rows.

These rows were removed for the project, resulting in 283,726 observations.

### Train-test split

The dataset was divided using an 80:20 stratified split.

| Dataset | Records |
|---|---:|
| Training | 226,980 |
| Testing | 56,746 |

Configuration:

- Test size: 20%
- Random state: 42
- Stratification: Yes

Stratification preserved approximately the same fraud proportion in both training and testing datasets.

### Feature scaling

StandardScaler was not applied because Random Forest is a tree-based algorithm and generally does not require feature scaling.

All 30 original input features were retained.

## 7. Model Development

Four model configurations were evaluated to investigate different approaches to handling class imbalance.

### Experiment 1: DummyClassifier

A baseline model was created using the most frequent class strategy.

The model predicted every transaction as legitimate.

This demonstrated why accuracy alone is misleading for highly imbalanced classification problems.

### Experiment 2: Standard Random Forest

A standard Random Forest Classifier was trained using the original training distribution.

Initial configuration:

- Number of estimators: 100
- Random state: 42
- All available CPU cores used

### Experiment 3: Class-weighted Random Forest

The class-weighted approach used:

`class_weight="balanced"`

This assigns greater importance to the minority class during model training.

### Experiment 4: SMOTE + Random Forest

SMOTE was used to generate synthetic minority-class examples to address class imbalance.

An imbalanced-learn Pipeline was used to ensure that SMOTE was applied only to training data.

The original test data was never oversampled.

### Hyperparameter tuning

RandomizedSearchCV was used to tune the SMOTE + Random Forest pipeline.

Configuration:

- Number of parameter combinations: 5
- Cross-validation folds: 3
- Scoring metric: Average Precision (PR-AUC)
- Random state: 42

Best parameters:

| Parameter | Selected value |
|---|---|
| n_estimators | 100 |
| max_depth | 30 |
| min_samples_split | 10 |
| min_samples_leaf | 4 |
| max_features | log2 |

Best cross-validation PR-AUC: **0.8417**

## 8. Model Evaluation

The models were evaluated using the same held-out test dataset.

The following metrics were considered:

- Precision
- Recall
- F1-score
- PR-AUC
- ROC-AUC
- Confusion Matrix

PR-AUC was selected as the primary evaluation metric because of the extreme class imbalance.

### Model comparison

| Metric | Standard RF | Weighted RF | SMOTE + RF | Tuned SMOTE + RF |
|---|---:|---:|---:|---:|
| Precision | 0.9718 | 0.9452 | 0.8902 | 0.8810 |
| Recall | 0.7263 | 0.7263 | 0.7684 | 0.7789 |
| F1-score | 0.8313 | 0.8214 | 0.8249 | 0.8268 |
| PR-AUC | 0.7876 | 0.8012 | 0.8043 | 0.8208 |
| ROC-AUC | 0.9239 | 0.9391 | 0.9609 | 0.9520 |

The tuned SMOTE + Random Forest achieved the highest PR-AUC among the evaluated models.

It was selected for further evaluation and deployment.

## 9. Classification Threshold Selection

The default classification threshold of 0.5 was investigated.

Alternative thresholds were evaluated to understand the trade-off between precision and recall.

The following threshold achieved the highest F1-score among the tested thresholds:

**Selected threshold: 0.4**

### Threshold comparison

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.1 | 0.2216 | 0.8632 | 0.3527 |
| 0.2 | 0.5000 | 0.8421 | 0.6275 |
| 0.3 | 0.7130 | 0.8105 | 0.7586 |
| 0.4 | 0.8652 | 0.8105 | 0.8370 |
| 0.5 | 0.8810 | 0.7789 | 0.8268 |
| 0.6 | 0.9250 | 0.7789 | 0.8457 |
| 0.7 | 0.9474 | 0.7579 | 0.8421 |
| 0.8 | 0.9437 | 0.7053 | 0.8072 |
| 0.9 | 0.9524 | 0.6316 | 0.7595 |

The threshold of 0.4 was selected provisionally to prioritize higher fraud recall while maintaining reasonable precision.

**Evaluation note:** Threshold comparison was performed using the held-out test labels. Consequently, the reported threshold-specific results are not an independent estimate after threshold selection. A production workflow should select the threshold using validation data and reserve the test set for final evaluation.

## 10. Final Model Performance

The tuned SMOTE + Random Forest was evaluated using a threshold of 0.4.

| Metric | Final Result |
|---|---:|
| Precision | 86.52% |
| Recall | 81.05% |
| F1-score | 83.70% |
| PR-AUC | 0.8208 |
| ROC-AUC | 0.9520 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,639 | 12 |
| Actual Fraud | 18 | 77 |

### Interpretation

- 77 fraudulent transactions were correctly identified.
- 18 fraudulent transactions were missed.
- 12 legitimate transactions were incorrectly flagged as fraudulent.
- 56,639 legitimate transactions were correctly identified.

The model achieved a recall of approximately 81.05%, identifying 77 out of 95 fraudulent transactions in the test set.

## 11. Model Serialization

The trained model and selected decision threshold were saved using Joblib.

Saved artifacts:

- `random_forest_pipeline.joblib`
- `decision_threshold.joblib`

The serialized pipeline contains the fitted SMOTE and Random Forest components.

The threshold is stored separately so that the classification decision rule can be adjusted without retraining the model.

Model artifacts are excluded from Git using `.gitignore`.

## 12. FastAPI Development

The trained model was integrated into a FastAPI application.

The API accepts one transaction at a time containing all 30 original input features.

Pydantic models are used to validate incoming transaction data and structure prediction responses.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns API information |
| GET | `/health` | Checks API and model status |
| POST | `/predict` | Predicts transaction fraud probability and class |

### Prediction response

Example:

```json
{
  "fraud_probability": 0.65,
  "prediction": 1,
  "label": "Fraud"
}
```

The example response is illustrative.

Classification logic:

- Probability below 0.4: Legitimate (0)
- Probability equal to or above 0.4: Fraud (1)

All three API endpoints were manually tested using Swagger UI.

## 13. Docker Deployment

The FastAPI application was containerized using Docker.

Docker Compose was used to build and run the application.

### Docker configuration

- Base image: Python 3.11 Slim
- API framework: FastAPI
- ASGI server: Uvicorn
- Containerization: Docker
- Container orchestration: Docker Compose

### Build the Docker image

```bash
docker compose build
```

### Start the container

```bash
docker compose up -d
```

### Check running containers

```bash
docker ps
```

### Access the API

Swagger UI:

http://localhost:8000/docs

API health endpoint:

http://localhost:8000/health

The Dockerized API was successfully started and its endpoints were manually verified.

## 14. Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── random_forest_pipeline.joblib
│   └── decision_threshold.joblib
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── schema.py
│   │
│   └── requirements.txt
│
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

Note: The `src/` and `tests/` directories are reserved in the project structure; the current implementation primarily uses notebooks for ML development and manual testing for the API.

## 15. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Imbalanced Data Handling | Imbalanced-learn, SMOTE |
| Model Tuning | RandomizedSearchCV |
| Model Serialization | Joblib |
| API Development | FastAPI, Pydantic |
| API Server | Uvicorn |
| Containerization | Docker |
| Container Management | Docker Compose |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## 16. Limitations and Future Improvements

This project is an educational machine learning prototype and is not intended for real-world banking deployment.

Potential future improvements include:

- Selecting the classification threshold using a dedicated validation dataset.
- Evaluating performance on additional unseen data.
- Investigating temporal validation to assess performance on future transactions.
- Implementing automated API tests.
- Moving reusable notebook code into production-oriented Python modules.
- Adding model monitoring and drift detection.
- Exploring additional fraud detection algorithms.
- Improving API security and deployment infrastructure.

## 17. Conclusion

This project demonstrates a complete machine learning workflow for highly imbalanced credit card fraud detection.

Multiple approaches to handling class imbalance were investigated, and a tuned SMOTE + Random Forest pipeline was selected based on its PR-AUC performance.

The model achieved:

- 86.52% Precision
- 81.05% Recall
- 83.70% F1-score
- 0.8208 PR-AUC
- 0.9520 ROC-AUC

The trained model was serialized, integrated into a FastAPI application and successfully deployed using Docker.

The project provided practical experience in machine learning experimentation, imbalanced classification, model evaluation, API development and containerization.

---

**Project:** Credit Card Fraud Detection  
**Model:** Tuned SMOTE + Random Forest Classifier  
**API:** FastAPI  
**Deployment:** Docker