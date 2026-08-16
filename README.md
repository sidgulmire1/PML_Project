# 🌾 Farmer Crop Loss Early Warning System

A machine-learning based web application that classifies potential agricultural crop-loss risk into **Low, Medium, and High Risk** categories using historical agricultural data.

The project goes beyond model training by connecting the complete ML workflow to an interactive Flask application:

**Agricultural Data → Feature Engineering → Preprocessing → Random Forest → Risk Probabilities → Web Application**

---

## 🎯 Project Objective

Agricultural datasets contain multiple interacting factors such as crop type, cultivated area, production, rainfall, fertilizer usage, pesticide usage, season, and geographical location.

This project explores whether these historical patterns can be used to classify an agricultural scenario into a potential crop-loss risk category.

> **Important:** The target classes are derived from historical yield patterns in the dataset. The system should therefore be interpreted as a **risk-classification prototype**, not as a causal model or a guaranteed prediction of real-world crop failure.

---

## 🖥️ Application

The project includes an interactive web interface where users can enter agricultural conditions and receive a risk assessment.

### Workflow

```text
User Input
    ↓
Input Validation
    ↓
Feature Engineering
    ↓
Numerical + Categorical Preprocessing
    ↓
Random Forest Classifier
    ↓
Class Probabilities
    ↓
Risk Classification
```

The application also exposes an agricultural cluster generated using K-Means.

---

## 🧠 Machine Learning Pipeline

### 1. Exploratory Data Analysis

The dataset was investigated to understand:

- Missing values and duplicates
- Numerical distributions
- Relationships between agricultural variables
- Rainfall and yield patterns
- Correlations between major features
- Potential feature-engineering opportunities

---

### 2. Feature Engineering

Additional features were created from the raw agricultural variables, including:

- `Fertilizer_per_Area`
- `Pesticide_Per_Area`
- `Rainfall_Per_Production`
- `Rainfall_Log`

These features provide the model with derived relationships rather than relying only on the raw measurements.

---

### 3. Risk Label Construction

The classification target is derived from yield-based groups in the historical dataset:

```text
Lower-yield group   → HIGH_RISK
Middle-yield group  → MEDIUM_RISK
Higher-yield group  → LOW_RISK
```

This makes the project a supervised classification problem.

---

### 4. Preprocessing

The final model uses a Scikit-learn preprocessing pipeline.

**Numerical features**

```text
StandardScaler
```

**Categorical features**

```text
OneHotEncoder
```

These transformations are combined using:

```text
ColumnTransformer
```

This ensures the same preprocessing workflow can be reused during inference.

---

### 5. Random Forest Classification

The primary supervised learning model is:

```text
RandomForestClassifier
```

The model predicts:

```text
LOW_RISK
MEDIUM_RISK
HIGH_RISK
```

The application also retrieves the model's class probabilities rather than displaying only the final class label.

Example:

```text
LOW_RISK      72.4%
MEDIUM_RISK   18.1%
HIGH_RISK      9.5%
```

This provides visibility into the model's uncertainty.

---

## 📊 Model Evaluation

The final classifier achieved approximately:

| Metric | Score |
|---|---:|
| Accuracy | ~90.8% |
| Weighted F1 | ~0.91 |

Evaluation also included:

- Precision
- Recall
- F1-score per class
- Confusion matrix
- Cross-validation
- Feature importance analysis

### Why accuracy alone was not used

The confusion matrix and per-class metrics help identify which risk categories are more difficult for the model to distinguish.

This is particularly important for a multi-class classification problem where a single accuracy number can hide class-specific weaknesses.

---

## 🔬 Unsupervised Learning

The project also includes **K-Means clustering** to identify agricultural profiles based on numerical agricultural characteristics.

The cluster output is displayed in the web application alongside the risk prediction.

The cluster identifier itself does not imply an inherent meaning such as "good" or "bad". Its interpretation depends on analyzing the characteristics of the observations assigned to each cluster.

---

## 🌐 Web Application

The application is built using:

### Backend

- Python
- Flask
- Pandas
- NumPy
- Joblib
- Scikit-learn

### Frontend

- HTML
- CSS
- JavaScript

The prediction request is sent asynchronously using `fetch()`, allowing the result panel to update **without reloading the page or clearing the user's inputs**.

---

## 🏗️ Project Structure

```text
Farmer-Crop-Loss-Early-Warning-System/
│
├── app.py
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── models/
│   ├── crop_loss_pipeline.pkl
│   ├── kmeans_model.pkl
│   └── kmeans_scaler.pkl
│
├── notebooks/
│   └── crop_loss_analysis.ipynb
│
└── README.md
```

> Adjust the model/notebook paths above if your repository uses a different folder structure.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Farmer-Crop-Loss-Early-Warning-System
```

Create a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scriptsctivate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Start Flask:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

Enter an agricultural scenario and select:

**Analyze Crop Risk**

The application will return:

- Risk classification
- Class probabilities
- Agricultural cluster

---

## 🔄 Prediction Flow

The deployed inference pipeline follows the same feature-engineering logic used during training.

```text
Raw User Input
      ↓
Validation
      ↓
Feature Engineering
      ↓
Preprocessing Pipeline
      ↓
Random Forest
      ↓
Prediction + Probabilities
      ↓
K-Means Profile
      ↓
JSON Response
      ↓
Dynamic UI Update
```

One of the key engineering considerations in this project was maintaining consistency between **training-time feature engineering and inference-time feature engineering**.

A trained model can perform well during evaluation but produce unreliable application results if the feature transformations used during inference do not match those used during training.

---

## 📈 Example Use Case

A user enters an agricultural scenario:

```text
Crop:             Rice
Crop Year:        2024
Season:           Kharif
State:            Maharashtra
Area:             120 hectares
Production:       1000 tonnes
Annual Rainfall:  1000 mm
Fertilizer:       500 kg
Pesticide:        1000 kg
```

The application processes these values and returns a risk classification together with the predicted class probabilities.

The user can then modify the agricultural conditions and run another prediction without losing the previously entered values.

---

## 🧪 Technologies

```text
Python
Pandas
NumPy
Scikit-learn
Random Forest
K-Means
Flask
HTML
CSS
JavaScript
Jupyter Notebook
```

---

## 💡 Key Engineering Takeaways

This project reinforced several practical ML engineering concepts:

### Model ≠ ML System

Training a classifier is only one part of the problem.

A usable ML application also requires:

```text
Data
 ↓
Feature Engineering
 ↓
Preprocessing
 ↓
Model
 ↓
Inference
 ↓
API
 ↓
User Interface
```

### Consistent preprocessing matters

The transformations used during training must be reproduced correctly during inference.

### Probability output matters

Returning only:

```text
HIGH_RISK
```

hides uncertainty.

Returning class probabilities provides a more informative view of what the classifier is seeing.

### Model evaluation matters

Accuracy is useful, but precision, recall, F1-score and the confusion matrix provide a more complete picture of multi-class performance.

---

## 🚧 Limitations

This project is a portfolio/research prototype and has several limitations:

- The target risk categories are derived from historical yield patterns.
- The model learns correlations in the dataset and does not establish causation.
- Real-world agricultural risk depends on factors that may not be represented in the dataset.
- K-Means cluster labels require domain-level interpretation.
- The model should not be treated as a production agricultural decision-making system without further validation using real-world and geographically relevant data.

---

## 🔮 Future Improvements

Potential next steps include:

- Hyperparameter optimization
- Better class calibration
- Additional agricultural and weather features
- Time-series based modeling
- External weather/API integration
- SHAP-based model explanations
- Geographic visualization
- Model monitoring and drift detection
- Deployment using Docker
- Cloud deployment
- Automated retraining pipeline

---

## 👨‍💻 Author

**Siddharth Gulmire**

Interested in building practical **AI/ML systems**, combining machine learning, backend engineering, and modern AI technologies.

---

## ⭐ If you found this project useful

Feel free to explore the implementation, raise an issue, or suggest improvements.
