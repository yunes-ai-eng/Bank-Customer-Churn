# 🏦 Bank Customer Churn Prediction & Explainable AI System

A complete End-to-End Machine Learning and Explainable AI (XAI) application for predicting customer churn in the banking sector. This project helps financial institutions identify customers at risk of leaving, understand the key factors driving churn, and support data-driven retention strategies through interactive visualizations, explainable predictions, and a professional Streamlit dashboard.

---

# 📌 Project Overview

Customer churn is one of the biggest challenges facing banks. Acquiring new customers is significantly more expensive than retaining existing ones.

This project implements a complete Machine Learning pipeline, starting from Exploratory Data Analysis (EDA) and data preprocessing, through model training and evaluation, to Explainable AI using SHAP and deployment with Streamlit.

The application was developed using **Python**, **Scikit-learn**, **XGBoost**, **SHAP**, and **Streamlit**.

---

# 🎯 Project Objectives

- Predict customer churn accurately.
- Compare multiple Machine Learning algorithms.
- Select the best-performing model.
- Explain predictions using SHAP.
- Visualize important features affecting churn.
- Support business decision-making.
- Deploy an interactive web application using Streamlit.

---

# 📊 Dataset

This project uses the **Bank Customer Churn Dataset**.

### Input Features

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Has Credit Card
- Is Active Member
- Estimated Salary

### Target Variable

**Exited**

- **0** → Customer Stays
- **1** → Customer Churns

---

# 🔄 Project Workflow

```
Dataset
      │
      ▼
Exploratory Data Analysis (EDA)
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Train Multiple Models
      │
      ▼
Model Evaluation
      │
      ▼
Best Model Selection
      │
      ▼
SHAP Explainability
      │
      ▼
Streamlit Deployment
```

---

# 🤖 Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest ✅
- Gradient Boosting
- XGBoost

After evaluation, **Random Forest** was selected as the production model because it achieved the best balance between F1-Score and ROC-AUC.

---

# 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|------|---------:|----------:|--------:|---------:|---------:|
| Logistic Regression | 0.727 | 0.404 | 0.717 | 0.517 | 0.797 |
| Decision Tree | 0.764 | 0.452 | 0.754 | 0.565 | 0.815 |
| **Random Forest** | **0.853** | **0.642** | **0.622** | **0.632** | **0.863** |
| Gradient Boosting | 0.866 | 0.759 | 0.496 | 0.600 | 0.861 |
| XGBoost | 0.833 | 0.580 | 0.639 | 0.608 | 0.844 |

---

# 🧠 Explainable AI (SHAP)

To improve model transparency and trust, SHAP (SHapley Additive exPlanations) was integrated into the system.

The project includes:

- SHAP Summary Plot
- SHAP Waterfall Plot
- SHAP Beeswarm Plot
- SHAP Decision Plot
- Global Feature Importance
- Local Prediction Explanation

This allows users to understand **why** the model predicts customer churn.

---

# 💻 Streamlit Dashboard

The interactive dashboard includes:

### 🏠 Home Dashboard

- Project overview
- Dataset statistics
- KPI summary
- Business overview

---

### 🎯 Customer Prediction

- Customer input form
- Churn probability prediction
- Risk level classification
- Prediction recommendations

---

### 📊 Risk Segmentation

- Customer risk groups
- Churn distribution
- Business insights

---

### 🏆 Model Performance

- Model comparison
- ROC Curves
- Confusion Matrix
- Performance metrics

---

### 🔍 Feature Importance

Displays the most influential features affecting customer churn.

---

### 🧠 SHAP Explainability

Provides both global and local explanations for every prediction.

---

### 💼 Business Insights

Displays:

- Revenue at risk
- Potential savings
- Customer retention insights
- Strategic recommendations

---

# 🛠 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn
- Plotly
- Joblib

---

# 📂 Project Structure

```text
Bank-Customer-Churn/
│
├── app/
│   └── app.py
│
├── data/
│
├── models/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Modeling.ipynb
│   ├── 04_Evaluation.ipynb
│   └── 05_Explainability.ipynb
│
├── report/
│
├── src/
│
├── requirements.txt
│
└── README.md
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yunes-ai-eng/Bank-Customer-Churn.git
```

Go to the project directory

```bash
cd Bank-Customer-Churn
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Streamlit application
Live dashboard: https://bank-customer-churn-mqsknblqrt6pmsrbxsufrm.streamlit.app/?spm=a2ty_o01.29997173.0.0.504a55fb2aF0oG

Research Paper link
https://github.com/yunes-ai-eng/Bank-Customer-Churn/blob/main/Research%20Paper.pdf

Project Feedback video link
https://studio.youtube.com/video/dZshh5f1Fsw/edit

Github Repository Link
https://github.com/yunes-ai-eng/Bank-Customer-Churn
```bash
streamlit run app/app.py
```

---

# 📷 Application Features

✔ Interactive Dashboard

✔ Customer Churn Prediction

✔ Explainable AI (SHAP)

✔ Feature Importance Analysis

✔ Risk Segmentation

✔ Model Comparison

✔ Business Insights

✔ Download Prediction Results

---

# 📊 Business Impact

The developed system helps banks to:

- Identify high-risk customers.
- Improve customer retention.
- Support marketing campaigns.
- Reduce revenue loss.
- Increase customer lifetime value.
- Support business decision-making using AI.

---

# 🔮 Future Improvements

Potential future enhancements include:

- REST API deployment
- Docker support
- Cloud deployment
- Database integration
- User authentication
- Real-time prediction
- Automatic model retraining
- Model monitoring
- CI/CD pipeline

---

# 📚 References

- Scikit-learn Documentation
- SHAP Documentation
- Streamlit Documentation
- XGBoost Documentation
- Kaggle Bank Customer Churn Dataset

---

# 👨‍💻 Author

**Yunes Abdulghani Mohammed Ghaleb**

**AI & Machine Learning Engineer**

📧 **Email:** alshameeri.ai.eng@gmail.com

---

# ⭐ License

This project is intended for educational, research, and portfolio purposes.

---

If you found this project useful, consider giving it a ⭐ on GitHub.
