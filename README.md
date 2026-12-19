# ◈ ChurnIQ – Customer Churn Prediction System

An intelligent Machine Learning application that predicts customer churn and provides explainable insights to help businesses improve customer retention.

## 🚀 Project Overview

ChurnIQ is an end-to-end Machine Learning project built using Python and Streamlit. It analyzes customer information, predicts the likelihood of churn, and provides personalized retention recommendations.

The application also integrates SHAP (SHapley Additive exPlanations) to explain predictions and identify the factors influencing customer churn.

## ✨ Key Features

- **Customer Churn Prediction:** Predicts whether a customer is likely to leave.
- **Interactive Dashboard:** Displays customer and model insights.
- **Churn Probability:** Shows the predicted probability of customer churn.
- **Explainable AI:** Uses SHAP to explain individual predictions.
- **Retention Recommendations:** Provides suggestions based on customer information.
- **Model Performance:** Displays evaluation metrics, confusion matrix, ROC curve, and classification report.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model | Logistic Regression |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Storage | Joblib |

## 📊 Dataset

- **Dataset:** IBM Telco Customer Churn
- **Total Records:** 7,043
- **Features:** 19 input features after preprocessing
- **Target Variable:** Churn

The dataset contains customer demographics, account information, subscribed services, and billing details.

## 📈 Model Performance

The selected model is Balanced Logistic Regression.

Validation results at a classification threshold of 0.5:

| Metric | Score |
|---|---:|
| Accuracy | 75.42% |
| Precision | 52.41% |
| Recall | 79.93% |
| F1-Score | 63.31% |
| ROC-AUC | 84.83% |

*Note: These are validation results, not independent final test-set results.*

## 🧠 Explainable AI with SHAP

ChurnIQ integrates SHAP to:

- Identify important factors influencing predictions.
- Explain why a customer may churn.
- Visualize individual prediction contributions.
- Improve model interpretability.

## 📁 Project Structure

```text
Customer churn/
│
├── app/
│   └── app.py
│
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── shap_explainer.pkl
│
├── notebooks/
│   └── 01_data_analysis.ipynb
│
├── reports/
│   └── roc_curve_data.npz
│
├── src/
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SowmyaSravani/ChurnIQ-Customer-Churn-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd ChurnIQ-Customer-Churn-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app/app.py
```

## 🔮 Future Improvements

- Experiment with advanced ensemble models.
- Improve churn prediction performance.
- Add customer segmentation.
- Integrate real-time customer data.
- Deploy the application for public access.

## 👩‍💻 Author

**Sowmya Sravani Duvvuri**

B.Tech – Computer Science and Engineering (AI & ML)

[GitHub](https://github.com/SowmyaSravani)

---

⭐ If you find this project interesting, consider giving the repository a star!