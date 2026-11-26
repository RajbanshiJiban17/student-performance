# 🎓 Student Performance Prediction System

A beginner-friendly Machine Learning project that predicts students' final examination marks based on their academic performance and daily activities.

## 📌 Project Overview

The Student Performance Prediction System uses Machine Learning regression techniques to estimate students' final marks based on five input features.

The project also provides an interactive Streamlit dashboard for data visualization, individual predictions, batch CSV predictions, and model evaluation.

## 🚀 Key Features

- Dataset overview and visualization
- Student final marks prediction
- Manual student data input
- Batch prediction using CSV upload
- Model evaluation dashboard
- Actual vs Predicted visualization
- Feature importance analysis
- Correlation heatmap

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## 📊 Input Features

| Feature | Description |
|---|---|
| study_hours | Daily study hours |
| attendance | Attendance percentage |
| previous_marks | Previous examination marks |
| assignment_score | Assignment score |
| sleep_hours | Daily sleep hours |

**Target Variable:** `final_marks`

## 📁 Project Structure

```text
Student-Performance-Prediction/
├── app.py
├── train_model.py
├── generate_dataset.py
├── requirements.txt
├── dataset/
├── models/
├── reports/
├── screenshots/
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Student-Performance-Prediction.git
```

### 2. Navigate to the project

```bash
cd Student-Performance-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Generate the dataset

```bash
python generate_dataset.py
```

### 7. Train the Machine Learning model

```bash
python train_model.py
```

### 8. Run the Streamlit application

```bash
streamlit run app.py
```

## 📈 Model Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Evaluation results are displayed in the Model Insights dashboard.

## 🖥️ Application Screenshots

Add your actual application screenshots here.

### Dataset Overview
![Dataset Overview](screenshots/overview.png)

### Manual Prediction
![Manual Prediction](screenshots/prediction.png)

### Model Insights
![Model Insights](screenshots/insights.png)

## 🎯 Learning Outcomes

Through this project, I practiced:

- Data generation and preprocessing
- Exploratory Data Analysis (EDA)
- Machine Learning regression
- Model evaluation
- Model serialization using Joblib
- Building interactive dashboards with Streamlit
- Batch prediction using CSV files

## ⚠️ Disclaimer

This is an educational project using a synthetic dataset. Predictions are estimates and should not be used for real academic grading or high-impact decisions.

## 👨‍💻 Author

**Jiban Chaudhary**

BCA | Python | Data Science | Machine Learning

- GitHub: [RajbanshiJiban17](https://github.com/RajbanshiJiban17)
- LinkedIn: [Jiban Chaudhary](https://linkedin.com/in/jiban-chaudhary-732698384)

---

⭐ If you find this project interesting, consider giving it a star!
