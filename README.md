# Credit Card Fraud Detection & Analytics

A Machine Learning-based project that identifies potentially fraudulent credit card transactions and provides interactive analytics through a Streamlit web application.

## Project Overview

Credit card fraud is a major challenge in digital transactions. This project uses Machine Learning algorithms to classify transactions as genuine or potentially fraudulent.

It also provides an interactive dashboard to explore transaction patterns, fraud distribution, and transaction statistics.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- SQL and SQLite
- Streamlit
- Jupyter Notebook

## Machine Learning Models

The following models were implemented and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Tuned Random Forest

### Best Model Performance

The tuned Random Forest achieved:

| Metric | Score |
|---|---:|
| Accuracy | 99.95% |
| Precision | 95.83% |
| Recall | 72.63% |
| F1-Score | 82.63% |

## Key Features

- Credit card fraud prediction using Machine Learning.
- CSV upload for transaction analysis.
- Interactive fraud analytics dashboard.
- Transaction filtering by type and amount.
- Fraud distribution and transaction visualisations.
- Download filtered transaction records as CSV.

## Application Screenshots

### Home Page

![Home Page](Screenshots/Screenshot%202026-12-22%20201130.png)

### Fraud Detection

![Fraud Detection](Screenshots/Screenshot%202026-12-22%20201149%20-%20Copy.png)

### Dashboard Overview

![Dashboard Overview](Screenshots/Screenshot%202026-12-22%20201226.png)

### Transaction Analytics

![Transaction Analytics](Screenshots/Screenshot%202026-12-22%20201248%20-%20Copy.png)

![Dashboard Screenshot](Screenshots/Screenshot%202026-12-22%20201304.png)

![Analytics Screenshot](Screenshots/Screenshot%202026-12-22%20201318.png)

![Fraud Analysis](Screenshots/Screenshot%202026-12-22%20201332.png)

![Transaction Analysis](Screenshots/Screenshot%202026-12-22%20201348.png)

![Transaction Explorer](Screenshots/Screenshot%202026-12-22%20201403.png)

![Application Screenshot](Screenshots/Screenshot%202026-12-22%20201422.png)

## Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── app/
│   └── app.py
├── models/
│   ├── fraud_detection_model.pkl
│   └── scaler.pkl
├── notebooks/
├── src/
├── screenshots/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone this repository:

```bash
git clone https://github.com/YOUR_USERNAME/Credit_Card_Fraud_Detection.git
```

2. Open the project folder:

```bash
cd Credit_Card_Fraud_Detection
```

3. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

4. Install the required libraries:

```bash
pip install -r requirements.txt
```

5. Download the Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` inside the `dataset` folder.

6. Run the Streamlit application:

```bash
python -m streamlit run app/app.py
```

## Dataset

The project uses the Credit Card Fraud Detection dataset available on Kaggle.

Dataset link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset is not included in this repository because of its large size.

## Project Objective

To develop a Machine Learning-based fraud detection system that can identify suspicious transactions and help understand patterns associated with credit card fraud.

---

**Developed using Python, Machine Learning, SQL and Streamlit.**
