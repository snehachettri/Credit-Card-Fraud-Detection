
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Load trained model and scaler
BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "fraud_detection_model.pkl")
scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Dashboard title
st.title("Credit Card Fraud Detection & Analytics")

st.caption(
    "An interactive machine learning application for detecting "
    "fraudulent credit card transactions and exploring transaction patterns."
)
st.write(
    "An intelligent fraud detection system using "
    "Machine Learning, Python and SQL."
)

st.markdown("---")

# Project introduction
st.header("About the Project")

st.write("""
This application uses a trained Random Forest Machine Learning model
to identify potentially fraudulent credit card transactions.

It analyses transaction data and classifies transactions as:
- Genuine Transaction
- Fraudulent Transaction
""")

st.markdown("---")

# Sidebar
# Sidebar Navigation
# Sidebar Navigation
st.sidebar.title("Fraud Detection System")

st.sidebar.caption(
    "Machine Learning Based Credit Card Fraud Analysis"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Fraud Detection", "Dashboard"]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Developed using Python, Machine Learning, SQL and Streamlit."
)

if page == "Home":

    st.title("Welcome to Credit Card Fraud Detection")
    
    st.markdown(
        "### Intelligent Fraud Detection & Analytics"
    )

    st.write(
        "This application uses Machine Learning to identify "
        "potentially fraudulent credit card transactions and "
        "provides interactive analytics to understand transaction patterns."
    )

    st.markdown("---")

    st.subheader("About the Project")

    st.write(
        "Credit card fraud is a major challenge in digital transactions. "
        "This project uses a trained Random Forest classification model "
        "to detect suspicious transactions and support fraud analysis."
    )

    st.markdown("---")

    st.subheader("Key Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "**Fraud Detection**\n\n"
            "Upload transaction data and identify potentially fraudulent transactions."
        )

        st.info(
            "**Interactive Dashboard**\n\n"
            "Explore transaction patterns through charts and visualisations."
        )

    with col2:
        st.info(
            "**Transaction Analysis**\n\n"
            "Analyse transaction amounts and fraud distribution."
        )

        st.info(
            "**Data Filtering**\n\n"
            "Filter transactions and download selected records as CSV."
        )

    st.markdown("---")

    st.subheader("Technologies Used")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "SQL | SQLite | Streamlit"
    )

    st.markdown("---")

    st.caption(
        "Credit Card Fraud Detection & Analytics | "
        "Developed as a Machine Learning Project"
    )



elif page == "Fraud Detection":
    st.subheader("Fraud Detection")
    st.write("Upload a CSV file to identify potentially fraudulent transactions.")

    uploaded_file = st.file_uploader(
        "Upload transaction CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

        required_features = [
            "Time",
            *[f"V{i}" for i in range(1, 29)],
            "Amount"
        ]

        if all(col in data.columns for col in required_features):

            if st.button("Detect Fraud"):
                X = data[required_features]

                X_scaled = scaler.transform(X)

                predictions = model.predict(X_scaled)
                probabilities = model.predict_proba(X_scaled)[:, 1]

                results = data.copy()
                results["Prediction"] = [
                    "Fraudulent" if p == 1 else "Genuine"
                    for p in predictions
                ]
                results["Fraud Probability"] = probabilities

                st.success("Fraud detection completed!")

                st.dataframe(results)

                st.write(
                    "Total Fraudulent Transactions:",
                    int(sum(predictions))
                )

                st.write(
                    "Total Genuine Transactions:",
                    int(len(predictions) - sum(predictions))
                )

        else:
            st.error("CSV file is missing required transaction columns.")




elif page == "Dashboard":
    st.subheader("Fraud Analytics Dashboard")

    # Load transaction dataset
    data_path = BASE_DIR / "dataset" / "creditcard.csv"
    df = pd.read_csv(data_path)

    # Calculate transaction statistics
    total_transactions = len(df)
    fraud_transactions = int(df["Class"].sum())
    genuine_transactions = total_transactions - fraud_transactions
    fraud_percentage = (fraud_transactions / total_transactions) * 100

    # Create dashboard tabs
    overview_tab, explorer_tab = st.tabs([
        "📊 Overview",
        "🔍 Transaction Explorer"
    ])

    # ==================================
    # TAB 1: OVERVIEW
    # ==================================

    with overview_tab:

        st.markdown(
            "Explore transaction patterns, fraud distribution, "
            "and key insights from credit card transactions."
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Transactions", f"{total_transactions:,}")
        col2.metric("Genuine Transactions", f"{genuine_transactions:,}")
        col3.metric("Fraud Transactions", f"{fraud_transactions:,}")
        col4.metric("Fraud Percentage", f"{fraud_percentage:.3f}%")

        st.markdown("---")
        st.subheader("Transaction Distribution")

        distribution_data = pd.DataFrame({
            "Transaction Type": ["Genuine", "Fraudulent"],
            "Percentage": [
                (genuine_transactions / total_transactions) * 100,
                (fraud_transactions / total_transactions) * 100
            ]
        })

        st.bar_chart(
            distribution_data,
            x="Transaction Type",
            y="Percentage"
        )

        st.markdown("---")
        st.subheader("Average Transaction Amount Analysis")

        avg_amount = df.groupby("Class")["Amount"].mean()

        amount_data = pd.DataFrame({
            "Transaction Type": ["Genuine", "Fraudulent"],
            "Average Amount": [
                avg_amount.loc[0],
                avg_amount.loc[1]
            ]
        })

        st.bar_chart(
            amount_data,
            x="Transaction Type",
            y="Average Amount"
        )

        st.markdown("---")
        st.subheader("Fraud Transactions by Amount Range")

        fraud_df = df[df["Class"] == 1].copy()

        fraud_df["Amount Range"] = pd.cut(
            fraud_df["Amount"],
            bins=[-1, 50, 100, 500, 1000, float("inf")],
            labels=["Below 50", "50–100", "100–500",
                    "500–1000", "Above 1000"]
        )

        amount_distribution = (
            fraud_df["Amount Range"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(amount_distribution)

        st.markdown("---")
        st.subheader("Fraud Rate by Transaction Amount Range")

        df["Amount Range"] = pd.cut(
            df["Amount"],
            bins=[-1, 50, 100, 500, 1000, float("inf")],
            labels=["Below 50", "50–100", "100–500",
                    "500–1000", "Above 1000"]
        )

        fraud_rate = (
            df.groupby("Amount Range", observed=False)["Class"]
            .mean() * 100
        )

        st.bar_chart(fraud_rate, y="Class")

        st.markdown("---")
        st.subheader("Fraud Transactions by Time Period")

        df["Time Period"] = pd.cut(
            df["Time"],
            bins=[-1, 21600, 43200, 64800, float("inf")],
            labels=["00:00–06:00", "06:00–12:00",
                    "12:00–18:00", "18:00–24:00"]
        )

        fraud_by_time = (
            df[df["Class"] == 1]
            .groupby("Time Period", observed=False)
            .size()
        )

        st.bar_chart(fraud_by_time)

    # ==================================
    # TAB 2: TRANSACTION EXPLORER
    # ==================================

   
    with explorer_tab:

        st.markdown(
            "Filter transactions by type and amount, explore transaction records, "
            "and download filtered data for further analysis."
        )

        st.markdown("---")
        st.subheader("Explore Transactions")

        # Transaction Type Filter
        transaction_filter = st.selectbox(
            "Select Transaction Type",
            [
                "All Transactions",
                "Genuine Transactions",
                "Fraudulent Transactions"
            ]
        )

        # Amount Range Filter
        amount_range = st.slider(
            "Select Transaction Amount Range",
            min_value=0.0,
            max_value=float(df["Amount"].max()),
            value=(0.0, float(df["Amount"].max()))
        )

        # Apply Transaction Type Filter
        if transaction_filter == "Genuine Transactions":
            filtered_df = df[df["Class"] == 0].copy()

        elif transaction_filter == "Fraudulent Transactions":
            filtered_df = df[df["Class"] == 1].copy()

        else:
            filtered_df = df.copy()

        # Apply Amount Filter
        filtered_df = filtered_df[
            (filtered_df["Amount"] >= amount_range[0]) &
            (filtered_df["Amount"] <= amount_range[1])
        ]

        # Display Filtered Results
        st.markdown("---")

        st.subheader("Filtered Transaction Results")

        st.metric("Matching Transactions", f"{len(filtered_df):,}")

        st.dataframe(
            filtered_df.head(100),
            use_container_width=True
        )

        # Download Filtered Transactions
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Filtered Transactions",
            data=csv_data,
            file_name="filtered_transactions.csv",
            mime="text/csv"
        )
# Application Footer
st.markdown("---")

st.markdown(
    """
    <div style="text-align: center; color: grey;">
        <p>Credit Card Fraud Detection & Analytics</p>
        <p>Developed using Python, Machine Learning, SQL and Streamlit</p>
        <p>© 2026 | Machine Learning Project</p>
    </div>
    """,
    unsafe_allow_html=True
)


