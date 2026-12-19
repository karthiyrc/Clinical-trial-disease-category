# Clinical Trial Disease Prediction Using NLP and Machine Learning

## Project Overview

The **Clinical Trial Disease Prediction** project is an AI-powered healthcare analytics application that uses Natural Language Processing (NLP) and Machine Learning to classify clinical trial summaries into predefined disease categories.

The project uses NLP preprocessing techniques and TF-IDF (Term Frequency-Inverse Document Frequency) vectorization to convert clinical text into numerical features. A **Logistic Regression classifier** is trained to predict the corresponding disease category.

An interactive Streamlit application enables users to explore clinical trial data, visualize disease distributions, and predict disease categories from clinical trial summaries.

## Project Objectives

- Predict disease categories from clinical trial summaries.
- Apply NLP techniques to process medical text.
- Clean and preprocess unstructured clinical trial data.
- Convert text into numerical features using TF-IDF.
- Develop a Logistic Regression classification model.
- Evaluate Machine Learning model performance.
- Build an interactive Streamlit application.
- Visualize dataset insights and disease distributions.

## Project Domain

Healthcare Analytics | Natural Language Processing | Machine Learning

## Dataset Description

- Total Records: 60,337
- Total Columns: 14
- Disease Categories: 8

### Disease Categories

1. Breast Cancer
2. Type 2 Diabetes
3. COVID-19
4. Anxiety
5. Chronic Obstructive Pulmonary Disease (COPD)
6. Rheumatoid Arthritis
7. Glaucoma
8. Sickle Cell Anemia

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- NLTK
- TF-IDF Vectorizer
- Logistic Regression
- Plotly
- Matplotlib
- Streamlit
- Joblib

## Project Workflow

### 1. Data Collection
- Load the clinical trial dataset.
- Examine dataset structure and columns.
- Identify clinical trial summaries and disease labels.

### 2. Data Preprocessing
- Handle missing values.
- Remove duplicate records where necessary.
- Select relevant features.
- Prepare text data for NLP processing.

### 3. Text Cleaning
- Convert text into a consistent format.
- Remove unnecessary characters and symbols.
- Apply tokenization.
- Remove stopwords.
- Perform relevant NLP preprocessing.

### 4. TF-IDF Vectorization
- Convert cleaned clinical trial summaries into numerical representations.
- Extract important textual features.
- Generate TF-IDF feature vectors for model training.

### 5. Machine Learning Model – Logistic Regression

A Logistic Regression classifier is trained using TF-IDF features to identify patterns in clinical trial summaries and classify them into eight predefined disease categories.

**Model Input:** Clinical Trial Summary

**Model Output:** Predicted Disease Category

### 6. Model Evaluation
- Evaluate classification performance.
- Analyze prediction results.
- Examine relevant classification metrics.
- Assess performance across all disease categories.

## Machine Learning Pipeline

```text
Clinical Trial Dataset
         |
         ▼
Data Preprocessing
         |
         ▼
Text Cleaning
         |
         ▼
TF-IDF Vectorization
         |
         ▼
Logistic Regression
         |
         ▼
Disease Classification
         |
         ▼
Predicted Disease Category
```

## Streamlit Application Modules

### 1. Dashboard
Provides an overview of the project and clinical trial dataset.

### 2. Dataset Explorer
Allows users to explore clinical trial records and dataset information.

### 3. Exploratory Data Analysis (EDA)
- Disease category distribution.
- Clinical trial data analysis.
- Interactive charts and visualizations.
- Dataset insights.

### 4. Disease Prediction
- Enter a clinical trial summary.
- Process text using NLP techniques.
- Convert text into TF-IDF features.
- Predict the disease category using Logistic Regression.
- Display prediction results.

### 5. Model Performance
Displays classification evaluation metrics and model performance results.

### 6. About
Provides project information, objectives, and technology details.

## Key Features

- NLP-based clinical text analysis.
- Automated disease category prediction.
- TF-IDF text feature extraction.
- Logistic Regression classification.
- Interactive Streamlit dashboard.
- Clinical trial dataset exploration.
- Disease distribution visualization.
- Real-time text-based predictions.
- Model evaluation reporting.

## Future Enhancements

- Add more disease categories.
- Explore advanced NLP models such as BioBERT and BERT.
- Improve classification performance through model optimization.
- Integrate additional clinical trial databases.
- Deploy the application using cloud platforms.
- Implement real-time clinical trial data integration.

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
```

### Step 2: Navigate to the Project Directory

```bash
cd Clinical-Trial-Disease-Prediction
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

## Conclusion

The **Clinical Trial Disease Prediction Using NLP and Machine Learning** project demonstrates the practical application of Natural Language Processing and supervised Machine Learning in healthcare text analytics.

By combining text preprocessing, TF-IDF vectorization, and Logistic Regression classification, the application provides an automated approach to categorizing clinical trial summaries into predefined disease categories.

This project showcases practical skills in Python programming, data preprocessing, NLP, feature extraction, Machine Learning, model evaluation, data visualization, and Streamlit application development.

**Note:** This project is developed for educational and analytical purposes and is not intended for clinical diagnosis or medical decision-making.

---

**Project Domain:** Healthcare Analytics | NLP | Machine Learning

**Algorithm:** Logistic Regression

**Feature Extraction:** TF-IDF Vectorization

**Developed Using:** Python, Pandas, NumPy, Scikit-Learn, NLTK, Plotly, Matplotlib, Streamlit, Joblib
