# Clinical Trial Disease Prediction Using NLP and Machine Learning

## Project Overview

The **Clinical Trial Disease Prediction** project is an AI-powered healthcare analytics application that uses Natural Language Processing (NLP) and Machine Learning to classify clinical trial summaries into predefined disease categories.

The project applies text preprocessing techniques and TF-IDF (Term Frequency-Inverse Document Frequency) vectorization to convert clinical text into numerical features. A Linear Support Vector Machine (SVM) classifier is then used to predict the corresponding disease category.

An interactive Streamlit application is developed to enable users to explore clinical trial data, visualize disease distributions, and perform disease predictions using clinical trial summaries.

## Project Objectives

- Predict disease categories from clinical trial summaries.
- Apply NLP techniques to process and analyze medical text.
- Clean and preprocess unstructured clinical trial data.
- Convert textual information into numerical features using TF-IDF.
- Develop a Linear SVM classification model.
- Evaluate Machine Learning model performance.
- Build an interactive Streamlit application for disease prediction.
- Visualize dataset patterns and disease distributions.

## Project Domain

Healthcare Analytics | Natural Language Processing | Machine Learning

## Dataset Description

The dataset contains clinical trial information with textual descriptions and relevant study details.

**Dataset Information:**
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

| Technology | Purpose |
|---|---|
| Python | Programming and model development |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-Learn | Machine Learning |
| NLTK | Natural Language Processing |
| TF-IDF Vectorizer | Text feature extraction |
| Linear SVM | Disease classification |
| Plotly | Interactive visualizations |
| Matplotlib | Data visualization |
| Streamlit | Web application development |
| Joblib | Saving and loading trained models |

## Project Workflow

The project follows an NLP-based Machine Learning pipeline.

### 1. Data Collection
- Load the clinical trial dataset.
- Examine the dataset structure and available columns.
- Identify clinical trial summaries and corresponding disease labels.

### 2. Data Preprocessing
- Handle missing values.
- Remove duplicate records where necessary.
- Prepare clinical trial text for further processing.
- Select relevant features for classification.

### 3. Text Cleaning
- Convert text into a consistent format.
- Remove unnecessary characters and symbols.
- Apply tokenization.
- Remove stopwords.
- Perform other relevant NLP preprocessing steps.

### 4. TF-IDF Vectorization
- Convert cleaned clinical trial summaries into numerical representations.
- Extract important textual features.
- Transform text data into TF-IDF feature vectors for Machine Learning.

### 5. Machine Learning Model Development

**Algorithm: Linear Support Vector Machine (SVM)**

A Linear SVM classifier is trained using TF-IDF features to identify patterns in clinical trial summaries and classify them into one of the eight predefined disease categories.

**Model Input:** Clinical Trial Summary

**Model Output:** Predicted Disease Category

### 6. Model Evaluation
- Evaluate the trained classification model.
- Analyze classification performance.
- Examine prediction results using appropriate evaluation metrics.
- Assess the model's ability to classify different disease categories.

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
Linear SVM Classifier
         |
         ▼
Disease Classification
         |
         ▼
Predicted Disease Category
```

## Streamlit Application Modules

### 1. Dashboard
Provides an overview of the clinical trial dataset and project information.

### 2. Dataset Explorer
- Explore clinical trial records.
- View dataset columns and sample information.
- Filter and inspect clinical trial data.

### 3. Exploratory Data Analysis (EDA)
- Analyze disease category distribution.
- Visualize clinical trial records.
- Explore patterns and trends in the dataset.
- Generate interactive charts and visualizations.

### 4. Disease Prediction
- Enter a clinical trial summary.
- Process the input using NLP techniques.
- Generate TF-IDF features.
- Predict the disease category using the trained Linear SVM model.
- Display the prediction result.

### 5. Model Performance
Displays model evaluation results and relevant classification performance metrics.

### 6. About
Provides project information, objectives, technologies, and details about the Machine Learning workflow.

## Key Features

- NLP-based clinical text analysis.
- Automated disease category prediction.
- TF-IDF-based text feature extraction.
- Linear SVM classification.
- Interactive Streamlit dashboard.
- Clinical trial dataset exploration.
- Disease distribution visualization.
- Real-time text-based prediction.
- Model performance reporting.

## Business and Practical Applications

- Supports the exploration of clinical trial information.
- Helps categorize clinical trial summaries.
- Demonstrates automated medical text classification.
- Enables efficient analysis of large volumes of clinical trial descriptions.
- Provides an interactive interface for exploring disease-related clinical information.

**Note:** This is an educational Machine Learning project and is not intended for clinical diagnosis or medical decision-making.

## Future Enhancements

- Expand the dataset with additional disease categories.
- Explore advanced NLP models such as BioBERT and BERT.
- Improve classification performance through model optimization.
- Integrate additional clinical trial databases.
- Implement cloud-based deployment.
- Develop more advanced medical text analytics.
- Explore real-time clinical trial data integration.

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
```

### Step 2: Navigate to the Project Directory

```bash
cd Clinical-Trial-Disease-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Conclusion

The **Clinical Trial Disease Prediction Using NLP and Machine Learning** project demonstrates the practical application of Natural Language Processing and supervised Machine Learning in healthcare text analytics.

By combining text preprocessing, TF-IDF vectorization, and Linear SVM classification, the application provides an automated approach to categorizing clinical trial summaries into predefined disease categories.

This project showcases practical skills in Python programming, data preprocessing, NLP, feature extraction, Machine Learning, model evaluation, data visualization, and interactive application development using Streamlit.

---

**Project Domain:** Healthcare Analytics | NLP | Machine Learning

**Developed Using:** Python, Pandas, NumPy, Scikit-Learn, NLTK, TF-IDF, Linear SVM, Plotly, Matplotlib, Streamlit, Joblib
