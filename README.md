# 🎓 Campus Placement Prediction System

## Overview

The Campus Placement Prediction System is a Machine Learning-based web application that predicts whether a student is likely to get placed based on academic performance, educational background, employability test scores, work experience, and MBA specialization.

The project demonstrates a complete Data Science workflow including data preprocessing, model training, model evaluation, serialization using Joblib, and deployment using Streamlit.

## Features

* Student placement prediction using Machine Learning
* Academic profile-based prediction
* Multiple ML model comparison
* Best model selection based on accuracy
* Real-time placement probability prediction
* Interactive Streamlit web application
* Professional and user-friendly UI

## Tech Stack

### Programming Language

* Python

### Libraries Used

* Pandas
* Scikit-learn
* Streamlit
* Joblib
* Seaborn
* Matplotlib

## Machine Learning Models Used

* Logistic Regression
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)
* Decision Tree Classifier
* Random Forest Classifier
* Gradient Boosting Classifier

## Dataset Features

The model predicts placement based on:

* Gender
* Secondary School Percentage (10th Grade)
* Secondary School Board
* Higher Secondary Percentage (12th Grade)
* Higher Secondary Board
* Higher Secondary Stream
* Undergraduate Degree Percentage
* Degree Type
* Prior Work Experience
* Employability Test Percentage
* MBA Specialization
* MBA Percentage

## Workflow

1. Data Collection
2. Data Cleaning & Preprocessing
3. Feature Encoding
4. Model Training
5. Accuracy Comparison
6. Best Model Selection
7. Model Serialization using Joblib
8. Deployment using Streamlit

## Project Output

The application predicts:

* Placement Status (**Placed / Not Placed**)
* Placement Probability
* Model Confidence Score

## How to Run

### Install Dependencies

```bash
pip install pandas scikit-learn streamlit seaborn matplotlib joblib
```

### Run Application

```bash
streamlit run app.py
```
<img width="1920" height="906" alt="Screenshot (179)" src="https://github.com/user-attachments/assets/cbb4b9c6-a2d9-4ac8-81aa-b7058ea6421a" />


This project showcases an end-to-end Machine Learning pipeline, combining predictive analytics and web deployment to solve a real-world campus placement problem.
