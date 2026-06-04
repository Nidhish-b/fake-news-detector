# Fake News Detection Using Machine Learning

## Project Overview

This project detects whether a news article is fake or real using machine learning. The model is trained using a dataset containing fake and true news articles.

## Objective

The objective of this project is to classify news articles into two categories:

- Fake News
- Real News

## Dataset

The dataset contains two CSV files:

- `Fake.csv` - contains fake news articles
- `True.csv` - contains real news articles

Each file contains columns such as title, text, subject, and date.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Algorithm

The project uses Logistic Regression for classification.

## Feature Extraction

TF-IDF Vectorization is used to convert text data into numerical features.

## Project Workflow

1. Load fake and real news datasets
2. Add labels to the datasets
3. Combine and shuffle the datasets
4. Combine title and text into one content column
5. Split the data into training and testing sets
6. Convert text into numerical format using TF-IDF
7. Train the Logistic Regression model
8. Evaluate the model using accuracy, classification report, and confusion matrix
9. Save the trained model and vectorizer
10. Use the saved model for custom news prediction

## Model Accuracy

The model achieved an accuracy of:

```text
98.45%