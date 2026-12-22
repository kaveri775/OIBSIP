# Email Spam Detection Using Machine Learning

## Project Overview
This project uses Machine Learning and Natural Language Processing (NLP) to classify SMS messages as Spam or Ham (genuine messages).

## Objective
To develop a model that identifies unwanted or fraudulent messages and separates them from legitimate messages.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes

## Dataset
SMS Spam Collection Dataset containing labeled spam and ham messages.

## Methodology
1. Load the SMS dataset.
2. Perform data inspection and preprocessing.
3. Convert text messages into numerical features using TF-IDF.
4. Split the dataset into training and testing sets.
5. Train a Multinomial Naive Bayes classifier.
6. Evaluate the model using accuracy, precision, recall, F1-score and confusion matrix.
7. Test the model with custom messages.

## Project Outputs
- Message distribution chart
- Confusion matrix
- Trained spam classification model
- TF-IDF vectorizer

## How to Run
```bash
py -m pip install pandas numpy matplotlib seaborn scikit-learn joblib
py email_spam_detection.py
```

## Conclusion
The project demonstrates how Machine Learning and NLP can be used to automatically classify SMS messages into spam and genuine categories.
