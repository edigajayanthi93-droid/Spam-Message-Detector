# SMS Spam Message Detector Using Machine Learning

## 1. Project Description
This project uses Machine Learning and Natural Language Processing (NLP) to classify SMS messages into two categories:
- Spam: Unwanted or promotional messages.
- Ham: Normal messages.

## 2. Dataset
- Dataset: SMS Spam Collection
- Source: UCI Machine Learning Repository
- Original messages: 5,574
- Duplicate rows removed: 403
- Final dataset: 5,169 messages
- Normal messages: 4,516
- Spam messages: 653

## 3. Technologies Used
- Python
- Google Colab
- Pandas
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- Logistic Regression

## 4. Project Workflow
1. Downloaded and extracted the dataset.
2. Loaded SMS messages using Pandas.
3. Checked missing values and duplicate records.
4. Removed 403 duplicate rows.
5. Cleaned text by converting it to lowercase and removing punctuation.
6. Explored frequently used words in spam and normal messages.
7. Split data into 80% training and 20% testing.
8. Converted text into numerical features using TF-IDF.
9. Trained Naive Bayes and Logistic Regression models.
10. Evaluated both models.
11. Analyzed misclassified messages.
12. Created a function to predict new SMS messages.

## 5. Dataset Distribution

| Category | Messages | Percentage |
|---|---:|---:|
| Normal (Ham) | 4,516 | 87.37% |
| Spam | 653 | 12.63% |
| Total | 5,169 | 100% |

## 6. Model Performance Comparison

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 94.9% | 100% | 59.5% | 74.6% |
| Logistic Regression | 96.0% | 95.9% | 71.8% | 82.1% |

Logistic Regression achieved a better spam recall and F1-score than Naive Bayes.

## 7. Confusion Matrices

### Naive Bayes
```text
[[903   0]
 [ 53  78]]
```

### Logistic Regression
```text
[[899   4]
 [ 37  94]]
```

## 8. Misclassified Messages

Five spam messages were incorrectly classified as normal messages.

| Actual | Predicted | Reason |
|---|---|---|
| Spam | Ham | Adult-content wording may not match learned patterns sufficiently. |
| Spam | Ham | Promotional message with less familiar wording. |
| Spam | Ham | Message contains unusual abbreviations and special terms. |
| Spam | Ham | Promotional offer mixed with movie names and details. |
| Spam | Ham | Personal-sounding wording mixed with promotional content. |

These examples show that machine-learning models can miss spam messages when their wording differs from learned patterns.

## 9. Custom Message Prediction

A prediction function was developed to classify new SMS messages.

Examples:
- "Congratulations! You won a free prize." → Spam Message
- "Hi, how are you today?" → Normal Message
- "URGENT! Claim your free cash reward now." → Spam Message

## 10. Why Accuracy Alone Is Misleading

The dataset contains 87.37% normal messages and only 12.63% spam messages.

A model could achieve high accuracy by predicting most messages as normal while missing many spam messages.

Therefore, precision, recall and F1-score are also important for evaluating spam detection performance.

## 11. Conclusion

This project demonstrates SMS spam detection using Natural Language Processing and Machine Learning.

Two algorithms, Multinomial Naive Bayes and Logistic Regression, were trained and evaluated using TF-IDF features.

Logistic Regression achieved 96.0% accuracy and an 82.1% spam F1-score. It performed better overall on spam detection in this experiment.

## 12. Project Files
- `Spam_Message_Detector.ipynb` – Complete Python implementation.
- `README.md` – Project documentation.
 
