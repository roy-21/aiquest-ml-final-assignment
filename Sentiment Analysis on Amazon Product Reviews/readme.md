# Amazon Product Review Sentiment Analysis
This repository implements a sentiment analysis model for Amazon product reviews using ML techniques. It processes review data, trains classifiers to detect positive/negative, and visualizes results. Ideal for ML assignments!

### Project Overview

This project performs sentiment analysis on Amazon product reviews using a binary classification approach:

Positive: 1
Negative: 0

The pipeline includes text preprocessing, feature vectorization (TF-IDF and Word2Vec), model training, hyperparameter tuning, and performance evaluation. Multiple classical machine learning models were compared to identify the best-performing approach for short, review-based text data.

### Dataset

- **Source:** Amazon Product Reviews (`amazon.csv`), 20,000 reviews with a `Positive` label
- **Imbalance:** about 76% of the reviews are positive (training set: 10,663 positive, 3,337 negative), so evaluation has to look beyond accuracy
- **Split:** 70 / 30, stratified: 14,000 training and 6,000 test reviews

### Methodology

1️⃣ **Text Preprocessing**
- Lowercasing
- Removing punctuation, digits and special characters
- Tokenization with NLTK
- Note: the notebook has a stopword-removal step, but the next cell tokenizes the original text again, so the final text keeps its stopwords. `WordNetLemmatizer` is imported but not applied.

2️⃣ **Feature Engineering**
- TF-IDF vectorization: 5,000 features, unigrams + bigrams
- Word2Vec embeddings: 100-dimensional vectors trained on the training reviews (vocabulary 18,803), averaged per review

3️⃣ **Models Trained**
- Logistic Regression (LR)
- Random Forest (RF, 100 trees)
- Support Vector Machine (SVM, linear kernel)
- Naïve Bayes (Multinomial on TF-IDF, Gaussian on Word2Vec)

4️⃣ **Model Tuning**
- Grid Search and Random Search for LR and SVM, tuning the TF-IDF settings and the classifier together in a pipeline
- F1-score used as the optimization metric

5️⃣ **Evaluation Metrics**
- Accuracy
- Precision
- Recall
- F1-score (positive class)
- Classification report and confusion matrix

### 📊 Key Results (test set, 6,000 reviews)

| Model | Features | Accuracy | F1-score |
| --- | --- | --- | --- |
| **Tuned SVM** (Grid Search: RBF kernel, C=10) | TF-IDF | **0.9152** | **0.9454** |
| **Tuned Logistic Regression** (Grid Search: C=10) | TF-IDF | **0.9153** | **0.9453** |
| SVM | TF-IDF | 0.9133 | 0.9439 |
| Logistic Regression | TF-IDF | 0.9045 | 0.9393 |
| Naïve Bayes | TF-IDF | 0.8987 | 0.9362 |
| Random Forest | TF-IDF | 0.8820 | 0.9264 |
| SVM | Word2Vec | 0.8482 | 0.9045 |
| Logistic Regression | Word2Vec | 0.8465 | 0.9034 |
| Random Forest | Word2Vec | 0.8367 | 0.8985 |
| Gaussian Naïve Bayes | Word2Vec | 0.7740 | 0.8404 |

- **Best Models:** Tuned SVM and Tuned Logistic Regression with TF-IDF, effectively tied (F1 ~0.945, accuracy ~91.5%)
- **Macro F1 of the best models:** 0.88
- **Negative Class Recall:** 0.76–0.77 for the best models (0.96 for the positive class)

### Insights:-

- TF-IDF outperformed Word2Vec for every model: by about 3–4 F1 points for LR, RF and SVM
- Tuning helped only a little: LR F1 0.9393 → 0.9453, SVM 0.9439 → 0.9454
- Accuracy alone was misleading due to class imbalance

### Challenges Faced:-

- High dimensionality (5,000+ TF-IDF features) slowed down SVM, so its search stopped at 5,000 features (LR also tried 10,000)
- Class imbalance biased predictions toward positive sentiment (negative recall ~0.77 vs ~0.96 for positive)
- Random Forest overfit: ~100% training accuracy, but the lowest TF-IDF test score

### Key Learnings:-

- TF-IDF is a strong and simple baseline for sentiment analysis
- F1-score is essential for imbalanced classification problems
- Pipelines improve reproducibility and workflow clarity

### Tech Stack:-

Language: Python
Libraries: scikit-learn, NLTK, gensim, pandas, matplotlib, seaborn
Vectorization: TF-IDF, Word2Vec

### Author

Sojib Chandra Roy
📎 LinkedIn: https://www.linkedin.com/in/roysojib/

If you find this project useful, consider giving it a star!
