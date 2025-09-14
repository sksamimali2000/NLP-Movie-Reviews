# Text Classification using NLP and NLTK

## Overview
This project demonstrates text classification using the NLTK library and scikit-learn classifiers. We preprocess the movie reviews dataset, extract features, and build machine learning models for classification.

---

## Key Concepts Covered

### Data Preparation
- Loaded movie reviews dataset from NLTK (`movie_reviews`).
- Cleaned data by removing stopwords and punctuation.
- Applied POS tagging and lemmatization to normalize words.

```python
def clean_review(words):
    output_words = []
    for w in words:
        if w.lower() not in stops:
            pos = pos_tag([w])
            clean_word = lemmatizer.lemmatize(w, pos = get_simple_pos(pos[0][1]))
            output_words.append(clean_word.lower())
    return output_words
```

Feature Extraction
Combined all words from training documents.

Selected top 3000 most frequent words as features.

Built feature dictionaries for each document.

python
Copy code
```Python
def get_feature_dict(words):
    current_features = {}
    words_set = set(words)
    for w in features:
        current_features[w] = w in words_set
    return current_features
Classifiers Used
Naive Bayes Classifier (NLTK)
```


```Python
from nltk import NaiveBayesClassifier
classifier = NaiveBayesClassifier.train(training_data)
accuracy = nltk.classify.accuracy(classifier, testing_data)
print("Naive Bayes Accuracy:", accuracy)
classifier.show_most_informative_features(15)
Support Vector Classifier (SVC)
```

```Python
from sklearn.svm import SVC
from nltk.classify.scikitlearn import SklearnClassifier
svc = SVC()
classifier_sklearn = SklearnClassifier(svc)
classifier_sklearn.train(training_data)
accuracy = nltk.classify.accuracy(classifier_sklearn, testing_data)
print("SVC Accuracy:", accuracy)
Random Forest Classifier (RFC)
```

```Python
Copy code
from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier()
classifier_sklearn1 = SklearnClassifier(rfc)
classifier_sklearn1.train(training_data)
accuracy = nltk.classify.accuracy(classifier_sklearn1, testing_data)
print("Random Forest Accuracy:", accuracy)
```


Results
Naive Bayes, SVC, and Random Forest classifiers successfully trained and evaluated.

Accuracy measured using NLTK's built-in functions.

Conclusion
This project illustrates how classical NLP preprocessing and feature extraction combined with traditional machine learning classifiers can be used for text classification tasks. It provides a solid foundation for learning more advanced NLP techniques.

