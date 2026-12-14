# SMS spam detection

A small classifier that reads an SMS in English and says whether it's spam or a normal message. Ariles Tahraoui, Akram Ounane and I made it for the natural language processing course in our third year of the computer science degree.

The data is the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from the UCI repository: 5,572 messages, each labelled spam or ham.

## How it works

Messages are lowercased, URLs, numbers and special characters are removed, and the text is split into words. English stopwords are dropped and the remaining words are stemmed. Then everything is turned into TF-IDF vectors, with bigrams included.

We compared three classifiers from scikit-learn. We cared most about the F1 score on the spam class, and about false positives, because blocking a real message is worse than letting one spam through.

| Model | Accuracy | F1 on spam |
|---|---|---|
| Naive Bayes | 97.58% | 90.18% |
| Logistic regression | 97.58% | 90.18% |
| Linear SVM | 98.39% | 93.75% |

## Files

- `download_data.py` downloads the dataset into `data/`
- `01_explore.py` explores the data and draws a few charts
- `preprocess.py` does the cleaning and the vectorisation
- `03_train_evaluate.py` trains and compares the three classifiers
- `classifier.py` is the final prototype

```bash
python download_data.py
python 01_explore.py
python 03_train_evaluate.py
python classifier.py                                         # train and evaluate
python classifier.py "Free prize, call now to claim your reward!"   # classify one message
```

## Limits

The dataset is old and only in English, so the stopwords and the stemmer wouldn't work on French messages, and modern texting (emojis, "u", "ur", "lol") isn't really covered. Very short messages are also hard to classify, and stemming sometimes hurts on rare words.
