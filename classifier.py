import sys
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd

nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
stemmer    = PorterStemmer()
MODEL_PATH = "data/modele.pkl"


#preprocess
def nettoyer(texte):
    texte = texte.lower()
    texte = re.sub(r"http\S+|www\S+", "url", texte)
    texte = re.sub(r"\b\d[\d\s\-]{5,}\d\b", "phone", texte)
    texte = re.sub(r"[^a-z\s]", " ", texte)
    tokens = [stemmer.stem(w) for w in texte.split()
              if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


# entrainement et sauvegarde du modèle
def entrainer(chemin_data="data/SMSSpamCollection"):
    df = pd.read_csv(chemin_data, sep="\t", header=None,
                     names=["label", "message"], encoding="utf-8")
    df["label_num"]      = df["label"].map({"ham": 0, "spam": 1})
    df["message_propre"] = df["message"].apply(nettoyer)

    X_train, X_test, y_train, y_test = train_test_split(
        df["message_propre"], df["label_num"],
        test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    vecteur = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_v = vecteur.fit_transform(X_train)
    X_test_v  = vecteur.transform(X_test)

    modele = MultinomialNB(alpha=1.0)
    modele.fit(X_train_v, y_train)

    y_pred = modele.predict(X_test_v)
    print(classification_report(y_test, y_pred, target_names=["HAM", "SPAM"]))

    # Sauvegarde du modèle et du vecteur
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"modele": modele, "vecteur": vecteur}, f)

    return modele, vecteur

# Prédiction d'un message
def predire(message, modele=None, vecteur=None):
    # Charger le modèle depuis le disque si non fourni
    if modele is None or vecteur is None:
        try:
            with open(MODEL_PATH, "rb") as f:
                sauvegarde = pickle.load(f)
            modele  = sauvegarde["modele"]
            vecteur = sauvegarde["vecteur"]
        except FileNotFoundError:
            print(" Modèle introuvable")
            return

    propre   = nettoyer(message)
    vect_msg = vecteur.transform([propre])
    pred     = modele.predict(vect_msg)[0]
    proba    = modele.predict_proba(vect_msg)[0]

    label    = "SPAM" if pred == 1 else "HAM"
    confiance = proba[pred] * 100

    print(f"\nMessage  : {message}")
    print(f"Nettoyé  : {propre}")
    print(f"Résultat : {label}  (confiance : {confiance:.1f}%)")
    print(f"           P(ham)={proba[0]*100:.1f}%  P(spam)={proba[1]*100:.1f}%")
    return label



if __name__ == "__main__":
    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        predire(message)
    else:
        modele, vecteur = entrainer()

        print("\n demonstration sur des exemples : ")
        exemples = [
            "WINNER!! You have been selected for a FREE £1000 Tesco gift card. Call now!",
            "Hey, are you free tonight? We're going to the cinema.",
            "Congratulations! You've won a cash prize. Click here: www.win-now.com",
            "Can you pick up some milk on your way home?",
            "URGENT: Your account will be suspended. Verify now at http://fakebank.com",
            "Don't forget the meeting tomorrow at 10am.",
        ]
        for msg in exemples:
            predire(msg, modele, vecteur)
