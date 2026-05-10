import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)

STOP_WORDS = set(stopwords.words("english"))
stemmer    = PorterStemmer()


#charger le dataset
def charger_dataset(chemin="data/SMSSpamCollection"):
    df = pd.read_csv(
        chemin,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8"
    )
    
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


#Nettoyage
def nettoyer_message(texte, avec_stemming=True):
    
    # minuscule
    texte = texte.lower()

    # Remplacer les URLs par le token "url"
    texte = re.sub(r"http\S+|www\S+", "url", texte)

    # Remplacer les numéros de téléphone par le token "phone"
    #En réalité, on pourrait faire plus sophistiqué pour éviter de remplacer des chiffres normaux, mais c'est un bon début
    texte = re.sub(r"\b\d[\d\s\-]{5,}\d\b", "phone", texte)

    # Supprimer les caractères non alphabétiques 
    texte = re.sub(r"[^a-z\s]", " ", texte)

    # Tokeniser, supprimer les stopwords, les tokens trop courts
    tokens = [
        mot for mot in texte.split()
        if mot not in STOP_WORDS and len(mot) > 2
    ]

    # Stemming
    if avec_stemming:
        tokens = [stemmer.stem(mot) for mot in tokens]

    return " ".join(tokens)


#On vectorise
def vectoriser(X_train, X_test, methode="tfidf"):
    if methode == "bow":
        vect = CountVectorizer(max_features=3000)
    else:
        vect = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))

    X_train_vect = vect.fit_transform(X_train)
    X_test_vect  = vect.transform(X_test)

    return X_train_vect, X_test_vect, vect



def preparer_donnees(methode_vect="tfidf", avec_stemming=True, test_size=0.2):
    
    df = charger_dataset()

    df["message_propre"] = df["message"].apply(
        lambda t: nettoyer_message(t, avec_stemming=avec_stemming)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        df["message_propre"],
        df["label_num"],
        test_size=test_size,
        random_state=42,
        stratify=df["label_num"]
    )

    X_train_vect, X_test_vect, vecteur = vectoriser(X_train, X_test, methode=methode_vect)

    

    return X_train_vect, X_test_vect, y_train, y_test, vecteur


if __name__ == "__main__":
    #exemples de nettoyage
    exemples = [
        "WINNER!! Claim your FREE prize now! Call 07712345678",
        "Hey, are you coming to the party tonight?",
        "Congratulations! You've won a £1000 Tesco gift card. Go to www.win.com",
    ]
    print(" Exemples de nettoyage :")
    for msg in exemples:
        propre = nettoyer_message(msg)
        print(f"\nOriginal : {msg}")
        print(f"Nettoyé  : {propre}")

    X_train_v, X_test_v, y_train, y_test, vect = preparer_donnees(methode_vect="tfidf")

    # Afficher les mots les plus discriminants 
    import numpy as np
    noms_features = vect.get_feature_names_out()
    scores_moyens = X_train_v.toarray().mean(axis=0)
    top_indices   = np.argsort(scores_moyens)[::-1][:20]
    print("\nTop 20 mots/bigrammes les plus fréquents  :")
    for i in top_indices:
        print(f"  {noms_features[i]:<20} score moyen = {scores_moyens[i]:.4f}")
