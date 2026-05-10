import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from preprocess import preparer_donnees


def evaluer(nom, modele, X_train, X_test, y_train, y_test):
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1)
    rec  = recall_score(y_test, y_pred, pos_label=1)
    f1   = f1_score(y_test, y_pred, pos_label=1)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n{nom}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Précision : {prec*100:.2f}%")
    print(f"  Rappel    : {rec*100:.2f}%")
    print(f"  F1-score  : {f1*100:.2f}%")
    print(f"  Faux positifs : {cm[0,1]}  |  Faux négatifs : {cm[1,0]}")

    return {"nom": nom, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "cm": cm, "modele": modele}


def afficher_top_mots(modele, vecteur, nom, n=15):
    noms = vecteur.get_feature_names_out()

    if hasattr(modele, "coef_"):
        coefs    = modele.coef_[0] if modele.coef_.ndim > 1 else modele.coef_
        top_spam = np.argsort(coefs)[-n:][::-1]
        top_ham  = np.argsort(coefs)[:n]

        print(f"\nTop mots SPAM ({nom})")
        for i in top_spam:
            print(f"  {noms[i]:<25} {coefs[i]:+.4f}")

        print(f"Top mots HAM ({nom})")
        for i in top_ham:
            print(f"  {noms[i]:<25} {coefs[i]:+.4f}")

    elif hasattr(modele, "feature_log_prob_"):
        ratio    = modele.feature_log_prob_[1] - modele.feature_log_prob_[0]
        top_spam = np.argsort(ratio)[-n:][::-1]

        print(f"\nTop mots SPAM ({nom})")
        for i in top_spam:
            print(f"  {noms[i]:<25} {ratio[i]:+.4f}")


def visualiser_resultats(resultats):
    noms      = [r["nom"]       for r in resultats]
    accuracy  = [r["accuracy"]  for r in resultats]
    precision = [r["precision"] for r in resultats]
    recall    = [r["recall"]    for r in resultats]
    f1        = [r["f1"]        for r in resultats]

    fig = plt.figure(figsize=(15, 5))
    gs  = gridspec.GridSpec(1, len(resultats) + 1, figure=fig, wspace=0.4)

    ax_bar = fig.add_subplot(gs[0, 0])
    x      = np.arange(len(noms))
    width  = 0.2

    for i, (vals, label, color) in enumerate(zip(
        [accuracy, precision, recall, f1],
        ["Accuracy", "Précision", "Rappel", "F1-score"],
        ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
    )):
        ax_bar.bar(x + i * width, vals, width, label=label, color=color)

    ax_bar.set_xticks(x + width * 1.5)
    ax_bar.set_xticklabels(noms, fontsize=9)
    ax_bar.set_ylim(0.85, 1.01)
    ax_bar.set_ylabel("Score")
    ax_bar.set_title("Comparaison des classifieurs")
    ax_bar.legend(fontsize=8)
    ax_bar.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))

    for idx, r in enumerate(resultats):
        ax = fig.add_subplot(gs[0, idx + 1])
        cm = r["cm"]
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(r["nom"], fontsize=10)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["HAM", "SPAM"]); ax.set_yticklabels(["HAM", "SPAM"])
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color=color, fontweight="bold")

    plt.suptitle("Résultats — Classification SPAM SMS", fontsize=12, fontweight="bold")
    plt.savefig("data/resultats.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":

    X_train, X_test, y_train, y_test, vecteur = preparer_donnees(
        methode_vect="tfidf",
        avec_stemming=True
    )

    modeles = [
        ("Naive Bayes",           MultinomialNB(alpha=1.0)),
        ("Régression logistique", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ("SVM linéaire",          LinearSVC(max_iter=1000, C=1.0, random_state=42)),
    ]

    resultats = []
    for nom, modele in modeles:
        resultats.append(evaluer(nom, modele, X_train, X_test, y_train, y_test))

    for r in resultats:
        afficher_top_mots(r["modele"], vecteur, r["nom"])

    visualiser_resultats(resultats)

    print("\nRésumé")
    print(f"{'Modèle':<25} {'Accuracy':>10} {'F1-score':>10}")
    for r in resultats:
        print(f"{r['nom']:<25} {r['accuracy']*100:>9.2f}% {r['f1']*100:>9.2f}%")

    meilleur = max(resultats, key=lambda r: r["f1"])
    print(f"\nMeilleur modèle : {meilleur['nom']} — F1 {meilleur['f1']*100:.2f}%")