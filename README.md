# Projet TAL — Classification SPAM SMS
Réalisé par : Bouhraoua Akram/Ounane Akram/Tahraoui Ariles

Projet L3 Informatique — TAL

## Description

Prototype de classification automatique de SMS en deux catégories : **SPAM** ou **HAM** (message légitime).

**Tâche** : Étant donné un SMS en anglais, prédire s'il s'agit d'un spam ou non.  
**Dataset** : [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — 5 572 SMS annotés (UCI ML Repository)

## Structure du projet

```
spam-classifier/
├── data/
│   └── SMSSpamCollection     ← dataset 
├── download_data.py          ← téléchargement automatique du dataset
├── 01_explore.py             ← analyse exploratoire + visualisations
├── preprocess.py             ← nettoyage NLP + vectorisation 
├── 03_train_evaluate.py      ← entraînement comparatif des classifieurs
├── classifier.py             ← prototype final 
└── README.md
```


## Utilisation

### 1. Télécharger le dataset
```bash
python download_data.py
```

### 2. Explorer les données
```bash
python 01_explore.py
```

### 3. Tester le prétraitement
```bash
python 02_preprocess.py
```

### 4. Comparer les classifieurs
```bash
python 03_train_evaluate.py
```

### 5. Prototype final — entraîner et tester
```bash
python classifier.py
```

### 6. Prédire un message précis
```bash
python classifier.py "Free prize, call now to claim your reward!"
```

## Pipeline Nettoyage

1. **Nettoyage** : mise en minuscules, suppression des URLs/numéros, suppression des caractères spéciaux
2. **Tokenisation** : découpage en mots
3. **Suppression des stopwords** : mots vides anglais
4. **Stemming** : réduction des mots à leur racine 
5. **Vectorisation TF-IDF** : représentation numérique avec bigrammes 

## Classifieurs évalués

| Modèle                | Bibliothèque      
|-----------------------|-------------------
| Naive Bayes           | scikit-learn      
| Régression logistique | scikit-learn      
| SVM linéaire          | scikit-learn      

## Métriques d'évaluation
  
On privilégie le **F1-score sur la classe SPAM** et on surveille les faux positifs (SMS légitimes bloqués).

## Résultats obtenus


| Modèle                | Accuracy | F1-score spam |
|-----------------------|----------|---------------|
| Naive Bayes           |    97,58%|     90,18%    |
| Régression logistique |    97,58%|     90,18%    |
| SVM linéaire          |    98,39%|     93,75%    |

## Limitations connues

- Le dataset est uniquement en **anglais** : le prétraitement (stopwords, stemmer) n'est pas adapté au français
- Les messages très courts sont difficiles à classifier
- Le stemming peut nuire à la précision sur certains mots rares
- Pas de gestion des SMS avec emojis ou abréviations SMS ("u", "ur", "lol"...), le dataset est ancien et donc pas forcément adapté.


