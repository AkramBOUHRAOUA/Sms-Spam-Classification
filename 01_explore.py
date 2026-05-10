import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# on charge le dataset
df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)


# proportion de spam vs ham
counts = df["label"].value_counts()
print(f"\n Distribution des classes ")
print(counts)
print(f"\nProportion de spam : {counts['spam'] / len(df) * 100:.1f}%")
print(f"Proportion de ham  : {counts['ham']  / len(df) * 100:.1f}%")


# Stats sur la longueur des messages
df["nb_caracteres"] = df["message"].str.len()
df["nb_mots"]       = df["message"].str.split().str.len()




# Tracer les graphiques
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Exploration du dataset SMS Spam Collection", fontsize=13, fontweight="bold")

# Graph 1
colors = ["#2ecc71", "#e74c3c"]
axes[0].bar(counts.index, counts.values, color=colors, width=0.5)
axes[0].set_title("Distribution des classes")
axes[0].set_ylabel("Nombre de messages")
for i, (label, val) in enumerate(zip(counts.index, counts.values)):
    axes[0].text(i, val + 30, str(val), ha="center", fontweight="bold")
axes[0].set_ylim(0, max(counts.values) * 1.15)

# Graph2
for label, color in zip(["ham", "spam"], colors):
    subset = df[df["label"] == label]["nb_caracteres"]
    axes[1].hist(subset, bins=40, alpha=0.6, label=label, color=color)
axes[1].set_title("Longueur des messages (caractères)")
axes[1].set_xlabel("Nombre de caractères")
axes[1].set_ylabel("Fréquence")
axes[1].legend()

# graph3 
for label, color in zip(["ham", "spam"], colors):
    subset = df[df["label"] == label]["nb_mots"]
    axes[2].hist(subset, bins=30, alpha=0.6, label=label, color=color)
axes[2].set_title("Longueur des messages (mots)")
axes[2].set_xlabel("Nombre de mots")
axes[2].set_ylabel("Fréquence")
axes[2].legend()

plt.tight_layout()
plt.savefig("data/exploration.png", dpi=150, bbox_inches="tight")
plt.show()
