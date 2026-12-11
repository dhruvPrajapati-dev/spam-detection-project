
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import re

# =====================================
# 1. LOAD DATASET
# =====================================

df = pd.read_csv("spam_email_dataset.csv", encoding="ISO-8859-1")

df = df.dropna(subset=["Subject", "Body", "Spam Label"]).copy()

df["Spam Label"] = df["Spam Label"].astype(int)

df["Category"] = df["Spam Label"].map({
    0: "Ham",
    1: "Spam"
})

# Combine subject and body
df["Message"] = df["Subject"].astype(str) + " " + df["Body"].astype(str)

df["Message_Length"] = df["Message"].apply(len)

sns.set_theme(style="whitegrid")

print("Dataset shape:", df.shape)
print("\nCategory distribution:")
print(df["Category"].value_counts())

# =====================================
# 2. SPAM VS HAM DISTRIBUTION
# =====================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Category",
    hue="Category",
    palette="Set2",
    legend=False
)

plt.title("Spam vs Ham Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.show()

# =====================================
# 3. SPAM VS HAM PIE CHART
# =====================================

category_counts = df["Category"].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    category_counts,
    labels=category_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Email Category Percentage")
plt.tight_layout()
plt.show()

# =====================================
# 4. EMAIL LENGTH DISTRIBUTION
# =====================================

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="Message_Length",
    hue="Category",
    bins=35,
    kde=True
)

plt.title("Email Length Distribution")
plt.xlabel("Characters")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# =====================================
# 5. SUBJECT LENGTH ANALYSIS
# =====================================

df["Subject_Length"] = df["Subject"].apply(len)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Category",
    y="Subject_Length",
    hue="Category",
    palette="Set2",
    legend=False
)

plt.title("Subject Length by Category")
plt.xlabel("Email Category")
plt.ylabel("Subject Length")
plt.tight_layout()
plt.show()

# =====================================
# 6. BODY LENGTH ANALYSIS
# =====================================

df["Body_Length"] = df["Body"].apply(len)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Category",
    y="Body_Length",
    hue="Category",
    palette="Set2",
    legend=False
)

plt.title("Email Body Length by Category")
plt.xlabel("Email Category")
plt.ylabel("Body Length")
plt.tight_layout()
plt.show()

# =====================================
# 7. WORD CLOUD
# =====================================

for category in ["Spam", "Ham"]:

    text = " ".join(
        df.loc[df["Category"] == category, "Message"]
    )

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        max_words=100,
        collocations=False
    ).generate(text)

    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"{category} Email Word Cloud")
    plt.show()

# =====================================
# 8. TOP FREQUENT WORDS
# =====================================

def get_common_words(text, top_n=15):

    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())

    stopwords = {
        "the", "is", "a", "an", "to", "and",
        "in", "for", "you", "your", "of",
        "on", "it", "me", "my", "are",
        "be", "this", "that", "with", "we"
    }

    words = [w for w in words if w not in stopwords]

    return Counter(words).most_common(top_n)


for category in ["Spam", "Ham"]:

    text = " ".join(
        df.loc[df["Category"] == category, "Message"]
    )

    common_words = get_common_words(text)

    words, counts = zip(*common_words)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=list(counts),
        y=list(words),
        hue=list(words),
        palette="viridis",
        legend=False
    )

    plt.title(f"Top 15 Words in {category} Emails")
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.tight_layout()
    plt.show()

print("\nAll visualizations completed!")
