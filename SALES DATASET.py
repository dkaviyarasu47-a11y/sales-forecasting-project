"""
Amazon Sales Dataset EDA  (extracted & cleaned from amazon-sales-dataset-eda.ipynb)

Usage:
    python amazon_sales_eda.py path/to/amazon.csv
    (default path: ./amazon.csv)

Outputs: printed summaries + PNG charts saved in ./eda_output/
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # remove this line if you want pop-up windows
import matplotlib.pyplot as plt
import seaborn as sns

CSV = sys.argv[1] if len(sys.argv) > 1 else "amazon.csv"
OUT = "eda_output"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.max_columns", None)

def save(name):
    plt.tight_layout(); plt.savefig(f"{OUT}/{name}.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(CSV)
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(df.head())
df.info()

# ---------------------------------------------------------------- 2. Clean types
for col in ["discounted_price", "actual_price"]:
    df[col] = df[col].str.replace("₹", "", regex=False).str.replace(",", "", regex=False).astype(float)

df["discount_percentage"] = df["discount_percentage"].str.replace("%", "", regex=False).astype(float) / 100

# One row has rating "|" (original author looked it up on amazon.in -> 3.9)
df["rating"] = df["rating"].str.replace("|", "3.9", regex=False).astype(float)
df["rating_count"] = df["rating_count"].str.replace(",", "", regex=False).astype(float)

print(df.describe())

# ---------------------------------------------------------------- 3. Missing values
print("\nMissing values:\n", df.isnull().sum().sort_values(ascending=False))
plt.figure(figsize=(22, 10))
sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap="viridis")
save("fig1_missing_heatmap")

df["rating_count"] = df["rating_count"].fillna(df["rating_count"].median())

# ---------------------------------------------------------------- 4. Duplicates
print("\nAny duplicate rows?", df.duplicated().any())

# ---------------------------------------------------------------- 5. Visuals
plt.scatter(df["actual_price"], df["rating"])
plt.xlabel("Actual price"); plt.ylabel("Rating"); save("scatter_price_rating")

plt.hist(df["actual_price"], bins=30)
plt.xlabel("Actual price"); plt.ylabel("Frequency"); save("hist_actual_price")

# Correlation on numeric columns only (the notebook label-encoded text columns first,
# which makes the correlations meaningless)
num = df.select_dtypes("number")
for method in ("pearson", "spearman"):
    plt.figure(figsize=(7, 6))
    sns.heatmap(num.corr(method=method), annot=True, cmap="coolwarm")
    plt.title(f"Correlation ({method})"); save(f"corr_{method}")

# ---------------------------------------------------------------- 6. Q&A from the notebook
# Q1 / Q9: average rating per category
avg_rating = df.groupby("category")["rating"].mean().sort_values(ascending=False)
print("\nTop 5 categories by average rating:\n", avg_rating.head(5).round(2))

# Q2: top-10 most-reviewed products per category
top_reviewed = (df.sort_values("rating_count", ascending=False)
                  .groupby("category").head(10))
print("\nMost-reviewed products per category (sample):\n",
      top_reviewed[["category", "product_name", "rating_count", "rating"]].head(15))

# Q3: discounted vs actual price
df[["discounted_price", "actual_price"]].hist(bins=30)
save("hist_discounted_vs_actual")
# Recompute discount % (as a percent) from prices, as the notebook does
df["discount_percentage"] = (df["actual_price"] - df["discounted_price"]) / df["actual_price"] * 100
print("\nDiscount % summary:\n", df["discount_percentage"].describe())

# Q4: average discount per category (top 15 for a readable chart)
avg_disc = df.groupby("category")["discount_percentage"].mean().sort_values(ascending=False)
print("\nAverage discount by category:\n", avg_disc.head(15).round(2))
avg_disc.head(15).plot(kind="barh", figsize=(10, 6)).invert_yaxis()
plt.xlabel("Avg discount %"); save("avg_discount_top15")

# Q5: most common product names
print("\nMost common product names:\n", df["product_name"].value_counts().head(10))

# Q6: popular keywords in product names
words = (df["product_name"].astype(str).str.lower().str.split().explode())
words = words[words.str.isalpha()]
print("\nTop keywords:\n", words.value_counts().head(10))

# Q7: review sentiment (needs: pip install textblob)
try:
    from textblob import TextBlob
    df["sentiment"] = df["review_content"].astype(str).apply(lambda t: TextBlob(t).sentiment.polarity)
    print("\nMost negative reviews:\n",
          df.sort_values("sentiment")[["product_id", "review_content", "sentiment"]].head(10))
    print("\nMost positive reviews:\n",
          df.sort_values("sentiment", ascending=False)[["product_id", "review_content", "sentiment"]].head(10))
except ImportError:
    print("\n(textblob not installed – skipping sentiment. Run: pip install textblob)")

# Q8: discounted price vs rating
print(f"\nCorr(discounted_price, rating) = {df['discounted_price'].corr(df['rating']):.2f}")

print(f"\nDone. Charts saved in ./{OUT}/")