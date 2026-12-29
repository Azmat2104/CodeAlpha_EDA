"""
CodeAlpha Task 2: Exploratory Data Analysis of 1000 books

Sections: data quality, price, rating, category, title length,
hypothesis tests, best value books, charts and report.
Run: python 2_eda.py   (books.csv same folder mein honi chahiye)
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats

OUTPUT = "eda_output"
PLACEHOLDERS = ["Default", "Add a comment"]
report = []


def show(*items):
    """Screen par print karo aur report ke liye save rakho."""
    text = " ".join(str(item) for item in items)
    print(text)
    report.append(text)


def heading(title):
    show("\n" + "=" * 60)
    show(title.upper())
    show("=" * 60)


def load_data():
    df = pd.read_csv("books.csv")
    # Naye columns (feature engineering)
    df["title_length"] = df["title"].str.len()
    df["price_band"] = pd.cut(df["price_gbp"], bins=[0, 20, 35, 50, 100],
                              labels=["Budget", "Standard", "Premium", "Luxury"])
    df["is_series"] = df["title"].str.contains("#", regex=False)
    return df


def data_quality(df):
    heading("1. Data quality check")
    show("Rows:", len(df), "| Columns:", df.shape[1])
    show("Missing values:", df.isnull().sum().sum())
    show("Duplicate rows:", df.duplicated().sum())
    show("Repeated titles:", df["title"].duplicated().sum())
    show("Placeholder category books:", df["category"].isin(PLACEHOLDERS).sum())


def price_analysis(df):
    heading("2. Price analysis")
    price = df["price_gbp"]
    show(price.describe().round(2).to_string())
    q1, q3 = price.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = (price < q1 - 1.5 * iqr) | (price > q3 + 1.5 * iqr)
    show("Outliers (IQR):", outliers.sum())
    show("Skewness:", round(price.skew(), 3))
    show("\nBooks in each price band:")
    show(df["price_band"].value_counts().sort_index().to_string())


def rating_analysis(df):
    heading("3. Rating analysis")
    show(df["rating"].value_counts().sort_index().to_string())
    show("Average rating:", round(df["rating"].mean(), 2))
    show("5-star books (%):", round((df["rating"] == 5).mean() * 100, 1))


def category_analysis(df):
    heading("4. Category analysis (placeholders hata kar)")
    clean = df[~df["category"].isin(PLACEHOLDERS)]
    summary = clean.groupby("category").agg(
        books=("title", "count"),
        avg_price=("price_gbp", "mean"),
        avg_rating=("rating", "mean"),
    ).round(2)
    popular = summary[summary["books"] >= 10]  # chhoti categories mislead karti hain
    show("Sabse badi 10 categories:")
    show(summary.nlargest(10, "books").to_string())
    show("\nSabse mehengi 5 (kam se kam 10 books):")
    show(popular.nlargest(5, "avg_price").to_string())
    show("\nSabse achhi rating wali 5 (kam se kam 10 books):")
    show(popular.nlargest(5, "avg_rating").to_string())
    return summary


def series_analysis(df):
    heading("5. Series vs other books")
    table = df.groupby("is_series")[["price_gbp", "rating", "title_length"]].mean()
    table.index = table.index.map({False: "Other", True: "Series (#)"})
    show(table.round(2).to_string())


def hypothesis_tests(df):
    heading("6. Hypothesis tests (significance level 0.05)")

    def result(name, p_value):
        verdict = "Significant" if p_value < 0.05 else "Not significant"
        show(f"{name}: p-value = {p_value:.3f} -> {verdict}")

    result("Rating vs price (Spearman)",
           stats.spearmanr(df["rating"], df["price_gbp"]).pvalue)
    result("Title length vs price (Spearman)",
           stats.spearmanr(df["title_length"], df["price_gbp"]).pvalue)
    groups = [group["price_gbp"] for _, group in df.groupby("rating")]
    result("Price across 5 ratings (Kruskal-Wallis)", stats.kruskal(*groups).pvalue)


def best_value(df):
    heading("7. Best value books (5 star, sabse sasti)")
    books = df[df["rating"] == 5].nsmallest(10, "price_gbp")
    books = books[["title", "category", "price_gbp"]]
    show(books.to_string(index=False))
    books.to_csv(f"{OUTPUT}/best_value_books.csv", index=False)


def make_charts(df):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    sns.kdeplot(df["price_gbp"], fill=True, ax=ax[0, 0])
    ax[0, 0].set_title("Price density")

    df["price_band"].value_counts().sort_index().plot(
        kind="pie", autopct="%1.1f%%", ax=ax[0, 1])
    ax[0, 1].set(title="Price bands", ylabel="")

    table = pd.crosstab(df["price_band"], df["rating"])
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=ax[1, 0])
    ax[1, 0].set_title("Price band vs rating")

    corr = df[["price_gbp", "rating", "title_length"]].corr(method="spearman")
    sns.heatmap(corr, annot=True, vmin=-1, vmax=1, cmap="coolwarm", ax=ax[1, 1])
    ax[1, 1].set_title("Correlation matrix")

    fig.tight_layout()
    fig.savefig(f"{OUTPUT}/eda_charts.png", dpi=150)


def main():
    os.makedirs(OUTPUT, exist_ok=True)
    df = load_data()
    data_quality(df)
    price_analysis(df)
    rating_analysis(df)
    summary = category_analysis(df)
    series_analysis(df)
    hypothesis_tests(df)
    best_value(df)
    make_charts(df)
    summary.to_csv(f"{OUTPUT}/category_summary.csv")
    with open(f"{OUTPUT}/eda_report.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(report))
    print(f"\nDone! Saari files '{OUTPUT}' folder mein save ho gayi.")


if __name__ == "__main__":
    main()
