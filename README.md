# 📊 Exploratory Data Analysis | CodeAlpha Task 2

Analysis of 1000 books scraped from books.toscrape.com (practice data).

## Analysis
Data quality, price, rating, category, series vs other books, hypothesis tests and best value books.

## Findings
- No price outliers (IQR method)
- No significant relationship between rating and price (p = 0.356)
- 219 books have placeholder categories

![Charts](eda_output/eda_charts.png)

## Run
    pip install -r requirements.txt
    python 2_eda.py
