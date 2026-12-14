# King County House Sales Analysis (WA)

Exploratory data analysis and statistical testing of 21,613 residential home sales in King County, Washington (May 2014 to May 2015), using the public Kaggle King County House Sales dataset.

## Dataset and Cleaning

- **Raw records:** 21,613 sales across 21 columns (`data/kc_house_data.csv`), zero missing values, zero exact duplicate rows, and 177 repeat property IDs representing homes sold more than once during the period.
- **Removed anomalies (17 rows):**
  - 1 data-entry typo listing **33 bedrooms** in a 1,620 sqft house sold for $640,000 (`id = 2402100895`).
  - 16 records with **0 bedrooms** or **0 bathrooms**.
- **Cleaned sample:** **21,596 sales** across 70 ZIP codes.
- **Handling skewed prices:** High-end sales (up to $7.70M) are legitimate luxury homes (grade 11 to 13, 8,000 to 12,050 sqft), so they are kept in the dataset. Because prices are heavily right-skewed, all comparisons report **medians** alongside means and use **two-sided Mann-Whitney U tests** (plus Welch's t-tests) rather than relying on averages alone.

---

## Key Findings

### 1. Waterfront Effect
Waterfront homes make up 0.75% of all sales (`n = 163` vs. `21,433` non-waterfront) and sell for **3.11x** the median price ($1,400,000 vs. $450,000; Mann-Whitney U `p = 3.34e-64`).

Part of that gap comes from property size and quality: waterfront homes have 49% more living space (median 2,850 vs. 1,910 sqft), 2.29x larger lots (17,342 vs. 7,589 sqft), and a higher King County grade (median 9 vs. 7). Even after controlling for size, buyers still pay **2.13x** more per square foot ($519 vs. $244/sqft; `p = 3.01e-64`), and that premium holds across every bedroom count from 1 to 6 bedrooms.

![Waterfront Premium Analysis](outputs/figures/01_waterfront_premium.png)

### 2. Build Year Influence
The overall rank correlation between `yr_built` and `price` is weak (`Spearman rho = +0.102`) because prices follow a **U-shaped curve** across decades:

- **Pre-1930 homes (1900s to 1920s)** reach median prices of $511,500 to $550,000 and the highest price per square foot ($333 to $351/sqft) despite modest floor plans (~1,610 sqft), reflecting established central Seattle neighborhoods.
- **Mid-century homes (1940s to 1960s)** form the lowest-priced tier ($380,000 to $400,000 median).
- **Modern homes (1990s to 2010s)** rise back to $487,388 to $539,950 median, mainly because floor plans are roughly 50% larger (2,310 to 2,450 sqft), while price per square foot stays moderate ($216 to $238/sqft).

![Build Decade Price and Size Trends](outputs/figures/02_build_decade_trends.png)

### 3. Renovation Impact
Only 914 homes in the cleaned dataset (4.2%) have a recorded renovation year, with a median time of **54 years** between construction and renovation (mean 56.3 years).

| Segment | Renovated (n) | Not Renovated (n) | Median Price (Renovated vs. Not) | Diff | Mann-Whitney U p |
|---|---:|---:|---|---:|---:|
| Non-Waterfront (All) | 872 | 20,561 | $589,000 vs. $445,500 | +32.2% | 3.69e-42 |
| Non-Waterfront (Pre-1970) | 793 | 9,152 | $585,000 vs. $415,000 | +41.0% | 2.92e-56 |
| Waterfront (All) | 42 | 121 | $1,280,000 vs. $1,575,000 | -18.7% | 0.39 (n.s.) |
| Waterfront (Pre-1970) | 35 | 62 | $1,175,000 vs. $949,975 | +23.7% | 0.34 (n.s.) |

- **Non-waterfront homes** show a large, statistically significant renovation premium (+32.2% overall, +41.0% among pre-1970 homes, and +21.2% in $/sqft overall).
- **Waterfront homes** look cheaper when renovated in the unadjusted numbers, but two checks explain that pattern: the difference is **not statistically significant** (`p = 0.39`, small sample `n = 42`), and renovated waterfront homes were built **25 years earlier** on average (median 1942 vs. 1967) with slightly lower grade (mean 8.52 vs. 8.86). Restricting the comparison to pre-1970 waterfront homes flips the median difference to +23.7% ($1.18M vs. $950k), though it remains non-significant (`p = 0.34`) given the small sample.

![Renovation Impact and Timing](outputs/figures/03_renovation_impact.png)

### 4. Price by Postal Code and Core Price Drivers
Across King County's 70 ZIP codes, median sale prices span an **8.1x** range:

- **Most expensive:** `98039` Medina ($1,892,500 median, $565/sqft), `98004` Bellevue ($1,150,000, $457/sqft), `98040` Mercer Island ($993,750, $376/sqft), and `98112` Seattle ($915,000, $424/sqft).
- **Most affordable:** `98002` Auburn ($235,000, $147/sqft), `98168` Burien/Tukwila ($235,000, $165/sqft), `98032` Kent ($249,000, $146/sqft), and `98001` Auburn ($260,000, $147/sqft).

![ZIP Code Affordability Comparison](outputs/figures/04_zipcode_affordability.png)

Looking at all features together, **King County construction grade** (`Spearman rho = 0.66`), **living area** (`rho = 0.64`, `Pearson r = 0.70`), and **northern latitude** (`rho = 0.46`, reflecting the North-South Seattle/Eastside price gradient) are the strongest predictors of sale price.

![Spatial Price Distribution and Drivers](outputs/figures/05_king_county_spatial_map.png)

---

## Repository Structure

```text
Python-House-properties/
├── data/
│   └── kc_house_data.csv              # Raw Kaggle dataset (21,613 rows)
├── notebooks/
│   └── house_market_eda.ipynb         # Full executed EDA notebook with statistical tests
├── scripts/
│   └── export_figures.py              # Reproducible script for all 5 charts + Folium map
├── outputs/
│   ├── figures/                       # 5 dark-mode 16:9 PNG charts (1920x1080)
│   └── maps/
│       └── top_20_properties_map.html # Interactive Folium map of top 20 properties by price
├── column_names.md                    # Data dictionary
├── requirements.txt                   # Pinned Python dependencies
└── README.md
```

## How to Run Locally

```bash
pip install -r requirements.txt

# Regenerate all 5 figures and the interactive Folium map
python scripts/export_figures.py
```

Open `notebooks/house_market_eda.ipynb` in Jupyter or VS Code to inspect every calculation, table, and test, or open `outputs/maps/top_20_properties_map.html` in a browser to explore the top 20 highest-priced listings interactively.
