# --- 1. Import libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 2. Load data ---
# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min.csv', index_col=-1)


np.set_printoptions(suppress=True)
pd.set_option("display.max_rows", None)     # show all rows
pd.set_option("display.max_columns", None)  # show all columns
pd.set_option("display.width", None)        # auto-detect console width
pd.set_option("display.max_colwidth", None) # show full content in each cell


print("\n🔹 Descriptive Statistics:\n", df.describe(include='all').transpose().round(3))


print(df.iloc[:200, 0].values)
exit()

col_idx = 0
series = df.iloc[:, :1]

# plot the series
# plt.figure(figsize=(12, 5))
plt.plot(series, label=f"Column {col_idx}")
plt.title(f"Time Series Plot of column {col_idx}")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.show()


exit()



# --- 3. Basic info ---
print("🔹 Shape:", df.shape)
print("\n🔹 Data Types:\n", df.dtypes)
print("\n🔹 Missing Values:\n", df.isnull().sum())
print("\n🔹 Descriptive Statistics:\n", df.describe(include='all'))

# --- 4. First few rows ---
print("\n🔹 First 5 rows:\n", df.head())

# --- 5. Correlation table ---
# print("\n🔹 Correlation matrix:\n", df.corr(numeric_only=True))

# --- 6. Plots ---

## (a) Histograms for numeric columns
df.hist(bins=30, figsize=(12,8))
plt.suptitle("Histograms of numeric variables")
plt.show()

## (b) Boxplots to check outliers
for col in df.select_dtypes(include=np.number).columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()

## (c) Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()



## (d) Pairplot (for smaller datasets)
if df.shape[1] <= 6:  # avoid huge pairplots
    sns.pairplot(df.dropna())
    plt.show()

# --- 7. Time series plots (if you have a date column) ---
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df.plot(figsize=(12,6), title="Time Series Plot")
    plt.show()

# --- 8. Categorical analysis ---
for col in df.select_dtypes(include='object').columns:
    plt.figure(figsize=(8,4))
    sns.countplot(y=col, data=df, order=df[col].value_counts().index)
    plt.title(f"Countplot of {col}")
    plt.show()
