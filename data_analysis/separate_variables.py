import os
import pandas as pd


data_path = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"

df = pd.read_csv(
    data_path,
    index_col=-1,
    parse_dates=[-1],
    dayfirst=False
)

df.columns = df.columns.str.strip()

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())


output_dir = "values_per_variable"
os.makedirs(output_dir, exist_ok=True)
print(f"Writing values of each variable to: {output_dir}")

for idx, col in enumerate(df.columns):
    file_path = os.path.join(output_dir, f"{idx}_{col}.txt")

    with open(file_path, "w") as f:
        for value in df[col].values:
            f.write(f"{value}\n")

    print(f"Written: {file_path}")


print("\nEach variable written in a separate txt.")
