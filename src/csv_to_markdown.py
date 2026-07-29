import pandas as pd


csv_file = "results/tables/script_robustness.csv"
md_file = "results/tables/script_robustness.md"


df = pd.read_csv(csv_file)
print(df)

with open(md_file, "w", encoding="utf-8") as f:
    f.write(
        df.to_markdown(index=False)
    )

print("Markdown table generated!")