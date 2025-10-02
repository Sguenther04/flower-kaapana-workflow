import csv
import os
import pandas as pd

def append_csv_row(path: str, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            w.writeheader()
        w.writerow(row)

def make_format_wide(in_csv: str, out_csv: str, decimals: int = 4, agg: str = "last", sep: str = ";"):
    df = pd.read_csv(in_csv)
    df["round"] = pd.to_numeric(df["round"], errors="coerce").astype("Int64")
    metric_cols = [c for c in df.columns if c not in ("round", "run_id")]
    long_df = df.melt(id_vars="round", value_vars=metric_cols,
                      var_name="metric", value_name="value").dropna()
    wide = (
        long_df.pivot_table(index="metric", columns="round", values="value", aggfunc=agg)
               .sort_index(axis=0).sort_index(axis=1)
               .round(decimals)
    )
    wide.columns = wide.columns.astype(int)
    # 4 Nachkommastellen + deutsches Trennzeichen
    wide.to_csv(out_csv, sep=sep, float_format="%.4f")
    return wide