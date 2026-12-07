from pathlib import Path
import pandas as pd


RAW_DATA_PATH = Path("sales.csv")
CLEAN_DATA_PATH = Path("data/sales_clean.csv")


def prepare_sales_data(
    raw_path: Path | str = RAW_DATA_PATH,
    clean_path: Path | str = CLEAN_DATA_PATH,
) -> pd.DataFrame:
    """Read raw sales.csv, clean and enrich it, and save with ';' sep and ',' decimal."""
    raw_path = Path(raw_path)
    clean_path = Path(clean_path)

    df = pd.read_csv(raw_path, encoding="utf-8")

    # Convert date column to datetime
    df["data"] = pd.to_datetime(df["data"], errors="coerce")

    # Standardize status (strip whitespace, lowercase, normalize accent)
    df["status"] = (
        df["status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("concluído", "concluido", regex=False)
    )

    # Remove duplicate orders
    df = df.drop_duplicates(subset=["pedido_id"]).reset_index(drop=True)

    # Create revenue column
    df["receita"] = df["quantidade"] * df["preco_unitario"]

    # Save cleaned dataset with ';' separator and ',' decimal
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, sep=";", decimal=",", index=False, encoding="utf-8")

    return df


def load_clean_data(clean_path: Path | str = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Load cleaned sales data using ';' separator and ',' decimal."""
    clean_path = Path(clean_path)
    if not clean_path.exists():
        return prepare_sales_data(clean_path=clean_path)

    return pd.read_csv(
        clean_path,
        sep=";",
        decimal=",",
        parse_dates=["data"],
        encoding="utf-8",
    )


if __name__ == "__main__":
    cleaned = prepare_sales_data()
    print(f"Dados limpos salvos em {CLEAN_DATA_PATH} ({len(cleaned)} linhas).")
