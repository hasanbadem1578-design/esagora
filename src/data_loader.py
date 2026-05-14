import ast
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


def load_events() -> pd.DataFrame:
    df = pd.read_excel(DATA_DIR / "events.xlsx")
    df.columns = df.columns.str.strip()

    # Normalize tags to Python list
    def parse_tags(val):
        if isinstance(val, list):
            return val
        try:
            return ast.literal_eval(str(val))
        except Exception:
            return []

    df["tags"] = df["tags"].apply(parse_tags)
    df["tags_str"] = df["tags"].apply(lambda t: " ".join(t))

    # Clean text columns
    for col in ("eventName", "description", "location"):
        df[col] = df[col].fillna("").astype(str).str.encode("utf-8", errors="ignore").str.decode("utf-8")

    return df.set_index("eventId")


def load_users() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "users.csv")
    df.columns = df.columns.str.strip()

    def parse_ids(val):
        if isinstance(val, list):
            return val
        try:
            return ast.literal_eval(str(val))
        except Exception:
            return []

    df["liked"] = df["Liked Events"].apply(parse_ids)
    df["disliked"] = df["Disliked Events"].apply(parse_ids)
    return df.rename(columns={"User": "userId"}).set_index("userId")
