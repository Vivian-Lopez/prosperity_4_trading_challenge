import json
from io import StringIO
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Change this to your file
# =========================

SUBMISSION_ID = 428206
INPUT_FILE = Path(f"submission_logs/{SUBMISSION_ID}/{SUBMISSION_ID}.json")
OUTPUT_FOLDER = Path("parsed_results")
OUTPUT_FOLDER.mkdir(exist_ok=True)


# =========================
# Load JSON
# =========================

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    result = json.load(file)

print("Round:", result.get("round"))
print("Status:", result.get("status"))
print("Profit:", result.get("profit"))


# =========================
# Parse embedded CSV logs
# =========================

def parse_embedded_csv(text: str) -> pd.DataFrame:
    if not text:
        return pd.DataFrame()

    return pd.read_csv(StringIO(text), sep=";")


activities = parse_embedded_csv(result.get("activitiesLog", ""))
graph = parse_embedded_csv(result.get("graphLog", ""))

activities.to_csv(OUTPUT_FOLDER / "activities.csv", index=False)
graph.to_csv(OUTPUT_FOLDER / "graph.csv", index=False)

print("\nActivities shape:", activities.shape)
print("Graph shape:", graph.shape)

print("\nActivities columns:")
print(list(activities.columns))

print("\nGraph columns:")
print(list(graph.columns))


# =========================
# Clean numeric columns
# =========================

def make_numeric_where_possible(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    for column in cleaned.columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="ignore")

    return cleaned


activities = make_numeric_where_possible(activities)
graph = make_numeric_where_possible(graph)


# =========================
# Quick previews
# =========================

print("\nActivities preview:")
print(activities.head())

print("\nGraph preview:")
print(graph.head())


# =========================
# Plot graphLog values
# =========================

if not graph.empty:
    x_column = graph.columns[0]

    for column in graph.columns[1:]:
        plt.figure(figsize=(12, 5))
        plt.plot(graph[x_column], graph[column])
        plt.title(f"{column} over {x_column}")
        plt.xlabel(x_column)
        plt.ylabel(column)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(OUTPUT_FOLDER / f"graph_{column}.png")
        plt.show()


# =========================
# Plot market mid prices
# =========================

required_market_columns = {
    "timestamp",
    "product",
    "bid_price_1",
    "ask_price_1",
}

if required_market_columns.issubset(set(activities.columns)):
    activities["mid_price"] = (
        activities["bid_price_1"] + activities["ask_price_1"]
    ) / 2

    for product, product_data in activities.groupby("product"):
        product_data = product_data.sort_values("timestamp")

        plt.figure(figsize=(12, 5))
        plt.plot(product_data["timestamp"], product_data["mid_price"])
        plt.title(f"{product} mid price")
        plt.xlabel("timestamp")
        plt.ylabel("mid price")
        plt.grid(True)
        plt.tight_layout()

        safe_product_name = str(product).replace("/", "_")
        plt.savefig(OUTPUT_FOLDER / f"mid_price_{safe_product_name}.png")
        plt.show()


# =========================
# Optional: inspect one product
# =========================

def inspect_product(product_name: str):
    product_data = activities[activities["product"] == product_name].copy()
    product_data = product_data.sort_values("timestamp")

    print(product_data.head())
    print(product_data.describe(include="all"))

    if "mid_price" not in product_data.columns:
        product_data["mid_price"] = (
            product_data["bid_price_1"] + product_data["ask_price_1"]
        ) / 2

    plt.figure(figsize=(12, 5))
    plt.plot(product_data["timestamp"], product_data["mid_price"])
    plt.title(f"{product_name} mid price")
    plt.xlabel("timestamp")
    plt.ylabel("mid price")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Example:
# inspect_product("VELVETFRUIT_EXTRACT")
# inspect_product("VEV_5000")