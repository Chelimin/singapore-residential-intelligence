
import getpass
import requests
import pandas as pd
from pathlib import Path

# ---------------------------------------------
# URA API CONFIGURATION
# ---------------------------------------------

BASE_URL = "https://eservice.ura.gov.sg/uraDataService"
TOKEN_URL = f"{BASE_URL}/insertNewToken/v1"
DATA_URL = f"{BASE_URL}/invokeUraDS/v1"

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_DIR / "data" / "property_transactions.csv"

# ---------------------------------------------
# GET ACCESS KEY SECURELY
# ---------------------------------------------

access_key = getpass.getpass(
    "Enter your URA Access Key (input will be hidden): "
)

if not access_key.strip():
    raise ValueError("No access key was entered.")

# ---------------------------------------------
# REQUEST DAILY TOKEN
# ---------------------------------------------

print("\nRequesting URA daily token...")

token_response = requests.get(
    TOKEN_URL,
    headers={
        "AccessKey": access_key,
        "User-Agent": "curl/8.7.1",
        "Accept": "application/json"
    },
    timeout=30
)

print("HTTP status:", token_response.status_code)
print("Response URL:", token_response.url)
print("Content-Type:", token_response.headers.get("Content-Type"))
print("Response preview:", repr(token_response.text[:1000]))

token_response.raise_for_status()

try:
    token_data = token_response.json()
except requests.exceptions.JSONDecodeError:
    raise RuntimeError(
        "URA did not return JSON. "
        "Check the HTTP status and response preview above."
    )

if token_data.get("Status") != "Success":
    raise RuntimeError(
        "URA token request failed: "
        + str(token_data.get("Message", "Unknown error"))
    )

token = token_data["Result"]
print("Daily token obtained successfully.")

# ---------------------------------------------
# DOWNLOAD ALL FOUR BATCHES
# ---------------------------------------------

all_records = []

for batch in range(1, 5):

    print(f"\nDownloading transaction batch {batch}...")

    response = requests.get(
        DATA_URL,
        params={
            "service": "PMI_Resi_Transaction",
            "batch": batch
        },
        headers={
            "AccessKey": access_key,
            "Token": token,
            "User-Agent": "curl/8.7.1",
            "Accept": "application/json"
        },
        timeout=120
    )

    response.raise_for_status()
    data = response.json()

    if data.get("Status") != "Success":
        raise RuntimeError(
            f"Batch {batch} failed: "
            + str(data.get("Message", "Unknown error"))
        )

    projects = data.get("Result", [])

    batch_count = 0

    # -----------------------------------------
    # EXPAND PROJECTS INTO INDIVIDUAL RECORDS
    # -----------------------------------------

    for project in projects:

        transactions = project.get("transaction", [])

        for transaction in transactions:

            record = {
                "project": project.get("project"),
                "street": project.get("street"),
                "market_segment": project.get("marketSegment"),
                "district": transaction.get("district"),
                "property_x": project.get("x"),
                "property_y": project.get("y"),
                "contract_date": transaction.get("contractDate"),
                "area_sqm": transaction.get("area"),
                "price": transaction.get("price"),
                "nett_price": transaction.get("nettPrice"),
                "property_type": transaction.get("propertyType"),
                "area_type": transaction.get("typeOfArea"),
                "tenure": transaction.get("tenure"),
                "floor_range": transaction.get("floorRange"),
                "type_of_sale": transaction.get("typeOfSale"),
                "no_of_units": transaction.get("noOfUnits"),
                "batch": batch
            }

            all_records.append(record)
            batch_count += 1

    print(
        f"Batch {batch} downloaded: "
        f"{batch_count:,} transaction records"
    )

# ---------------------------------------------
# CONVERT TO DATAFRAME
# ---------------------------------------------

df = pd.DataFrame(all_records)

if df.empty:
    raise RuntimeError(
        "URA returned no transaction records. "
        "Please check your API access."
    )

# ---------------------------------------------
# CLEAN NUMERIC FIELDS
# ---------------------------------------------

numeric_columns = [
    "area_sqm",
    "price",
    "nett_price",
    "no_of_units",
    "property_x",
    "property_y"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# ---------------------------------------------
# CONVERT CONTRACT DATE
# URA format: MMYY, e.g. 0726 = July 2026
# ---------------------------------------------

df["contract_date"] = pd.to_datetime(
    df["contract_date"],
    format="%m%y",
    errors="coerce"
)

df["quarter"] = (
    df["contract_date"].dt.to_period("Q").astype(str)
)

# ---------------------------------------------
# MAP SALE TYPES
# ---------------------------------------------

sale_type_mapping = {
    "1": "New Sale",
    "2": "Sub Sale",
    "3": "Resale"
}

df["type_of_sale"] = (
    df["type_of_sale"]
    .astype(str)
    .map(sale_type_mapping)
    .fillna(df["type_of_sale"].astype(str))
)

# ---------------------------------------------
# CALCULATE PSF
# 1 sqm = 10.7639 sqft
# ---------------------------------------------

SQM_TO_SQFT = 10.7639

df["area_sqft"] = df["area_sqm"] * SQM_TO_SQFT

df["psf"] = (
    df["price"] / df["area_sqft"]
)

# ---------------------------------------------
# SAVE CSV
# ---------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)

# ---------------------------------------------
# SUMMARY
# ---------------------------------------------

print("\n--------------------------------")
print("URA TRANSACTION DOWNLOAD COMPLETE")
print("--------------------------------")

print(f"Total records: {len(df):,}")

print(
    "Date range:",
    df["contract_date"].min(),
    "to",
    df["contract_date"].max()
)

print("\nRecords by market segment:")
print(df["market_segment"].value_counts(dropna=False))

print("\nRecords by sale type:")
print(df["type_of_sale"].value_counts(dropna=False))

print(f"\nCSV saved to: {OUTPUT_FILE}")
