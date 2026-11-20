
import getpass
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

BASE_URL = "https://eservice.ura.gov.sg/uraDataService"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = DATA_DIR / "developer_sales.csv"

HEADERS_BASE = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json, text/plain, */*"
}


# --------------------------------------------------
# 2. GET URA ACCESS KEY AND TOKEN
# --------------------------------------------------

access_key = getpass.getpass("Enter your URA Access Key: ")

headers = {
    **HEADERS_BASE,
    "AccessKey": access_key
}

print("Requesting URA API token...")

token_response = requests.get(
    f"{BASE_URL}/insertNewToken/v1",
    headers=headers,
    timeout=30
)

token_response.raise_for_status()
token_data = token_response.json()

if token_data.get("Status") != "Success":
    raise RuntimeError(f"Token request failed: {token_data}")

token = token_data["Result"]

print("Token obtained successfully.")


# --------------------------------------------------
# 3. DOWNLOAD MONTHLY DEVELOPER SALES DATA
# --------------------------------------------------

api_headers = {
    **HEADERS_BASE,
    "AccessKey": access_key,
    "Token": token
}

# Retrieve the latest 36 months, including the current month.
current_month = pd.Timestamp.today().to_period("M")
months = pd.period_range(
    end=current_month,
    periods=36,
    freq="M"
)

all_records = []

for month in months:

    # URA format: MMYY, e.g. November 2026 = 1126
    ref_period = month.strftime("%m%y")

    print(f"Downloading {ref_period}...")

    url = f"{BASE_URL}/invokeUraDS/v1"

    params = {
        "service": "PMI_Resi_Developer_Sales",
        "refPeriod": ref_period
    }

    response = requests.get(
        url,
        headers=api_headers,
        params=params,
        timeout=60
    )

    response.raise_for_status()
    data = response.json()

    if data.get("Status") != "Success":
        print(f"Warning: API did not return success for {ref_period}")
        print(data.get("Message", "No message supplied"))
        continue

    projects = data.get("Result", [])

    for project in projects:

        monthly_sales = project.get("developerSales", [])

        for sale in monthly_sales:

            record = {
                "project": project.get("project"),
                "street": project.get("street"),
                "developer": project.get("developer"),
                "market_segment": project.get("marketSegment"),
                "district": project.get("district"),
                "property_type": project.get("propertyType"),
                "ref_period": sale.get("refPeriod"),
                "median_psf": sale.get("medianPrice"),
                "lowest_psf": sale.get("lowestPrice"),
                "highest_psf": sale.get("highestPrice"),
                "total_project_units": sale.get("unitsAvail"),
                "launched_to_date": sale.get("launchedToDate"),
                "sold_to_date": sale.get("soldToDate"),
                "launched_in_month": sale.get("launchedInMonth"),
                "sold_in_month": sale.get("soldInMonth")
            }

            all_records.append(record)


# --------------------------------------------------
# 4. CONVERT TO DATAFRAME
# --------------------------------------------------

df = pd.DataFrame(all_records)

if df.empty:
    raise RuntimeError(
        "No developer-sales records were returned. "
        "Check your API access and the response."
    )

numeric_columns = [
    "median_psf",
    "lowest_psf",
    "highest_psf",
    "total_project_units",
    "launched_to_date",
    "sold_to_date",
    "launched_in_month",
    "sold_in_month"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Convert MMYY to a monthly date
df["month"] = pd.to_datetime(
    df["ref_period"],
    format="%m%y",
    errors="coerce"
)

# Estimate launched but unsold units.
df["launched_unsold_units"] = (
    df["launched_to_date"] - df["sold_to_date"]
)

# Avoid negative values caused by inconsistent records.
df["launched_unsold_units"] = (
    df["launched_unsold_units"].clip(lower=0)
)

# Remove exact duplicate records, if any.
df = df.drop_duplicates()

# Sort by project and month
df = df.sort_values(
    ["project", "month"]
).reset_index(drop=True)


# --------------------------------------------------
# 5. SAVE DATA
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nDownload completed.")
print(f"Records downloaded: {len(df):,}")
print(f"Projects covered: {df['project'].nunique():,}")
print(
    f"Date range: {df['month'].min():%b %Y} "
    f"to {df['month'].max():%b %Y}"
)
print(f"Saved to: {OUTPUT_FILE}")
