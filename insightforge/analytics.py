import pandas as pd
from dataclasses import dataclass

@dataclass
class SalesStats:
    overall: dict
    by_year: pd.DataFrame
    by_product: pd.DataFrame
    by_region: pd.DataFrame
    by_gender: pd.DataFrame
    satisfaction_by_product: pd.DataFrame
    satisfaction_by_region: pd.DataFrame

def compute_sales_stats(df: pd.DataFrame) -> SalesStats:
    overall = {
        "rows": int(len(df)),
        "date_min": df["Date"].min(),
        "date_max": df["Date"].max(),
        "sales_mean": float(df["Sales"].mean()),
        "sales_median": float(df["Sales"].median()),
        "sales_std": float(df["Sales"].std()),
        "sales_min": float(df["Sales"].min()),
        "sales_max": float(df["Sales"].max()),
        "age_mean": float(df["Customer_Age"].mean()),
        "satisfaction_mean": float(df["Customer_Satisfaction"].mean()),
    }

    by_year = (
        df.assign(Year=df["Date"].dt.year)
          .groupby("Year")["Sales"]
          .agg(TotalSales="sum", AvgSales="mean", MedianSales="median", StdSales="std")
          .reset_index()
          .sort_values("Year")
    )

    by_product = (
        df.groupby("Product")["Sales"]
          .agg(TotalSales="sum", AvgSales="mean", MedianSales="median", StdSales="std")
          .reset_index()
          .sort_values("TotalSales", ascending=False)
    )

    by_region = (
        df.groupby("Region")["Sales"]
          .agg(TotalSales="sum", AvgSales="mean", MedianSales="median", StdSales="std")
          .reset_index()
          .sort_values("TotalSales", ascending=False)
    )

    by_gender = (
        df.groupby("Customer_Gender")["Sales"]
          .agg(AvgSales="mean", TotalSales="sum", Count="size")
          .reset_index()
    )

    satisfaction_by_product = (
        df.groupby("Product")["Customer_Satisfaction"]
          .agg(AvgSatisfaction="mean", StdSatisfaction="std")
          .reset_index()
          .sort_values("AvgSatisfaction", ascending=False)
    )

    satisfaction_by_region = (
        df.groupby("Region")["Customer_Satisfaction"]
          .agg(AvgSatisfaction="mean", StdSatisfaction="std")
          .reset_index()
          .sort_values("AvgSatisfaction", ascending=False)
    )

    return SalesStats(
        overall=overall,
        by_year=by_year,
        by_product=by_product,
        by_region=by_region,
        by_gender=by_gender,
        satisfaction_by_product=satisfaction_by_product,
        satisfaction_by_region=satisfaction_by_region,
    )
