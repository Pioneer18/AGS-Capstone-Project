import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class ForecastResult:
    method: str
    horizon_days: int
    forecast_df: pd.DataFrame
    notes: str

def forecast_sales(
    df: pd.DataFrame,
    horizon_days: int = 30,
    freq: str = "D",
    use_arima: bool = False
) -> ForecastResult:
    """
    Forecast daily total sales for horizon_days into the future.
    Baseline: rolling mean + linear trend.
    Optional ARIMA if statsmodels is installed and use_arima=True.
    """
    # aggregate to daily totals
    ts = df.groupby("Date")["Sales"].sum().asfreq(freq).fillna(method="ffill")

    # baseline: rolling mean + linear trend
    y = ts.values
    x = np.arange(len(y))
    coef = np.polyfit(x, y, deg=1)
    trend = coef[0] * x + coef[1]

    rolling = pd.Series(y).rolling(window=14, min_periods=1).mean().values
    baseline_fit = 0.6 * rolling + 0.4 * trend

    future_x = np.arange(len(y), len(y) + horizon_days)
    future_trend = coef[0] * future_x + coef[1]
    future_rolling_level = rolling[-1]
    baseline_forecast = 0.6 * future_rolling_level + 0.4 * future_trend

    future_dates = pd.date_range(ts.index[-1] + pd.Timedelta(days=1), periods=horizon_days, freq=freq)
    baseline_df = pd.DataFrame({"Date": future_dates, "ForecastSales": baseline_forecast})

    if not use_arima:
        return ForecastResult(
            method="baseline_rolling_trend",
            horizon_days=horizon_days,
            forecast_df=baseline_df,
            notes="Baseline forecast using 14-day rolling mean + linear trend."
        )

    # ARIMA path (optional)
    try:
        from statsmodels.tsa.arima.model import ARIMA
        model = ARIMA(ts, order=(1,1,1))
        fitted = model.fit()
        arima_forecast = fitted.forecast(steps=horizon_days)

        arima_df = pd.DataFrame({"Date": future_dates, "ForecastSales": arima_forecast.values})
        return ForecastResult(
            method="arima(1,1,1)",
            horizon_days=horizon_days,
            forecast_df=arima_df,
            notes="ARIMA forecast. If unstable, fall back to baseline."
        )
    except Exception as e:
        return ForecastResult(
            method="baseline_rolling_trend",
            horizon_days=horizon_days,
            forecast_df=baseline_df,
            notes=f"ARIMA requested but failed ({e}). Returned baseline instead."
        )
