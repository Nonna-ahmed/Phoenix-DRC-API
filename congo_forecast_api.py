"""
Congo (Katanga) Future Forecast API — FastAPI (Standalone)
===========================================================
API منفصل بالكامل للتنبؤ بالحرائق في المستقبل باستخدام Climatology
(المتوسط التاريخي لنفس اليوم من السنوات السابقة).

مش بيتداخل مع congo_api.py الأصلي — شغال لوحده.

Run:
    uvicorn congo_forecast_api:app --reload --port 8001

Endpoints:
    GET  /health
    POST /predict-future          → تنبؤ لنقطة واحدة بتاريخ مستقبلي
    GET  /risk-map-future         → خريطة مخاطر ليوم مستقبلي (Climatology)
    GET  /predict-forecast-live   → تنبؤ باستخدام توقعات طقس حقيقية (OpenWeatherMap)
"""

from datetime import date as date_type, timedelta
from math import radians, sin, cos, sqrt, atan2
from typing import Optional, List, Dict
import os

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

# -----------------------------------------------------------------
# محاولة استيراد congo_predict — لو موجود
# -----------------------------------------------------------------
try:
    from congo_predict import predict_fire_risk
    HAS_CONGO_PREDICT = True
except ImportError:
    HAS_CONGO_PREDICT = False
    predict_fire_risk = None

# -----------------------------------------------------------------
# App
# -----------------------------------------------------------------
app = FastAPI(
    title="PHOENIX FORECAST API — Congo (Katanga)",
    description="Future wildfire prediction using climatology & weather forecast APIs. Standalone — does NOT touch congo_api.py",
    version="2.0.0",
)

# -----------------------------------------------------------------
# تحميل بيانات المناخ التاريخية
# -----------------------------------------------------------------
CLIMATE_CSV = "phoenix_climate_2020_2026.csv"

if not os.path.exists(CLIMATE_CSV):
    raise FileNotFoundError(
        f"Climate file not found: {CLIMATE_CSV}\n"
        "Please place phoenix_climate_2020_2026.csv in the same folder."
    )

CLIMATE_DF = pd.read_csv(CLIMATE_CSV)
CLIMATE_DF["date"] = pd.to_datetime(
    CLIMATE_DF["YEAR"].astype(str), format="%Y"
) + pd.to_timedelta(CLIMATE_DF["DOY"] - 1, unit="D")

# -----------------------------------------------------------------
# Climatology Engine — يحسب المتوسط التاريخي لنفس اليوم
# -----------------------------------------------------------------
class ClimatologyEngine:
    """
    يحسب المتوسط التاريخي لكل خلية (LAT, LON) لنفس اليوم في السنة (DOY)
    من السنوات المتاحة في البيانات.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["month"] = self.df["date"].dt.month
        self.df["day"] = self.df["date"].dt.day
        self.df["doy"] = self.df["date"].dt.dayofyear

    def get_climatology_for_doy(self, doy: int) -> pd.DataFrame:
        """
        يرجع DataFrame فيه المتوسط التاريخي لكل (LAT, LON) ليوم معين في السنة.
        """
        # نجيب كل السجلات لنفس DOY من كل السنين
        same_doy = self.df[self.df["doy"] == doy]
        if same_doy.empty:
            raise ValueError(f"No historical data for DOY={doy}")

        # نحسب المتوسط لكل خلية
        grouped = same_doy.groupby(["LAT", "LON"]).agg({
            "T2M_MAX": "mean",
            "T2M_MIN": "mean",
            "RH2M": "mean",
            "WS2M": "mean",
            "PRECTOTCORR": "mean",
        }).reset_index()

        grouped["DOY"] = doy
        return grouped

    def get_climatology_for_date(self, target_date: date_type) -> pd.DataFrame:
        """
        يرجع بيانات Climatology لتاريخ معين.
        """
        doy = target_date.timetuple().tm_yday
        return self.get_climatology_for_doy(doy)

    def get_point_climatology(self, lat: float, lon: float, target_date: date_type) -> Dict:
        """
        يرجع قيم Climatology لنقطة جغرافية محددة في تاريخ معين.
        """
        doy = target_date.timetuple().tm_yday
        same_doy = self.df[self.df["doy"] == doy]
        if same_doy.empty:
            raise ValueError(f"No historical data for DOY={doy}")

        # ندور على أقرب نقطة
        same_doy["dist"] = np.sqrt(
            (same_doy["LAT"] - lat) ** 2 + (same_doy["LON"] - lon) ** 2
        )
        nearest = same_doy.loc[same_doy["dist"].idxmin()]

        # نحسب المتوسط لكل السنوات لنفس النقطة (أو أقرب نقطة)
        point_data = same_doy[
            (same_doy["LAT"] == nearest["LAT"]) & (same_doy["LON"] == nearest["LON"])
        ]

        if point_data.empty:
            raise ValueError(f"No data for point ({lat}, {lon})")

        return {
            "lat": float(nearest["LAT"]),
            "lon": float(nearest["LON"]),
            "doy": doy,
            "t2m_max": float(point_data["T2M_MAX"].mean()),
            "t2m_min": float(point_data["T2M_MIN"].mean()),
            "rh2m": float(point_data["RH2M"].mean()),
            "ws2m": float(point_data["WS2M"].mean()),
            "prectotcorr": float(point_data["PRECTOTCORR"].mean()),
            "historical_years": int(point_data["YEAR"].nunique()),
        }


CLIM_ENGINE = ClimatologyEngine(CLIMATE_DF)

# -----------------------------------------------------------------
# Dummy Predictor — لو congo_predict.py مش موجود
# -----------------------------------------------------------------
def dummy_predict_fire_risk(**kwargs) -> dict:
    """
    Predictor وهمي بسيط لو congo_predict.py مش موجود.
    بيحسب Risk Score بناءً على قواعد بسيطة.
    """
    t_max = kwargs.get("t2m_max", 30)
    rh = kwargs.get("rh2m", 50)
    ws = kwargs.get("ws2m", 3)
    prectot = kwargs.get("prectotcorr", 0)

    # FWI-like simple score
    score = 0.0
    score += max(0, (t_max - 20) / 30) * 0.35      # temp contribution
    score += max(0, (100 - rh) / 100) * 0.30       # humidity contribution
    score += min(ws / 15, 1.0) * 0.20              # wind contribution
    score += (1 - min(prectot / 10, 1.0)) * 0.15   # rain contribution (inverse)

    prob = min(max(score, 0.0), 1.0)

    if prob >= 0.7:
        level = "High"
    elif prob >= 0.4:
        level = "Moderate"
    else:
        level = "Low"

    return {"fire_probability": round(prob, 4), "risk_level": level}


def call_predict(**kwargs) -> dict:
    """Wrapper بيستخدم congo_predict لو موجود، وإلا dummy."""
    if HAS_CONGO_PREDICT and predict_fire_risk is not None:
        return predict_fire_risk(**kwargs)
    return dummy_predict_fire_risk(**kwargs)

# -----------------------------------------------------------------
# Request / Response Schemas
# -----------------------------------------------------------------
class PredictFutureRequest(BaseModel):
    lat: float = Field(..., json_schema_extra={"example": -9.9})
    lon: float = Field(..., json_schema_extra={"example": 27.5})
    date: str = Field(..., description="Future date YYYY-MM-DD, e.g. 2026-09-15")


class PredictFutureResponse(BaseModel):
    lat: float
    lon: float
    date: str
    doy: int
    t2m_max: float
    t2m_min: float
    rh2m: float
    ws2m: float
    prectotcorr: float
    fire_probability: float
    risk_level: str
    method: str = "climatology"
    historical_years: int


class RiskMapFutureResponse(BaseModel):
    lat: float
    lon: float
    fire_probability: float
    risk_level: str
    t2m_max: float
    rh2m: float


class ForecastLiveRequest(BaseModel):
    lat: float = Field(..., json_schema_extra={"example": -9.9})
    lon: float = Field(..., json_schema_extra={"example": 27.5})
    date: str = Field(..., description="Future date YYYY-MM-DD")
    api_key: Optional[str] = Field(None, description="OpenWeatherMap API Key (optional)")


class ForecastLiveResponse(BaseModel):
    lat: float
    lon: float
    date: str
    fire_probability: float
    risk_level: str
    weather_source: str
    temp_max: float
    humidity: float
    wind_speed: float
    rain_probability: Optional[float] = None

# -----------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "PHOENIX FORECAST API — Congo (Katanga)",
        "version": "2.0.0",
        "predictor": "congo_predict" if HAS_CONGO_PREDICT else "dummy_fallback",
    }


@app.post("/predict-future", response_model=PredictFutureResponse)
def predict_future(req: PredictFutureRequest):
    """
    يتنبأ بحريق في نقطة معينة في تاريخ مستقبلي باستخدام Climatology.
    """
    try:
        target_date = date_type.fromisoformat(req.date)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD")

    try:
        clim = CLIM_ENGINE.get_point_climatology(req.lat, req.lon, target_date)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    result = call_predict(
        lat=clim["lat"], lon=clim["lon"], doy=clim["doy"],
        t2m_max=clim["t2m_max"], t2m_min=clim["t2m_min"],
        rh2m=clim["rh2m"], ws2m=clim["ws2m"],
        prectotcorr=clim["prectotcorr"],
    )

    return PredictFutureResponse(
        lat=clim["lat"],
        lon=clim["lon"],
        date=req.date,
        doy=clim["doy"],
        t2m_max=round(clim["t2m_max"], 2),
        t2m_min=round(clim["t2m_min"], 2),
        rh2m=round(clim["rh2m"], 2),
        ws2m=round(clim["ws2m"], 2),
        prectotcorr=round(clim["prectotcorr"], 4),
        fire_probability=result["fire_probability"],
        risk_level=result["risk_level"],
        method="climatology",
        historical_years=clim["historical_years"],
    )


@app.get("/risk-map-future", response_model=List[RiskMapFutureResponse])
def risk_map_future(
    date: date_type = Query(..., description="Future date to predict, e.g. 2026-09-15")
):
    """
    خريطة مخاطر كاملة ليوم مستقبلي باستخدام Climatology.
    """
    try:
        clim_df = CLIM_ENGINE.get_climatology_for_date(date)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    results = []
    for _, row in clim_df.iterrows():
        r = call_predict(
            lat=row["LAT"], lon=row["LON"], doy=row["DOY"],
            t2m_max=row["T2M_MAX"], t2m_min=row["T2M_MIN"],
            rh2m=row["RH2M"], ws2m=row["WS2M"],
            prectotcorr=row["PRECTOTCORR"],
        )
        results.append(RiskMapFutureResponse(
            lat=row["LAT"],
            lon=row["LON"],
            fire_probability=r["fire_probability"],
            risk_level=r["risk_level"],
            t2m_max=round(row["T2M_MAX"], 2),
            rh2m=round(row["RH2M"], 2),
        ))
    return results


@app.post("/predict-forecast-live", response_model=ForecastLiveResponse)
def predict_forecast_live(req: ForecastLiveRequest):
    """
    يتنبأ باستخدام توقعات طقس حقيقية من OpenWeatherMap API.
    لو مفيش API Key، بيرجع لـ Climatology.
    """
    try:
        target_date = date_type.fromisoformat(req.date)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD")

    # محاولة جلب توقعات طقس حقيقية
    weather = None
    if req.api_key:
        try:
            import requests
            # OpenWeatherMap 5-day forecast (free tier)
            url = (
                f"https://api.openweathermap.org/data/2.5/forecast"
                f"?lat={req.lat}&lon={req.lon}&appid={req.api_key}&units=metric"
            )
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                # ندور على أقرب توقع للتاريخ المطلوب
                target_ts = pd.Timestamp(target_date)
                best = None
                best_diff = timedelta(days=999)
                for item in data.get("list", []):
                    item_dt = pd.Timestamp(item["dt"], unit="s")
                    diff = abs(item_dt - target_ts)
                    if diff < best_diff:
                        best_diff = diff
                        best = item

                if best:
                    main = best["main"]
                    wind = best.get("wind", {})
                    rain = best.get("rain", {})
                    weather = {
                        "t2m_max": main.get("temp_max", main.get("temp", 30)),
                        "t2m_min": main.get("temp_min", main.get("temp", 20)),
                        "rh2m": main.get("humidity", 50),
                        "ws2m": wind.get("speed", 3),
                        "prectotcorr": rain.get("3h", 0) if rain else 0,
                        "source": "openweathermap",
                        "rain_prob": best.get("pop", None),
                    }
        except Exception:
            weather = None

    # لو فشلنا نجيب توقعات حقيقية، نرجع لـ Climatology
    if weather is None:
        try:
            clim = CLIM_ENGINE.get_point_climatology(req.lat, req.lon, target_date)
            weather = {
                "t2m_max": clim["t2m_max"],
                "t2m_min": clim["t2m_min"],
                "rh2m": clim["rh2m"],
                "ws2m": clim["ws2m"],
                "prectotcorr": clim["prectotcorr"],
                "source": "climatology_fallback",
                "rain_prob": None,
            }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    doy = target_date.timetuple().tm_yday
    result = call_predict(
        lat=req.lat, lon=req.lon, doy=doy,
        t2m_max=weather["t2m_max"], t2m_min=weather["t2m_min"],
        rh2m=weather["rh2m"], ws2m=weather["ws2m"],
        prectotcorr=weather["prectotcorr"],
    )

    return ForecastLiveResponse(
        lat=req.lat,
        lon=req.lon,
        date=req.date,
        fire_probability=result["fire_probability"],
        risk_level=result["risk_level"],
        weather_source=weather["source"],
        temp_max=round(weather["t2m_max"], 2),
        humidity=round(weather["rh2m"], 2),
        wind_speed=round(weather["ws2m"], 2),
        rain_probability=round(weather["rain_prob"], 2) if weather["rain_prob"] is not None else None,
    )
