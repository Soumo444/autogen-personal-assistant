"""WeatherTool - live forecasts via Open-Meteo (free, no API key)."""

from __future__ import annotations

import logging

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import settings

logger = logging.getLogger(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow fall",
    73: "moderate snow fall",
    75: "heavy snow fall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def describe_code(code: int | None) -> str:
    if code is None:
        return "unknown conditions (no code)"
    return WMO_CODES.get(code, f"unknown conditions (code {code})")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, max=4),
    retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
    reraise=True,
)
async def _get(client: httpx.AsyncClient, url: str, params: dict) -> dict:
    response = await client.get(url, params=params)
    response.raise_for_status()
    return response.json()


class WeatherTools:
    """Async weather tools. One class, no state, safe to reuse."""

    async def get_weather(self, location: str, days: int = 1) -> str:
        """Get current conditions and a daily forecast for a city.

        Args:
            location: City or place name, e.g. "Kathmandu" or "Paris, France".
            days: Number of forecast days (1-7).
        """
        location = (location or "").strip()
        if not location:
            return "Error: a location is required, e.g. 'Kathmandu'."

        days = max(1, min(int(days), 7))
        unit = "fahrenheit" if settings.weather_units.lower().startswith("f") else "celsius"
        symbol = "°F" if unit == "fahrenheit" else "°C"

        async with httpx.AsyncClient(timeout=20.0) as client:
            geo = await _get(
                client,
                GEOCODE_URL,
                {"name": location, "count": 1, "language": "en", "format": "json"},
            )
            results = geo.get("results") or []
            if not results:
                return f"Error: could not find a location named {location!r}."

            place = results[0]
            label = ", ".join(
                part
                for part in (
                    place.get("name"),
                    place.get("admin1"),
                    place.get("country"),
                )
                if part
            )

            forecast = await _get(
                client,
                FORECAST_URL,
                {
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,weather_code,wind_speed_10m",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,sunrise,sunset",
                    "timezone": "auto",
                    "forecast_days": days,
                    "temperature_unit": unit,
                    "wind_speed_unit": "kmh",
                },
            )

        current = forecast.get("current", {})
        daily = forecast.get("daily", {})

        lines = [
            f"Weather for {label} ({place['latitude']:.2f}, {place['longitude']:.2f})",
            f"Current ({current.get('time', 'now')}): "
            f"{current.get('temperature_2m')}{symbol} "
            f"(feels like {current.get('apparent_temperature')}{symbol}), "
            f"{describe_code(current.get('weather_code'))}, "
            f"humidity {current.get('relative_humidity_2m')}%, "
            f"wind {current.get('wind_speed_10m')} km/h, "
            f"precipitation {current.get('precipitation')} mm",
            "Forecast:",
        ]

        dates = daily.get("time", [])
        for i, day in enumerate(dates):
            lines.append(
                f"  {day}: {daily['temperature_2m_max'][i]}{symbol} max / "
                f"{daily['temperature_2m_min'][i]}{symbol} min, "
                f"{describe_code(daily['weather_code'][i])}, "
                f"rain chance {daily.get('precipitation_probability_max', [None] * len(dates))[i]}%"
            )

        return "\n".join(lines)


weather_tools = WeatherTools()
