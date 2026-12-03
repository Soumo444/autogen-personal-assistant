"""WeatherTool - live forecasts from free, keyless providers.

Open-Meteo is the primary source (no key, best data), but it rate-limits
shared cloud IPs. A hosted deployment therefore used to answer "the weather
service is rate-limited". The tool now falls back to wttr.in and MET Norway
(both keyless) before giving up, so a visitor gets a forecast instead of an
apology.

Provider order:
1. Open-Meteo  - geocoding + forecast, no key
2. wttr.in     - geocoding + forecast in one call, no key
3. MET Norway  - forecast, no key; geocoded via Open-Meteo or Nominatim
"""

from __future__ import annotations

import logging
import time
import urllib.parse

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import settings

logger = logging.getLogger(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WTTR_URL = "https://wttr.in"
METNO_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

# MET Norway asks every client to identify itself with a real contact.
METNO_UA = (
    "AutoGenPersonalAssistant/1.0 "
    "(+https://github.com/Soumo444/autogen-personal-assistant)"
)

_CACHE_TTL = 300
_CACHE: dict[tuple[str, int, str], tuple[float, str]] = {}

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

# MET Norway symbol codes -> readable words (prefix match, "_day"/"_night" dropped).
METNO_SYMBOLS: dict[str, str] = {
    "clearsky": "clear sky",
    "cloudy": "cloudy",
    "fair": "fair",
    "fog": "fog",
    "heavyrain": "heavy rain",
    "heavyrainandthunder": "heavy rain and thunder",
    "heavyrainshowers": "heavy rain showers",
    "heavyrainshowersandthunder": "heavy rain showers and thunder",
    "heavysleet": "heavy sleet",
    "heavysnow": "heavy snow",
    "lightrain": "light rain",
    "lightrainandthunder": "light rain and thunder",
    "lightrainshowers": "light rain showers",
    "lightsleet": "light sleet",
    "lightsnow": "light snow",
    "partlycloudy": "partly cloudy",
    "rain": "rain",
    "rainandthunder": "rain and thunder",
    "rainshowers": "rain showers",
    "sleet": "sleet",
    "snow": "snow",
    "snowshowers": "snow showers",
}


def describe_code(code: int | None) -> str:
    if code is None:
        return "unknown conditions (no code)"
    return WMO_CODES.get(code, f"unknown conditions (code {code})")


def describe_symbol(symbol: str | None) -> str:
    if not symbol:
        return "unknown conditions"
    base = symbol.split("_")[0].lower()
    return METNO_SYMBOLS.get(base, base.replace("and", " and "))


def _is_retryable(exc: BaseException) -> bool:
    """Retry network hiccups and 5xx, never a 4xx such as a 429 rate limit."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return 500 <= exc.response.status_code < 600
    return False


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=0.4, max=2),
    retry=retry_if_exception(_is_retryable),
    reraise=True,
)
async def _get(client: httpx.AsyncClient, url: str, params: dict, headers: dict | None = None) -> dict:
    response = await client.get(url, params=params, headers=headers)
    response.raise_for_status()
    return response.json()


def _units() -> tuple[str, str, str]:
    """Return ``(api_unit, symbol, wind_unit)`` for the configured setting."""
    value = (settings.weather_units or "metric").lower()
    if value.startswith(("f", "imperial", "us")):
        return "fahrenheit", "°F", "mph"
    return "celsius", "°C", "kmh"


def _wind_label(wind_unit: str) -> str:
    return "km/h" if wind_unit == "kmh" else wind_unit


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
        unit, symbol, wind_unit = _units()

        key = (location.lower(), days, unit)
        cached = _CACHE.get(key)
        if cached and cached[0] > time.time():
            return cached[1]

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            for name, fetch in (
                ("Open-Meteo", self._open_meteo),
                ("wttr.in", self._wttr),
                ("MET Norway", self._metno),
            ):
                try:
                    text = await fetch(client, location, days, unit, symbol, wind_unit)
                except Exception as exc:  # noqa: BLE001 - fall through to the next provider
                    logger.info("%s weather failed (%s: %s)", name, type(exc).__name__, exc)
                    continue
                if text:
                    _CACHE[key] = (time.time() + _CACHE_TTL, text)
                    if len(_CACHE) > 64:
                        for stale in [k for k, v in _CACHE.items() if v[0] <= time.time()]:
                            _CACHE.pop(stale, None)
                    return text

        logger.warning("All weather providers failed for %r", location)
        return (
            f"I couldn't reach a live weather service for {location} just now. "
            "Please try again in a minute."
        )

    # ------------------------------------------------------------------ #
    #  Provider 1: Open-Meteo
    # ------------------------------------------------------------------ #
    async def _open_meteo(
        self, client: httpx.AsyncClient, location: str, days: int, unit: str, symbol: str, wind_unit: str
    ) -> str | None:
        geo = await _get(
            client,
            GEOCODE_URL,
            {"name": location, "count": 1, "language": "en", "format": "json"},
        )
        results = geo.get("results") or []
        if not results:
            return None
        place = results[0]
        label = ", ".join(
            part for part in (place.get("name"), place.get("admin1"), place.get("country")) if part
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
                "wind_speed_unit": wind_unit,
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
            f"wind {current.get('wind_speed_10m')} {_wind_label(wind_unit)}, "
            f"precipitation {current.get('precipitation')} mm",
            "Forecast:",
        ]
        dates = daily.get("time", [])
        rain = daily.get("precipitation_probability_max") or [None] * len(dates)
        for i, day in enumerate(dates):
            lines.append(
                f"  {day}: {daily['temperature_2m_max'][i]}{symbol} max / "
                f"{daily['temperature_2m_min'][i]}{symbol} min, "
                f"{describe_code(daily['weather_code'][i])}, "
                f"rain chance {rain[i]}%"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #  Provider 2: wttr.in (geocodes and forecasts in one request)
    # ------------------------------------------------------------------ #
    async def _wttr(
        self, client: httpx.AsyncClient, location: str, days: int, unit: str, symbol: str, wind_unit: str
    ) -> str | None:
        metric = unit == "celsius"
        temp_key = "temp_C" if metric else "temp_F"
        feels_key = "FeelsLikeC" if metric else "FeelsLikeF"
        wind_key = "windspeedKmph" if metric else "windspeedMiles"
        max_key = "maxtempC" if metric else "maxtempF"
        min_key = "mintempC" if metric else "mintempF"

        response = await client.get(
            f"{WTTR_URL}/{urllib.parse.quote(location)}",
            params={"format": "j1"},
            headers={"User-Agent": "curl/8.4.0"},
        )
        response.raise_for_status()
        data = response.json()

        current = (data.get("current_condition") or [{}])[0]
        area = (data.get("nearest_area") or [{}])[0]

        def _first(field: str) -> str:
            values = area.get(field) or []
            return (values[0].get("value") or "").strip() if values else ""

        label = ", ".join(
            part for part in (_first("areaName"), _first("region"), _first("country")) if part
        ) or location
        lat, lon = area.get("latitude"), area.get("longitude")
        coords = f" ({float(lat):.2f}, {float(lon):.2f})" if lat and lon else ""

        desc = ((current.get("weatherDesc") or [{}])[0].get("value") or "").strip()
        lines = [
            f"Weather for {label}{coords}",
            f"Current ({current.get('localObsDateTime', 'now')}): "
            f"{current.get(temp_key)}{symbol} "
            f"(feels like {current.get(feels_key)}{symbol}), "
            f"{desc.lower() or 'unknown conditions'}, "
            f"humidity {current.get('humidity')}%, "
            f"wind {current.get(wind_key)} {_wind_label(wind_unit)}, "
            f"precipitation {current.get('precipMM')} mm",
            "Forecast:",
        ]
        for day in (data.get("weather") or [])[:days]:
            hourly = day.get("hourly") or []
            chances = [int(h.get("chanceofrain") or 0) for h in hourly]
            chance = max(chances) if chances else None
            middle = hourly[4] if len(hourly) > 4 else (hourly[0] if hourly else {})
            day_desc = ((middle.get("weatherDesc") or [{}])[0].get("value") or "").strip()
            lines.append(
                f"  {day.get('date')}: {day.get(max_key)}{symbol} max / "
                f"{day.get(min_key)}{symbol} min, "
                f"{day_desc.lower() or 'unknown conditions'}, "
                f"rain chance {chance}%"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #  Provider 3: MET Norway
    # ------------------------------------------------------------------ #
    async def _metno(
        self, client: httpx.AsyncClient, location: str, days: int, unit: str, symbol: str, wind_unit: str
    ) -> str | None:
        place = await self._geocode(client, location)
        if not place:
            return None
        lat, lon, label = place

        data = await _get(
            client,
            METNO_URL,
            {"lat": round(lat, 4), "lon": round(lon, 4)},
            headers={"User-Agent": METNO_UA},
        )
        series = ((data.get("properties") or {}).get("timeseries") or [])
        if not series:
            return None

        def to_display(celsius: float) -> float:
            return round(celsius * 9 / 5 + 32, 1) if unit == "fahrenheit" else round(celsius, 1)

        def wind_display(metres_per_second: float) -> float:
            # MET Norway reports wind in m/s; show km/h or mph like the others.
            factor = 0.621371 if unit == "fahrenheit" else 3.6
            return round(metres_per_second * factor)

        first = series[0]
        details = ((first.get("data") or {}).get("instant") or {}).get("details") or {}
        next_hour = ((first.get("data") or {}).get("next_1_hours") or {})
        now_desc = describe_symbol((next_hour.get("summary") or {}).get("symbol_code"))

        lines = [
            f"Weather for {label} ({lat:.2f}, {lon:.2f})",
            f"Current ({first.get('time', 'now')}): "
            f"{to_display(details.get('air_temperature', 0))}{symbol}, "
            f"{now_desc}, "
            f"humidity {round(details.get('relative_humidity', 0))}%, "
            f"wind {wind_display(details.get('wind_speed', 0))} {_wind_label(wind_unit)}, "
            f"precipitation {round((next_hour.get('details') or {}).get('precipitation_amount', 0), 1)} mm",
            "Forecast:",
        ]

        by_day: dict[str, dict] = {}
        for entry in series:
            date = (entry.get("time") or "")[:10]
            if not date:
                continue
            if date not in by_day and len(by_day) >= days:
                continue
            temp = ((entry.get("data") or {}).get("instant") or {}).get("details", {}).get("air_temperature")
            if temp is None:
                continue
            bucket = by_day.setdefault(date, {"min": temp, "max": temp, "symbols": [], "rain": 0.0})
            bucket["min"] = min(bucket["min"], temp)
            bucket["max"] = max(bucket["max"], temp)
            next6 = (entry.get("data") or {}).get("next_6_hours") or {}
            code = (next6.get("summary") or {}).get("symbol_code")
            if code:
                bucket["symbols"].append(code)
            bucket["rain"] += float((next6.get("details") or {}).get("precipitation_amount") or 0)

        for date in sorted(by_day)[:days]:
            bucket = by_day[date]
            # MET Norway returns only the remaining hours of today, so today's
            # "max" would be lower than the real daily high. Current conditions
            # already cover today; list full days only.
            if date == sorted(by_day)[0] and len(bucket["symbols"]) < 6:
                continue
            desc = describe_symbol(max(set(bucket["symbols"]), key=bucket["symbols"].count) if bucket["symbols"] else None)
            lines.append(
                f"  {date}: {to_display(bucket['max'])}{symbol} max / "
                f"{to_display(bucket['min'])}{symbol} min, {desc}, "
                f"precipitation {round(bucket['rain'], 1)} mm"
            )
        return "\n".join(lines)

    async def _geocode(self, client: httpx.AsyncClient, location: str) -> tuple[float, float, str] | None:
        """Coordinates for MET Norway: Open-Meteo first, then OpenStreetMap."""
        try:
            geo = await _get(
                client,
                GEOCODE_URL,
                {"name": location, "count": 1, "language": "en", "format": "json"},
            )
            place = (geo.get("results") or [None])[0]
            if place:
                label = ", ".join(
                    part for part in (place.get("name"), place.get("admin1"), place.get("country")) if part
                )
                return float(place["latitude"]), float(place["longitude"]), label
        except Exception as exc:  # noqa: BLE001 - try the second geocoder
            logger.info("Open-Meteo geocoding failed (%s); trying Nominatim", exc)

        response = await client.get(
            NOMINATIM_URL,
            params={"q": location, "format": "json", "limit": 1},
            headers={"User-Agent": METNO_UA},
        )
        response.raise_for_status()
        rows = response.json() or []
        if not rows:
            return None
        row = rows[0]
        label = (row.get("display_name") or location).split(",")[0].strip() or location
        return float(row["lat"]), float(row["lon"]), label


weather_tools = WeatherTools()
