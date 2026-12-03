"""Weather fallback tests (no network)."""

from __future__ import annotations

import asyncio
import importlib

import httpx
import pytest

from app import config

module = importlib.import_module("app.tools.weather_tools")
weather = module.weather_tools


@pytest.fixture(autouse=True)
def _clear_cache():
    module._CACHE.clear()
    yield
    module._CACHE.clear()


def _status_error(code: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(
        f"HTTP {code}",
        request=httpx.Request("GET", "https://example.com"),
        response=httpx.Response(code),
    )


def test_a_429_is_not_retried_but_a_500_is():
    # Retrying a rate limit wastes ~7 seconds before the fallback starts.
    assert module._is_retryable(_status_error(429)) is False
    assert module._is_retryable(_status_error(403)) is False
    assert module._is_retryable(_status_error(500)) is True
    assert module._is_retryable(httpx.ConnectError("down")) is True


def test_weather_falls_back_to_wttr_when_open_meteo_is_limited(monkeypatch):
    async def limited(*_args, **_kwargs):
        raise _status_error(429)

    async def wttr(*_args, **_kwargs):
        return "Weather for Kolkata, India\nCurrent: 21°C, clear sky"

    monkeypatch.setattr(weather, "_open_meteo", limited)
    monkeypatch.setattr(weather, "_wttr", wttr)

    out = asyncio.run(weather.get_weather("Kolkata", 2))
    assert "Kolkata" in out
    assert "21°C" in out


def test_weather_uses_met_no_when_the_first_two_fail(monkeypatch):
    async def boom(*_args, **_kwargs):
        raise RuntimeError("provider down")

    async def metno(*_args, **_kwargs):
        return "Weather for Kolkata (22.56, 88.36)\nCurrent: 20°C, clear sky"

    monkeypatch.setattr(weather, "_open_meteo", boom)
    monkeypatch.setattr(weather, "_wttr", boom)
    monkeypatch.setattr(weather, "_metno", metno)

    out = asyncio.run(weather.get_weather("Kolkata", 1))
    assert "22.56" in out


def test_total_failure_is_friendly_and_hides_rate_limit_text(monkeypatch):
    async def boom(*_args, **_kwargs):
        raise _status_error(429)

    for name in ("_open_meteo", "_wttr", "_metno"):
        monkeypatch.setattr(weather, name, boom)

    out = asyncio.run(weather.get_weather("Kolkata", 1))
    assert "try again" in out.lower()
    assert "429" not in out
    assert "rate limit" not in out.lower()
    assert "HTTPStatusError" not in out


def test_repeated_questions_use_the_cache(monkeypatch):
    calls = {"n": 0}

    async def primary(*_args, **_kwargs):
        calls["n"] += 1
        return "Weather for Kolkata: cached answer"

    monkeypatch.setattr(weather, "_open_meteo", primary)

    first = asyncio.run(weather.get_weather("Kolkata", 2))
    second = asyncio.run(weather.get_weather("kolkata", 2))
    assert first == second
    assert calls["n"] == 1


def test_symbol_and_code_descriptions():
    assert module.describe_code(0) == "clear sky"
    assert "unknown" in module.describe_code(None)
    assert module.describe_symbol("lightrain_day") == "light rain"
    assert module.describe_symbol("partlycloudy_night") == "partly cloudy"


def test_units_follow_the_setting(monkeypatch):
    monkeypatch.setattr(config.settings, "weather_units", "imperial")
    assert module._units() == ("fahrenheit", "°F", "mph")
    monkeypatch.setattr(config.settings, "weather_units", "metric")
    assert module._units() == ("celsius", "°C", "kmh")


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, payload):
        self._payload = payload

    async def get(self, *_args, **_kwargs):
        return _FakeResponse(self._payload)


def test_wttr_payload_is_rendered():
    payload = {
        "current_condition": [
            {
                "temp_C": "21",
                "FeelsLikeC": "20",
                "humidity": "58",
                "windspeedKmph": "6",
                "precipMM": "0.0",
                "weatherDesc": [{"value": "Clear"}],
                "localObsDateTime": "2026-12-03 09:00 PM",
            }
        ],
        "nearest_area": [
            {
                "areaName": [{"value": "Kolkata"}],
                "region": [{"value": "West Bengal"}],
                "country": [{"value": "India"}],
                "latitude": "22.57",
                "longitude": "88.36",
            }
        ],
        "weather": [
            {
                "date": "2026-12-03",
                "maxtempC": "27",
                "mintempC": "18",
                "hourly": [
                    {"chanceofrain": "0", "weatherDesc": [{"value": "Sunny"}]},
                    {"chanceofrain": "5", "weatherDesc": [{"value": "Sunny"}]},
                    {"chanceofrain": "10", "weatherDesc": [{"value": "Sunny"}]},
                    {"chanceofrain": "10", "weatherDesc": [{"value": "Sunny"}]},
                    {"chanceofrain": "20", "weatherDesc": [{"value": "Sunny"}]},
                ],
            }
        ],
    }
    out = asyncio.run(
        weather._wttr(_FakeClient(payload), "Kolkata", 1, "celsius", "°C", "kmh")
    )
    assert "Kolkata, West Bengal, India" in out
    assert "21°C" in out
    assert "27°C max / 18°C min" in out
    assert "rain chance 20%" in out
