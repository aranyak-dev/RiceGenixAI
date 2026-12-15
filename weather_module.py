"""Location-aware weather forecasts and rice-crop protection advice for RiceGenixAI.

Weather data is retrieved from Open-Meteo. Forecast-derived alerts are guidance,
not official emergency warnings or a substitute for local agricultural advice.
"""
from datetime import datetime
import requests
import streamlit as st

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Freezing drizzle", 57: "Heavy freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Heavy freezing rain",
    71: "Slight snowfall", 73: "Moderate snowfall", 75: "Heavy snowfall",
    77: "Snow grains", 80: "Slight rain showers", 81: "Moderate rain showers",
    82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
}


@st.cache_resource
def _weather_api_state():
    """Shared process-wide circuit breaker for provider rate limits."""
    return {"blocked_until": 0.0}


class WeatherRateLimitError(requests.HTTPError):
    def __init__(self, wait_seconds, response=None):
        self.wait_seconds = max(1, int(wait_seconds))
        super().__init__(
            f"Weather provider rate limit is active. Try again in about {self.wait_seconds} seconds.",
            response=response,
        )


def request_json_with_retry(url, params, timeout=15, attempts=2):
    """Use a shared cooldown for HTTP 429; retry only transient 5xx failures."""
    import time
    from email.utils import parsedate_to_datetime
    from datetime import timezone

    state = _weather_api_state()
    now = time.time()
    if now < state["blocked_until"]:
        raise WeatherRateLimitError(state["blocked_until"] - now)

    for attempt in range(attempts):
        response = requests.get(
            url,
            params=params,
            timeout=timeout,
            headers={"User-Agent": "RiceGenixAI/1.0 (weather forecast client)"},
        )

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            wait_seconds = 300
            if retry_after:
                try:
                    wait_seconds = max(60, min(1800, int(float(retry_after))))
                except (TypeError, ValueError):
                    try:
                        retry_time = parsedate_to_datetime(retry_after)
                        if retry_time.tzinfo is None:
                            retry_time = retry_time.replace(tzinfo=timezone.utc)
                        wait_seconds = max(60, min(1800, int((retry_time.timestamp()) - time.time())))
                    except (TypeError, ValueError, OverflowError):
                        pass
            state["blocked_until"] = time.time() + wait_seconds
            raise WeatherRateLimitError(wait_seconds, response=response)

        if response.status_code < 500:
            response.raise_for_status()
            return response.json()

        if attempt < attempts - 1:
            time.sleep(2 ** (attempt + 1))

        if attempt == attempts - 1:
            response.raise_for_status()

    raise requests.RequestException("Weather service did not respond.")


@st.cache_data(ttl=86400, show_spinner=False)
def geocode_location(query):
    data = request_json_with_retry(
        GEOCODING_URL,
        {"name": query, "count": 1, "language": "en", "format": "json"},
        timeout=12,
    )
    results = data.get("results") or []
    if not results:
        return None
    item = results[0]
    label = ", ".join(
        part for part in [item.get("name"), item.get("admin1"), item.get("country")]
        if part
    )
    return {"latitude": item["latitude"], "longitude": item["longitude"], "label": label}


@st.cache_data(ttl=1800, show_spinner=False)
def get_forecast(latitude, longitude):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_sum,precipitation_probability_max,"
            "wind_speed_10m_max,wind_gusts_10m_max"
        ),
        "forecast_days": 7,
        "timezone": "auto",
    }
    data = request_json_with_retry(FORECAST_URL, params, timeout=15, attempts=3)
    if not data.get("daily") or not data["daily"].get("time"):
        raise ValueError("The weather service returned no daily forecast.")
    return data


def assess_weather_risk(daily):
    dates = daily.get("time", [])
    rain = daily.get("precipitation_sum", [])
    probability = daily.get("precipitation_probability_max", [])
    codes = daily.get("weather_code", [])
    winds = daily.get("wind_speed_10m_max", [])
    gusts = daily.get("wind_gusts_10m_max", [])

    alerts = []
    for i, date in enumerate(dates):
        mm = float(rain[i] or 0) if i < len(rain) else 0.0
        chance = int(probability[i] or 0) if i < len(probability) and probability[i] is not None else 0
        code = int(codes[i]) if i < len(codes) and codes[i] is not None else -1
        wind = float(winds[i] or 0) if i < len(winds) else 0.0
        gust = float(gusts[i] or 0) if i < len(gusts) else 0.0
        days_ahead = i

        if code in (95, 96, 99):
            level, title = "Severe", "Thunderstorm risk"
        elif code in (65, 67, 82) or mm >= 50:
            level, title = "High", "Heavy rainfall expected"
        elif mm >= 20 and chance >= 60:
            level, title = "High", "Heavy rainfall possible"
        elif gust >= 50 or wind >= 40:
            level, title = "High", "Strong wind expected"
        elif mm >= 5 and chance >= 50:
            level, title = "Advisory", "Rain expected"
        else:
            continue

        alerts.append({
            "date": date, "days_ahead": days_ahead, "level": level,
            "title": title, "rain_mm": mm, "rain_chance": chance,
            "wind_kmh": wind, "gust_kmh": gust, "code": code,
        })
    return alerts


def crop_suggestions(alerts):
    if not alerts:
        return [
            "No major weather-related risk is indicated in this 7-day forecast.",
            "Continue routine field monitoring and keep field drainage outlets clear.",
            "Recheck the forecast daily because weather conditions can change.",
        ]

    advice = []
    titles = {item["title"] for item in alerts}
    if any("rain" in title.lower() or "thunderstorm" in title.lower() for title in titles):
        advice.extend([
            "Inspect field bunds and drainage channels; clear blocked outlets so excess water can leave the field.",
            "Avoid applying fertiliser or pesticides immediately before forecast heavy rain, as runoff may reduce effectiveness and carry chemicals away.",
            "If the field is already waterlogged, follow local agricultural guidance on safe drainage; avoid sudden deep drainage where it may stress the crop.",
            "After rainfall, inspect for lodging, damaged bunds and disease symptoms, and seek local KVK advice if damage is visible.",
        ])
    if any("wind" in title.lower() or "thunderstorm" in title.lower() for title in titles):
        advice.extend([
            "Check field bunds and nearby drainage structures before the windy period.",
            "Avoid unnecessary field operations during thunderstorms or strong winds; keep people away from exposed trees and electrical lines.",
            "After the event, inspect for lodged plants and do not attempt to lift or straighten badly lodged crops without local agronomic advice.",
        ])
    advice.append("These are general precautions. Adapt them to the crop stage, field water level and advice from your local Krishi Vigyan Kendra.")
    return list(dict.fromkeys(advice))


def render_weather_dashboard():
    st.markdown("---")
    st.markdown("## 🌦️ AgroWeather Intelligence")
    st.caption("Local 7-day forecast and weather-aware rice crop protection guidance.")

    gps_col, manual_col = st.columns([1, 1.4], gap="large")
    gps_location = None
    with gps_col:
        st.markdown("**Use phone location**")
        try:
            from streamlit_geolocation import streamlit_geolocation
            gps_location = streamlit_geolocation()
        except Exception:
            st.info("Automatic GPS is unavailable in this deployment. You can enter a location manually.")

    with manual_col:
        st.markdown("**Or enter a location manually**")
        with st.form("agroweather_manual_location"):
            query = st.text_input(
                "Village, town, district or PIN code",
                placeholder="e.g. Jhargram, West Bengal",
            )
            manual_submit = st.form_submit_button("Get Weather", use_container_width=True)

    if manual_submit:
        if not query.strip():
            st.warning("Please enter a village, town, district or PIN code.")
        else:
            try:
                found = geocode_location(query.strip())
                if found:
                    st.session_state.agroweather_location = found
                    st.session_state.agroweather_source = "manual"
                else:
                    st.warning("Location not found. Try a nearby town, district or PIN code.")
            except requests.RequestException:
                st.error("Could not search for that location. Check your internet connection and try again.")

    if isinstance(gps_location, dict) and gps_location.get("latitude") is not None and gps_location.get("longitude") is not None:
        gps_choice = {
            "latitude": float(gps_location["latitude"]),
            "longitude": float(gps_location["longitude"]),
            "label": "Phone GPS location",
        }
        st.session_state.agroweather_location = gps_choice
        st.session_state.agroweather_source = "gps"

    selected = st.session_state.get("agroweather_location")
    if not selected:
        st.info("Allow location access on your phone, or enter your village/town above to view the forecast.")
        return

    st.caption(
        f"Forecast location: **{selected['label']}** "
        f"({selected['latitude']:.3f}, {selected['longitude']:.3f})"
    )
    try:
        forecast = get_forecast(selected["latitude"], selected["longitude"])
    except requests.HTTPError as exc:
        if isinstance(exc, WeatherRateLimitError):
            wait_minutes = max(1, (exc.wait_seconds + 59) // 60)
            st.warning(
                f"Weather requests are paused temporarily to respect the provider's rate limit. "
                f"Please try again in about {wait_minutes} minute(s). "
                "RiceGenixAI shares this cooldown across active sessions and caches successful forecasts for 30 minutes."
            )
        elif getattr(exc.response, "status_code", None) == 429:
            st.warning(
                "The weather provider is temporarily rate-limiting requests (HTTP 429). "
                "Please wait a few minutes before trying again. Successful forecasts are cached for 30 minutes."
            )
        else:
            st.error("The weather service returned an HTTP error. Please try again shortly.")
        return
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Weather data could not be loaded: {exc}")
        return

    daily = forecast["daily"]
    alerts = assess_weather_risk(daily)
    first_alert = alerts[0] if alerts else None
    if first_alert:
        if first_alert["level"] == "Severe":
            st.error(f"⛈️ {first_alert['title']} — {first_alert['date']}")
        elif first_alert["level"] == "High":
            st.warning(f"⚠️ {first_alert['title']} — {first_alert['date']}")
        else:
            st.info(f"🌧️ {first_alert['title']} — {first_alert['date']}")
        st.write(f"First notable weather risk: **{first_alert['days_ahead']} day(s) from today**.")
    else:
        st.success("All good — no major weather risk detected in the available 7-day forecast.")

    current_day = 0
    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("Today's condition", WEATHER_CODES.get(int(daily["weather_code"][current_day]), "Forecast available"))
    with metric_cols[1]:
        st.metric("Rain probability", f"{daily['precipitation_probability_max'][current_day] or 0}%")
    with metric_cols[2]:
        st.metric("Expected rainfall", f"{daily['precipitation_sum'][current_day] or 0:.1f} mm")

    rows = []
    for i, date in enumerate(daily["time"]):
        code = int(daily["weather_code"][i])
        rows.append({
            "Date": date,
            "Forecast": WEATHER_CODES.get(code, "Unknown"),
            "Rain chance": f"{daily['precipitation_probability_max'][i] or 0}%",
            "Rain (mm)": round(float(daily["precipitation_sum"][i] or 0), 1),
            "Temperature": f"{daily['temperature_2m_min'][i]:.0f}–{daily['temperature_2m_max'][i]:.0f} °C",
            "Max wind": f"{daily['wind_speed_10m_max'][i]:.0f} km/h",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    @st.dialog("Rice Crop Protection Suggestions")
    def show_suggestions(items):
        st.write("Based on the forecast for your selected location:")
        for item in items:
            st.markdown(f"- {item}")
        st.caption("Forecasts can change. Check again before taking time-sensitive field actions.")

    if st.button("🌱 View Crop Protection Suggestions", use_container_width=True):
        show_suggestions(crop_suggestions(alerts))

    st.caption(
        f"Weather source: Open-Meteo. Forecast updated when this page loads. "
        f"Alerts are calculated from forecast rainfall, weather codes and wind; "
        f"they are not official disaster warnings. Forecast timezone: {forecast.get('timezone', 'local')}."
    )
