import os
from typing import Optional
import json
import urllib.request
import urllib.parse

try:
    from twilio.rest import Client
except Exception:  # ImportError or runtime issues
    Client = None  # type: ignore


def _get_env(name: str) -> Optional[str]:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _send_via_twilio(message: str, from_number: str, to_number: str) -> None:
    account_sid = _get_env("TWILIO_ACCOUNT_SID")
    auth_token = _get_env("TWILIO_AUTH_TOKEN")

    if Client is None:
        raise RuntimeError(
            "Twilio client not available. Install the 'twilio' package and try again."
        )

    client = Client(account_sid, auth_token)
    client.messages.create(body=message, from_=from_number, to=to_number)


def _send_via_textbelt(message: str, from_number: str, to_number: str) -> None:
    # Textbelt ignores from_number; kept for uniform signature
    api_key = _get_env("TEXTBELT_API_KEY")  # use 'textbelt' for free, limited trial
    data = {
        "phone": to_number,
        "message": message,
        "key": api_key,
    }
    encoded = urllib.parse.urlencode(data).encode("utf-8")
    req = urllib.request.Request(
        url="https://textbelt.com/text",
        data=encoded,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = resp.read().decode("utf-8")
        try:
            payload = json.loads(body)
        except Exception:
            payload = {"raw": body}
        if not isinstance(payload, dict) or not payload.get("success"):
            raise RuntimeError(f"Textbelt send failed: {payload}")


def send_alert(message: str) -> None:
    """Send an SMS alert using Twilio credentials from environment variables.

    Required env vars:
      - TWILIO_ACCOUNT_SID
      - TWILIO_AUTH_TOKEN
      - TWILIO_PHONE_NUMBER
      - RECEIVER_PHONE_NUMBER
    """
    provider = os.getenv("ALERT_PROVIDER", "textbelt").strip().lower()
    from_number = _get_env("TWILIO_PHONE_NUMBER") if provider == "twilio" else os.getenv("SENDER_ID", "")
    to_number = _get_env("RECEIVER_PHONE_NUMBER")

    if provider == "twilio":
        _send_via_twilio(message, from_number, to_number)
    elif provider == "textbelt":
        _send_via_textbelt(message, from_number or "", to_number)
    elif provider in {"console", "log", "none"}:
        print(f"[ALERT -> {to_number}] {message}")
    else:
        raise RuntimeError(
            "Unknown ALERT_PROVIDER. Use 'twilio', 'textbelt', or 'console'."
        )


