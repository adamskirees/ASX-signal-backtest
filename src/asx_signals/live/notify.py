"""Send scan results to Discord and/or IFTTT. Credentials come from environment variables only.

    DISCORD_WEBHOOK_URL   Discord channel webhook URL
    IFTTT_KEY             IFTTT Webhooks service key
    IFTTT_EVENT           IFTTT event name (default: asx_signal)

IFTTT receives value1=title, value2=first 1000 chars of body, value3=strategy name, so one
applet can both push a phone notification and append a row to a Google Sheet.
"""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger(__name__)


def send_discord(title: str, body: str, url: str) -> None:
    text = f"**{title}**\n```\n{body}\n```"
    for i in range(0, len(text), 1900):  # Discord messages max out at 2000 chars
        chunk = text[i:i + 1900]
        if i > 0:
            chunk = "```\n" + chunk
        if not chunk.rstrip().endswith("```"):
            chunk += "\n```"
        requests.post(url, json={"content": chunk}, timeout=20).raise_for_status()


def send_ifttt(title: str, body: str, strategy: str, key: str, event: str) -> None:
    url = f"https://maker.ifttt.com/trigger/{event}/with/key/{key}"
    payload = {"value1": title, "value2": body[:1000], "value3": strategy}
    requests.post(url, json=payload, timeout=20).raise_for_status()


def notify(title: str, body: str, strategy: str, channels: list[str]) -> list[str]:
    """Send to each requested channel that is configured. Returns the channels that were sent."""
    sent = []
    if "discord" in channels:
        url = os.environ.get("DISCORD_WEBHOOK_URL")
        if url:
            send_discord(title, body, url)
            sent.append("discord")
        else:
            log.warning("DISCORD_WEBHOOK_URL not set - skipping Discord")
    if "ifttt" in channels:
        key = os.environ.get("IFTTT_KEY")
        if key:
            send_ifttt(title, body, strategy, key, os.environ.get("IFTTT_EVENT", "asx_signal"))
            sent.append("ifttt")
        else:
            log.warning("IFTTT_KEY not set - skipping IFTTT")
    return sent
