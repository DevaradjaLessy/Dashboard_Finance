"""Envoi du rapport par message Telegram.

Mise en place (une fois) :
1. dans Telegram, écrire à @BotFather, commande /newbot : il fournit le jeton du bot
   -> TELEGRAM_BOT_TOKEN ;
2. envoyer un message quelconque à votre bot, puis ouvrir
   https://api.telegram.org/bot<JETON>/getUpdates : le champ chat.id donne
   -> TELEGRAM_CHAT_ID.

Les messages partent en texte brut : le Markdown de Telegram refuse beaucoup de
caractères courants et ferait échouer l'envoi.
"""

from __future__ import annotations

import logging
import re

import requests

from config import Settings, get_settings

log = logging.getLogger(__name__)

API_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_LENGTH = 4000  # limite Telegram : 4096 caractères par message


def split_message(text: str, limit: int = MAX_LENGTH) -> list[str]:
    """Découpe un long texte en messages, en coupant sur les fins de ligne."""
    chunks: list[str] = []
    current = ""
    for line in text.splitlines():
        while len(line) > limit:  # ligne isolée plus longue qu'un message
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if current and len(current) + len(line) + 1 > limit:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current.strip():
        chunks.append(current)
    return chunks


def markdown_to_text(markdown: str) -> str:
    """Allège le Markdown pour une lecture confortable en texte brut."""
    text = re.sub(r"^#{1,6}\s*", "", markdown, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"^\|[-| ]+\|$\n?", "", text, flags=re.MULTILINE)  # lignes de séparation des tableaux
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_configured(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    return bool(settings.telegram_bot_token and settings.telegram_chat_id)


def send_report(markdown: str, settings: Settings | None = None) -> bool:
    """Envoie un rapport. Renvoie False (sans lever d'erreur) si l'envoi échoue :
    une panne Telegram ne doit pas faire perdre l'analyse."""
    settings = settings or get_settings()
    if not is_configured(settings):
        log.warning("Telegram non configuré : TELEGRAM_BOT_TOKEN ou TELEGRAM_CHAT_ID manquant")
        return False

    url = API_URL.format(token=settings.telegram_bot_token)
    for chunk in split_message(markdown_to_text(markdown)):
        if not chunk.strip():  # Telegram refuse un message vide
            continue
        try:
            response = requests.post(
                url,
                json={
                    "chat_id": settings.telegram_chat_id,
                    "text": chunk,
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
        except requests.RequestException as exc:
            # Ne jamais journaliser l'URL ni l'exception brute : elles contiennent le jeton.
            log.error("envoi Telegram impossible (%s)", type(exc).__name__)
            return False
        if response.status_code != 200:
            log.error("Telegram a refusé le message (HTTP %s)", response.status_code)
            return False
    return True
