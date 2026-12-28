"""Coffre de l'assistant de discussion : les clés de modèles, chiffrées, publiées avec la page.

La page est publique et statique : elle ne peut pas lire les secrets du dépôt, et y écrire les clés en
clair les donnerait à tout le monde. À la demande de l'utilisateur, l'automatisation qui construit la page
chiffre donc les deux clés avec son code secret (secret GitHub `CODE_ASSISTANT`) et publie le résultat dans
`cles.json`. Dans son navigateur, l'assistant demande ce code et déchiffre les clés sur place : ni le code
ni les clés en clair ne quittent le navigateur, sauf les clés vers le service qu'elles ouvrent.

Ce que cela protège, et ce que cela ne protège pas : le fichier chiffré est public. Quelqu'un peut le
télécharger et essayer des codes chez lui, sans limite de tentatives. La seule protection est la longueur
du code : la dérivation de clé est rendue lente exprès (600 000 tours), mais un code court ou fait de
chiffres tomberait en quelques minutes. Un code trop faible est donc refusé : rien n'est publié.

Procédés standards, ceux du navigateur (WebCrypto) : PBKDF2-HMAC-SHA256 pour dériver la clé de chiffrement
à partir du code, AES-256-GCM pour chiffrer. Aucun procédé maison.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import unicodedata
from datetime import datetime, timezone

VERSION = 1
ITERATIONS = 600_000
MIN_LENGTH = 14
CONTEXT = b"tableau-de-bord/cles/v1"  # lie le texte chiffré à cet usage
SERVICES = ("anthropic", "openrouter")


def normalise(code: str) -> str:
    """Même écriture du code des deux côtés (page et automatisation) : accents composés, sans espaces autour."""
    return unicodedata.normalize("NFC", code or "").strip()


def strength_problem(code: str) -> str | None:
    """Pourquoi ce code est trop faible pour protéger un fichier public, ou None s'il convient."""
    code = normalise(code)
    if len(code) < MIN_LENGTH:
        return (f"le code fait {len(code)} caractères : il en faut au moins {MIN_LENGTH}, par exemple quatre mots sans rapport entre eux")
    if code.isdigit():
        return "le code n'est fait que de chiffres : ajoutez des mots"
    if len(set(code.lower())) < 8:
        return "le code répète trop les mêmes caractères : il en faut au moins huit différents"
    return None


def _key(code: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", normalise(code).encode("utf-8"), salt, iterations, dklen=32)


def seal(keys: dict[str, str], code: str, iterations: int = ITERATIONS) -> dict:
    """Chiffre les clés avec le code. Refuse un code trop faible (ValueError)."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    problem = strength_problem(code)
    if problem:
        raise ValueError(problem)
    kept = {name: value for name, value in keys.items() if name in SERVICES and value}
    if not kept:
        raise ValueError("aucune clé à protéger")
    salt, iv = os.urandom(16), os.urandom(12)
    data = AESGCM(_key(code, salt, iterations)).encrypt(iv, json.dumps(kept, separators=(",", ":")).encode("utf-8"), CONTEXT)
    encode = lambda raw: base64.b64encode(raw).decode("ascii")  # noqa: E731
    return {"v": VERSION, "kdf": "PBKDF2-SHA256", "cipher": "AES-256-GCM", "iterations": iterations, "salt": encode(salt), "iv": encode(iv),
            "data": encode(data), "services": sorted(kept), "made_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def unseal(vault: dict, code: str) -> dict[str, str]:
    """Déchiffre un coffre (sert aux essais : en usage réel, c'est le navigateur qui déchiffre)."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    decode = base64.b64decode
    try:
        raw = AESGCM(_key(code, decode(vault["salt"]), int(vault["iterations"]))).decrypt(decode(vault["iv"]), decode(vault["data"]), CONTEXT)
    except InvalidTag:
        raise ValueError("code incorrect") from None
    return json.loads(raw)
