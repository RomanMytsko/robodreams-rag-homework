from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    route: str | None
    reason: str


ROUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "access": (
        "парол",
        "акаунт",
        "account",
        "логін",
        "login",
        "mfa",
        "2fa",
        "доступ",
        "заблок",
    ),
    "network": (
        "vpn",
        "wi-fi",
        "wifi",
        "мереж",
        "інтернет",
        "route",
        "auth_failed",
        "mfa_required",
        "route_missing",
    ),
    "security": (
        "безпек",
        "фішинг",
        "phishing",
        "підозрі",
        "лист",
        "паролі",
        "персональн",
        "регульован",
        "видалення дан",
        "data deletion",
        "data exposure",
        "security",
    ),
    "service": (
        "ноутбук",
        "обладнан",
        "монітор",
        "док-станц",
        "заявк",
        "sla",
        "email",
        "mailbox",
        "пошта",
        "поштов",
        "onboarding",
        "offboarding",
        "hr",
        "співробітник",
        "hardware",
        "equipment",
    ),
}


def route_query(query: str) -> RouteDecision:
    normalized = query.casefold()
    scores: dict[str, int] = {}
    for route, keywords in ROUTE_KEYWORDS.items():
        scores[route] = sum(1 for keyword in keywords if keyword in normalized)

    route, score = max(scores.items(), key=lambda item: item[1])
    if score == 0:
        return RouteDecision(route=None, reason="No route keyword matched; search all documents.")
    return RouteDecision(route=route, reason=f"Matched {score} keyword(s) for route {route}.")


def infer_route_from_path(path: str) -> str:
    normalized = path.casefold()
    if "vpn" in normalized or "network" in normalized:
        return "network"
    if "password" in normalized or "mfa" in normalized or "access" in normalized:
        return "access"
    if "security" in normalized or "policy" in normalized:
        return "security"
    if "equipment" in normalized or "service" in normalized:
        return "service"
    if "email" in normalized or "mailbox" in normalized:
        return "service"
    if "onboarding" in normalized or "offboarding" in normalized:
        return "service"
    return "general"
