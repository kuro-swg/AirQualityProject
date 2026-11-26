"""Чтение JSON из погодных сервисов."""

import json

import requests


def fetch_json(url, params, timeout=60):
    # Ограничиваем объём после распаковки. Годовой архив заметно больше прогноза.
    limit = 16 * 1024 * 1024
    with requests.get(
        url, params=params, timeout=(10, timeout), stream=True, allow_redirects=False
    ) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError(f"Погодный сервис вернул HTTP {response.status_code}")
        body = bytearray()
        for chunk in response.iter_content(65536):
            if len(body) + len(chunk) > limit:
                raise ValueError("Ответ погодного сервиса превышает 16 МиБ")
            body.extend(chunk)
    payload = json.loads(body)
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("Погодный сервис вернул неожиданный ответ")
    return payload
