"""Сохранение архивов наблюдений при повторном и параллельном сборе."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


@contextmanager
def atomic_output(path):
    """Подменяем файл только после успешной записи, на том же диске."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".aqtmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def archive_lock(path):
    # Система отпускает блокировку даже при аварийном завершении сборщика.
    # Файл блокировки остаётся на месте, чтобы все процессы открывали один файл.
    with path.with_suffix(".csv.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def save_observations(frame, path, keys):
    """Обновляем совпавшие наблюдения и сохраняем даты из предыдущего сбора."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def indexed(rows):
        if rows[keys].isna().any().any():
            raise ValueError(f"{path.name}: у наблюдения отсутствует ключ")
        observations = rows.set_index(keys)
        if not observations.index.is_unique:
            raise ValueError(f"{path.name}: повторяется ключ наблюдения")
        return observations

    latest = indexed(frame)
    with archive_lock(path):
        if path.exists():
            previous = pd.read_csv(path)
            if set(previous.columns) != set(frame.columns):
                raise ValueError(f"{path.name}: набор столбцов изменился")
            previous = indexed(previous)
            # Частичный ответ сайта не должен заменить более полную строку CERNS.
            if "hours" in latest and "hours" in previous:
                old_hours = previous.hours.reindex(latest.index)
                latest = latest.loc[~latest.hours.fillna(0).lt(old_hours)]
            latest = latest.combine_first(previous)
        merged = latest.sort_index().reset_index()[frame.columns]
        if "is_complete" in merged:
            fields = [
                "temp_min_c",
                "temp_mean_c",
                "temp_max_c",
                "temp_anomaly_c",
                "precipitation_mm",
            ]
            merged["is_complete"] = merged[fields].notna().all(axis=1)
        with atomic_output(path) as temporary:
            merged.to_csv(temporary, index=False, encoding="utf-8-sig")
    return merged
