import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Type


def get_logger_top(name: str, debug: bool = False) -> logging.Logger:
    logger = logging.getLogger(name)
    level = logging.DEBUG if debug else logging.INFO
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def retry_with_exponential_backoff(
    max_retries: int = 5,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: float = 0.1,
    exceptions: Tuple[Type[BaseException], ...] = (Exception,),
    logger: Optional[logging.Logger] = None,
) -> Callable:
    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            delay = initial_delay
            attempt = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    attempt += 1
                    if attempt > max_retries:
                        raise
                    sleep_time = min(max_delay, delay)
                    if jitter > 0:
                        sleep_time = sleep_time * (1 + random.uniform(-jitter, jitter))
                        sleep_time = max(0.0, sleep_time)
                    if logger:
                        logger.warning(
                            "Retry %d/%d after error: %s (sleep=%.2fs)",
                            attempt,
                            max_retries,
                            exc,
                            sleep_time,
                        )
                    time.sleep(sleep_time)
                    delay *= 2
        return wrapper

    return decorator


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def update_run_metadata(run_dir: Optional[Path], updates: Dict[str, Any]) -> None:
    if run_dir is None:
        return
    metadata_path = run_dir / "run_metadata.json"
    payload = load_json(metadata_path)
    payload.update(updates)
    write_json(metadata_path, payload)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
