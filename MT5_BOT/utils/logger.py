import logging
import os
import sys


def setup_logger(name: str = "smart_gambler", log_file: str = "logs/bot.log", level=logging.INFO) -> logging.Logger:
    """
    Configure a logger with both console (stdout) and rotating file handlers.

    Args:
        name:     Logger name / namespace.
        log_file: Path to the log file (directories are auto-created).
        level:    Minimum level to emit to console.

    Returns:
        Configured Logger instance.
    """
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)  # Capture everything; handlers filter

    if logger.handlers:
        return logger  # Avoid duplicate handlers on re-import

    # ── Console ──────────────────────────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # ── File (always DEBUG so we have full history) ──────────────
    try:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError as exc:
        logger.warning(f"Cannot create file handler ({log_file}): {exc}")

    return logger


# Module-level default logger – replace in main.py via setup_logger()
logger = setup_logger()
