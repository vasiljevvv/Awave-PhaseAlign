"""Launch the Awave PhaseAlign desktop application."""
from __future__ import annotations


def main() -> int:
    try:
        from .ui.main_window import run
    except ImportError as exc:
        if "PySide6" in str(exc):
            raise SystemExit("Для запуска интерфейса установите зависимости: pip install 'awave-phasealign[gui,audio]'") from exc
        raise
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
