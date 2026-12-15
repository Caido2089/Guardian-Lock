"""Точка входа: python -m guardian  (или python GuardianLock.py)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from guardian import config as cfgmod
    from guardian import console_menu
    from guardian.app import GuardianApp
    from guardian.logging_setup import get, setup
    from guardian.paths import LOG_DIR
else:
    from . import config as cfgmod
    from . import console_menu
    from .app import GuardianApp
    from .logging_setup import get, setup
    from .paths import LOG_DIR


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="GuardianLock",
        description="Контроль присутствия владельца за ПК: узнаёт лицо и блокирует систему при отсутствии.",
    )
    parser.add_argument("--config", metavar="PATH", help="путь к settings.json")
    parser.add_argument("--no-preview", action="store_true", help="без окна превью (экономит CPU)")
    parser.add_argument("--demo", action="store_true", help="демо-камера вместо реальной")
    parser.add_argument("--dry-run", action="store_true", help="не блокировать систему, только логировать")
    parser.add_argument("--menu-only", action="store_true", help="только меню, без камеры")
    parser.add_argument("--set-password", metavar="PWD", help="задать пароль меню и выйти")
    parser.add_argument("--clear-password", action="store_true", help="снять пароль меню и выйти")
    parser.add_argument("--version", action="version", version="GuardianLock 3.0.0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_dir = Path(args.config).resolve().parent if args.config else None
    cfgmod.use_file(args.config)

    cfg = cfgmod.load(base_dir)
    setup(LOG_DIR / "guardian.log", to_file=bool(cfg.get("log_to_file", True)))
    log = get()

    if args.set_password is not None or args.clear_password:
        if args.clear_password:
            cfg["password_hash"] = ""
        else:
            cfg["password_hash"] = cfgmod.hash_password(args.set_password) if args.set_password else ""
        cfgmod.save(cfg, base_dir)
        log.info("Пароль меню %s", "установлен" if cfg["password_hash"] else "снят")
        return 0

    if args.no_preview:
        cfg["show_preview"] = False

    app = GuardianApp(cfg, dry_run=args.dry_run, demo=args.demo)
    if args.menu_only:
        console_menu.Menu(app, cfg).show()
        return 0
    return app.run(with_menu=True)


if __name__ == "__main__":
    raise SystemExit(main())
