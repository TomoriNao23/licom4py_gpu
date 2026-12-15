"""
File: loader.py
Description: Generic loading mixin for configuration classes, providing
    file-based and package-based configuration loading capabilities.

Author: Chtholly <mengleshan@mail.iap.ac.cn>
Created: 2025-09-03
Updated: 2025-09-03
"""

# Standard library imports
import configparser
import os
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any, Optional, Type, Union, get_args, get_origin


class LoaderMixin:
    """Generic loading/creation mixin to be inherited by config classes."""

    @classmethod
    def create(cls: Type, path: Optional[Union[str, Path]] = None, **overrides):
        if path is None:
            path = os.environ.get("LICOM_NAMELIST")
        if path is not None:
            return cls._load_from_file(Path(path).expanduser(), **overrides)
        return cls._load_from_package_file(anchor_file=Path(__file__), **overrides)

    @staticmethod
    def _enabled(field, values):
        return all(values.get(key) == value for key, value in field.metadata.get("when", {}).items())

    # Map Python types to ConfigParser getters
    _TYPE_GETTER = {
        int: configparser.ConfigParser.getint,
        str: configparser.ConfigParser.get,
        float: configparser.ConfigParser.getfloat,
        bool: configparser.ConfigParser.getboolean,
    }

    @classmethod
    def _parse_fields_from_config(
        cls: Type, config: configparser.ConfigParser, **overrides
    ) -> dict[str, Any]:
        """Parse dataclass init fields for 'cls' from a ConfigParser."""
        kwargs: dict[str, Any] = dict(overrides)
        for f in fields(cls):
            if not f.init:
                continue
            section = f.metadata.get("section") if f.metadata is not None else None
            if section is None or f.name in overrides:
                continue
            if kwargs.get("case") != "ocean" and not f.metadata.get("shared"):
                if section in ("input", "physics") or f.metadata.get("ocean"):
                    continue
            if not cls._enabled(f, kwargs):
                continue

            option = f.name
            alias = f.metadata.get("alias")
            if alias and config.has_option(section, alias):
                if config.has_option(section, option):
                    raise ValueError(f"[{section}] specifies both '{option}' and '{alias}'")
                option = alias

            f_type = f.type
            origin = get_origin(f_type)
            if origin is Union:
                args = tuple(a for a in get_args(f_type))
                if len(args) == 2 and type(None) in args:
                    actual_type = args[0] if args[1] is type(None) else args[1]
                    getter = cls._TYPE_GETTER[actual_type]
                    if config.has_option(section, option):
                        kwargs[f.name] = getter(config, section, option)
                    else:
                        kwargs[f.name] = f.default
                else:
                    getter = cls._TYPE_GETTER[f_type]
                    kwargs[f.name] = getter(config, section, option)
            else:
                getter = cls._TYPE_GETTER[f_type]
                if config.has_option(section, option):
                    kwargs[f.name] = getter(config, section, option, raw=f.metadata.get("raw", False))
                elif f.default != MISSING and f.default_factory == MISSING:
                    kwargs[f.name] = f.default
                elif f.default_factory != MISSING:
                    kwargs[f.name] = f.default_factory()
                else:
                    kwargs[f.name] = getter(config, section, option)

        if kwargs.get("case") == "ocean":
            from licom import NamelistError
            for name in config.sections():
                options = {f.name for f in fields(cls) if f.metadata.get("section") == name}
                unknown = set(config[name]) - options
                if name not in cls.namelist_local or unknown:
                    raise NamelistError(f"Unknown section or options [{name}] {sorted(unknown)}")
        return kwargs

    @classmethod
    def _load_from_file(cls: Type, path: Path, **overrides) -> Any:
        """Instantiate dataclass 'cls' from a configuration file."""
        config = configparser.ConfigParser()
        with path.open(encoding="utf-8") as stream:
            config.read_file(stream)
        kwargs = cls._parse_fields_from_config(config, **overrides)
        if "_source_dir" in cls.__dataclass_fields__:
            kwargs["_source_dir"] = path.resolve().parent
        return cls(**kwargs)

    @classmethod
    def _load_from_package_file(
        cls: Type, filename: str = "namelist", anchor_file: Optional[Path] = None, **overrides
    ) -> Any:
        """
        Instantiate dataclass 'cls' from the project-level scripts/ directory.
        Walks up 4 levels from loader.py (readnamelist/ → licom/ → src/ → project root)
        then resolves <root>/scripts/<filename>.
        """
        base = (
            anchor_file.resolve()
            if anchor_file is not None
            else Path(__file__).resolve()
        )
        project_root = base
        for _ in range(4):
            project_root = project_root.parent
        full_path = project_root / "scripts" / filename
        return cls._load_from_file(full_path, **overrides)
