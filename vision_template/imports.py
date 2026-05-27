from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from typing import Any


def load_import_path(path: str) -> Callable[..., Any]:
    if ":" not in path:
        raise ValueError(f"Import path must use 'module:attribute' format: {path!r}")
    module_name, attribute = path.split(":", 1)
    if not module_name or not attribute:
        raise ValueError(f"Import path must use 'module:attribute' format: {path!r}")
    module = importlib.import_module(module_name)
    value: Any = module
    for part in attribute.split("."):
        value = getattr(value, part)
    if not callable(value):
        raise TypeError(f"Imported object is not callable: {path!r}")
    return value


def call_factory(factory: Callable[..., Any], config: Any) -> Any:
    signature = inspect.signature(factory)
    required = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    if not required:
        return factory()
    return factory(config)
