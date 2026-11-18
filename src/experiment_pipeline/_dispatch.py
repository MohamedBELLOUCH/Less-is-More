"""Lazy engine selection, shared by the four public stages."""
from importlib import import_module


def dispatch(stage, protocols, protocol, *args, **options):
    try:
        module, name = protocols[protocol]
    except (KeyError, TypeError):
        raise ValueError(
            f'{stage} protocol must be one of {", ".join(protocols)}; got {protocol!r}'
        ) from None
    return getattr(import_module(module), name)(*args, **options)
