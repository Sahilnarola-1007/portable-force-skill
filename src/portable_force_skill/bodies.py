"""Body registry: contract body name -> backend class.

The only module in this package that reaches robot code. Each backend is imported when it is
asked for, so the rest of the package (contract, tasks, tests that need no body) works without
any robot package installed.
"""

import importlib
import importlib.util

BODIES = {
    'kinova_gen3_7dof': ('kinova_py.body', 'KinovaGen3Body'),
}


def available(name):
    """True if the backend for body `name` can be imported here."""
    module, _ = BODIES[name]
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def make_body(name, **kwargs):
    """Construct the backend for body `name`; kwargs go to its constructor."""
    if name not in BODIES:
        raise ValueError(f'unknown body {name!r}; known: {sorted(BODIES)}')
    module, cls = BODIES[name]
    return getattr(importlib.import_module(module), cls)(**kwargs)
