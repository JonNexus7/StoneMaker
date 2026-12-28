"""Pattern engines. Each module provides ROLES, PARAMS, NEEDS_NEAREST, generate() and build_parts()."""
from . import granite, jade, marble, weathered

ENGINES = {"jade": jade, "marble": marble, "granite": granite, "weathered": weathered}


def get(name):
    try:
        return ENGINES[name]
    except KeyError:
        raise ValueError("unknown engine %r (choose from %s)" % (name, ", ".join(ENGINES))) from None


def defaults(name):
    import copy
    return {k: copy.deepcopy(v[0]) for k, v in get(name).PARAMS.items()}
