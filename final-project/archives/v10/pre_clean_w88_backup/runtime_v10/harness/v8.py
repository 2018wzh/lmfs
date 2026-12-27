"""Runtime switches. V8_DEFAULT=0 gives a V7 control arm."""

import os


def on(name):
    if name in {"MATH_V2", "ARENA_P0", "OBJECT_COMP", "OBJECT_ADAPTIVE", "ARC_DSL_V2"}:
        return False
    return os.getenv("V8_" + name, os.getenv("V8_DEFAULT", "1")) == "1"
