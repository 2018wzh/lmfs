"""Runtime switches. V8_DEFAULT=0 gives a V7 control arm."""

import os


def on(name):
    return os.getenv("V8_" + name, os.getenv("V8_DEFAULT", "1")) == "1"
