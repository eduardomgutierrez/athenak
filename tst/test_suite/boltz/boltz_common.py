"""
Helpers shared by the Boltzmann (discrete-ordinates) radiation tests.

The tests run from tst/build/src, so the build's configuration is one level up.
"""

import re
import numpy as np


def _read(path):
    try:
        with open(path) as fh:
            return fh.read()
    except OSError:
        return ""


def nurates_enabled():
    """True if the current build was configured with bns_nurates."""
    return "Athena_ENABLE_NURATES:BOOL=ON" in _read("../CMakeCache.txt")


def rad_fp32_enabled():
    """True if the current build stores the radiation intensities in fp32."""
    config = _read("../config.hpp")
    return re.search(r"#define\s+RAD_FP32_ENABLED\s+1", config) is not None


def read_tab(fname):
    """Return (time, {column name: array}) for one tab output."""
    with open(fname) as fh:
        line0, line1 = fh.readline(), fh.readline()
    t = float(re.search(r"time=([0-9.eE+-]+)", line0).group(1))
    names = line1.split()[1:]
    names = names[names.index("x3v") + 1:]
    d = np.loadtxt(fname, ndmin=2)[:, -len(names):]
    return t, dict(zip(names, d.T))
