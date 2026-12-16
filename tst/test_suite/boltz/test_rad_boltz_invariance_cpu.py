"""
Bitwise invariance of the Boltzmann solver under changes that must not change the
answer, on the homogeneous-sphere problem with a static refined region and nghost = 4
(radiation only, the fluid is fixed):

  * <radiation>/nghost_comm = 2 against the full exchange (4): PLM reads two ghost
    layers, and prolongation/restriction must not reach the unexchanged ones;
  * restarting from a mid-run restart file against the uninterrupted run;
  * with -DAthena_RAD_FP32=ON, the compact restart (fp32, interior cells only, ghosts
    refilled by the boundary exchange) with nghost_comm = 2 against its uninterrupted
    run.  In an fp64 build restart_compact must be refused, since it would round.

The comparison is of the restart files written at the final time: they hold the full
evolved state in its stored precision.  A standard restart also holds the ghost cells,
and with nghost_comm = 2 the outer two layers are legitimately never exchanged, so
those runs are compared on the interior cells; compact files hold interiors only.
"""

import os
import shutil
import numpy as np
import pytest
import test_suite.testutils as testutils
from test_suite.boltz.boltz_common import rad_fp32_enabled

input_file = "inputs/rad_boltz_sphere.athinput"
CHEAP = ["radiation/nlevel=1", "time/tlim=1.0", "output1/dt=1.0", "output2/dt=0.5"]


# layout of the standard restart files of this setup: 64 MeshBlocks of 8^3 cells with
# 4 ghost layers, each record = 5 hydro then 12 radiation variables (fp64)
NMB, NHYD, NRAD, NCELL, NG = 64, 5, 12, 16, 4


def data_section(path):
    with open(path, "rb") as fh:
        b = fh.read()
    return b[b.index(b"<par_end>"):]


def interior(path):
    with open(path, "rb") as fh:
        b = fh.read()
    nbytes = NMB * (NHYD + NRAD) * NCELL**3 * 8
    assert len(b) - nbytes > b.index(b"<par_end>"), f"unexpected size of {path}"
    d = np.frombuffer(b[-nbytes:], dtype=np.float64)
    d = d.reshape(NMB, NHYD + NRAD, NCELL, NCELL, NCELL)
    s = slice(NG, NCELL - NG)
    return d[:, :, s, s, s]


def run(args):
    shutil.rmtree("rst", ignore_errors=True)
    assert testutils.run(input_file, CHEAP + args), f"sphere run failed for {args}"


def restart(path, args=()):
    shutil.rmtree("rst", ignore_errors=True)
    os.makedirs("rst")
    shutil.copy(path, "rst/start.rst")
    cmd = ["./athena", "-r", "rst/start.rst"] + list(args)
    assert testutils.run_command(cmd), f"restart from {path} failed"


def keep(src, dst):
    shutil.copy(src, dst)
    return dst


def test_rad_boltz_invariance():
    saved = []
    try:
        run([])
        ref_mid = keep("rst/sphere.00001.rst", "inv_ref_mid.rst")
        ref_end = keep("rst/sphere.00002.rst", "inv_ref_end.rst")
        saved += [ref_mid, ref_end]

        run(["radiation/nghost_comm=2"])
        if not np.array_equal(interior("rst/sphere.00002.rst"), interior(ref_end)):
            pytest.fail("nghost_comm = 2 changed the evolved state")

        restart(ref_mid)
        if not np.array_equal(interior("rst/sphere.00002.rst"), interior(ref_end)):
            pytest.fail("restart from t = 0.5 differs from the uninterrupted run")

        compact = ["radiation/nghost_comm=2", "radiation/restart_compact=true"]
        if not rad_fp32_enabled():
            shutil.rmtree("rst", ignore_errors=True)
            cmd = ["./athena", "-i", input_file] + CHEAP + compact
            if testutils.run_command(cmd):
                pytest.fail("restart_compact was accepted by an fp64-intensity build")
            return

        run(compact)
        c_mid = keep("rst/sphere.00001.rst", "inv_c_mid.rst")
        c_end = keep("rst/sphere.00002.rst", "inv_c_end.rst")
        saved += [c_mid, c_end]
        if os.path.getsize(c_end) >= os.path.getsize(ref_end):
            pytest.fail("compact restart file is not smaller than the standard one")
        restart(c_mid)
        if data_section("rst/sphere.00002.rst") != data_section(c_end):
            pytest.fail("compact restart from t = 0.5 differs from the uninterrupted run")
    finally:
        for f in saved:
            if os.path.exists(f):
                os.remove(f)
        shutil.rmtree("rst", ignore_errors=True)
        shutil.rmtree("bin", ignore_errors=True)
        testutils.cleanup()
