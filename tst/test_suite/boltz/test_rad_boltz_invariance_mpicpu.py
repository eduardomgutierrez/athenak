"""
MPI invariance of the Boltzmann solver (fp32 boundary buffers with
-DAthena_RAD_FP32=ON): the homogeneous-sphere problem of test_rad_boltz_invariance_cpu
on 4 ranks must reproduce the 1-rank run bitwise on every interior cell, with the full
ghost exchange and with nghost_comm = 2, and restarting on 4 ranks from a file written
by 4 ranks must reproduce the uninterrupted run.  With fp32 storage the compact
restart is also read back on 2 ranks (a different decomposition) and must reproduce
the uninterrupted run.
"""

import os
import shutil
import numpy as np
import pytest
import test_suite.testutils as testutils
from test_suite.boltz.boltz_common import rad_fp32_enabled
from test_suite.boltz.test_rad_boltz_invariance_cpu import CHEAP, interior
from test_suite.boltz.test_rad_boltz_invariance_cpu import data_section
from test_suite.boltz.test_rad_boltz_invariance_cpu import NHYD, NRAD, NCELL

input_file = "inputs/rad_boltz_sphere.athinput"


def mesh_and_data(path):
    """Standard restart of a run with a changing number of MeshBlocks, from the list of
    logical locations to the end (locations, costs, data size, then every MeshBlock's
    record including ghosts).  The mesh header structs before it are skipped: they are
    written raw and their unused fields hold uninitialised bytes."""
    with open(path, "rb") as fh:
        b = fh.read()
    h = b.index(b"\n", b.index(b"<par_end>")) + 1
    nmb = int(np.frombuffer(b[h:h + 4], dtype=np.int32)[0])
    record = (NHYD + NRAD) * NCELL**3 * 8
    start = len(b) - nmb * record - 8 - nmb * 4 - nmb * 16
    assert start > h, f"unexpected size of {path}"
    return nmb, b[start:]


def run(nrank, args):
    shutil.rmtree("rst", ignore_errors=True)
    assert testutils.mpi_run(input_file, CHEAP + args, threads=nrank), \
        f"sphere run on {nrank} ranks failed for {args}"


def restart(nrank, path):
    shutil.rmtree("rst", ignore_errors=True)
    os.makedirs("rst")
    shutil.copy(path, "rst/start.rst")
    cmd = ["mpirun", "-np", str(nrank), "./athena", "-r", "rst/start.rst"]
    assert testutils.run_command(cmd), f"restart from {path} on {nrank} ranks failed"


def test_rad_boltz_invariance_mpi():
    saved = []
    try:
        run(1, [])
        shutil.copy("rst/sphere.00002.rst", "mpi_ref_end.rst")
        saved.append("mpi_ref_end.rst")
        ref = interior("mpi_ref_end.rst")

        run(4, [])
        shutil.copy("rst/sphere.00001.rst", "mpi_mid4.rst")
        saved.append("mpi_mid4.rst")
        if not np.array_equal(interior("rst/sphere.00002.rst"), ref):
            pytest.fail("4 ranks differ from 1 rank")

        run(4, ["radiation/nghost_comm=2"])
        if not np.array_equal(interior("rst/sphere.00002.rst"), ref):
            pytest.fail("4 ranks with nghost_comm = 2 differ from 1 rank")

        restart(4, "mpi_mid4.rst")
        if not np.array_equal(interior("rst/sphere.00002.rst"), ref):
            pytest.fail("restart on 4 ranks differs from the uninterrupted run")

        if rad_fp32_enabled():
            run(4, ["radiation/nghost_comm=2", "radiation/restart_compact=true"])
            shutil.copy("rst/sphere.00001.rst", "mpi_cmid.rst")
            shutil.copy("rst/sphere.00002.rst", "mpi_cend.rst")
            saved += ["mpi_cmid.rst", "mpi_cend.rst"]
            for nrank in (4, 2):
                restart(nrank, "mpi_cmid.rst")
                if data_section("rst/sphere.00002.rst") != data_section("mpi_cend.rst"):
                    pytest.fail(f"compact restart on {nrank} ranks differs from the "
                                "uninterrupted run")
    finally:
        for f in saved:
            if os.path.exists(f):
                os.remove(f)
        shutil.rmtree("rst", ignore_errors=True)
        shutil.rmtree("bin", ignore_errors=True)
        testutils.cleanup()


def test_rad_boltz_amr_load_balance_mpi():
    """Adaptive refinement: blocks are created as the radiation spreads and are
    redistributed between ranks through the AMR load-balance buffers (radiation packed
    as floats with -DAthena_RAD_FP32=ON, and grown from lb_buffer_nmb = 1).  The final
    state on 4 ranks must equal the 1-rank run, where nothing migrates."""
    amr_input = "inputs/rad_boltz_sphere_amr.athinput"
    args = CHEAP + ["time/tlim=2.0", "output2/dt=2.0"]
    try:
        ends = []
        for nrank in (1, 4):
            shutil.rmtree("rst", ignore_errors=True)
            assert testutils.mpi_run(amr_input, args, threads=nrank), \
                f"AMR sphere run on {nrank} ranks failed"
            shutil.copy("rst/sphere_amr.00001.rst", f"amr_end_{nrank}.rst")
            ends.append(f"amr_end_{nrank}.rst")
        if mesh_and_data(ends[0]) != mesh_and_data(ends[1]):
            pytest.fail("AMR run on 4 ranks differs from 1 rank")
    finally:
        for nrank in (1, 4):
            if os.path.exists(f"amr_end_{nrank}.rst"):
                os.remove(f"amr_end_{nrank}.rst")
        shutil.rmtree("rst", ignore_errors=True)
        shutil.rmtree("bin", ignore_errors=True)
        testutils.cleanup()
