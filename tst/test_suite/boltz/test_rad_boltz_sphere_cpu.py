"""
Regression test: homogeneous radiating sphere (Smit, Cernohorsky & Dullemond 1997)
against the exact discrete-ordinates solution.

Every ray of the steady state carries I_n = B (1 - exp(-kappa s_n)), s_n its chord
inside the sphere, so E = sum_n w_n I_n is known exactly for the same quadrature and
the error measures the spatial discretisation alone (no ray effects).  The pgen
compares at 1.25 < r < 2.5 and exits non-zero if the L1 relative error exceeds
problem/tol_l1.  With 12 angles on this grid (16^3 root, one refined level over the
sphere) the error is 0.284; it falls to 0.157 at twice the resolution and is 0.23 with
42 angles.  Errors in the transport direction or normalisation give ~0.9.
"""

import shutil
import test_suite.testutils as testutils

input_file = "inputs/rad_boltz_sphere.athinput"


def test_rad_boltz_sphere():
    try:
        args = ["radiation/nlevel=1", "problem/tol_l1=0.33", "output2/dt=100.0"]
        assert testutils.run(input_file, args), "sphere error above tolerance"
    finally:
        shutil.rmtree("rst", ignore_errors=True)
        shutil.rmtree("bin", ignore_errors=True)
        testutils.cleanup()
