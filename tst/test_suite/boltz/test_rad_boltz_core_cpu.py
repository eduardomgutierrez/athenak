"""
Unit tests for the pointwise geometry of the Boltzmann (discrete-ordinates) solver.

Geodesic-grid quadrature moments (sum w = 4 pi, sum w n = 0, sum w nn = 4 pi/3 delta
for every level, rotated or not), the geometry = adm tetrad on a metric with
off-diagonal gamma_ij, shift and varying lapse (orthonormality, e_(0) = n, the lowered
tetrad, sqrt(det gamma)), the per-angle redshift rate alpha K_ij s^i s^j - s^i d_i
alpha, and the intensity storage type (float with -DAthena_RAD_FP32=ON).  The pgen
exits non-zero if any check fails; nothing is evolved.
"""

import test_suite.testutils as testutils


def test_rad_boltz_core():
    input_file = "inputs/ut_rad_boltz_core.athinput"
    assert testutils.run(input_file), "rad_boltz_core unit tests failed"
