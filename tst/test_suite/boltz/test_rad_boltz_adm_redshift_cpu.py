"""
Regression test: geometry = adm transport and frequency advection against an exact
answer.

Flat gamma_ij with constant K_ij = -H gamma_ij makes every ray redshift at
d ln(nu)/dt = -H, so the mean energy of an isotropic neutrino spectrum must follow
exp(-H t) and N must stay constant up to what crosses nu_min.  Runs redshift
(H = 0.5), blueshift (H = -0.5) and the operator-split radiation update; at one e-fold
the 32-group, second-order frequency advection is accurate to 1.4e-2 in <e> and
2.6e-3 in N (both second order in the bin width, see the input), in fp64 and fp32
alike.  The pgen exits non-zero outside problem/tol_e and problem/tol_n.

Needs -D Athena_ENABLE_NURATES=ON (the neutrino frequency grid); skipped otherwise.
"""

import pytest
import test_suite.testutils as testutils
from test_suite.boltz.boltz_common import nurates_enabled

input_file = "inputs/rad_adm_redshift.athinput"


@pytest.mark.parametrize("args", [
    ["problem/hubble=0.5"],
    ["problem/hubble=-0.5", "problem/tol_e=0.007", "problem/tol_n=3.0e-4"],
    ["problem/hubble=0.5", "radiation/opsplit=true"],
])
def test_rad_boltz_adm_redshift(args):
    if not nurates_enabled():
        pytest.skip("build does not have Athena_ENABLE_NURATES=ON")
    assert testutils.run(input_file, args), f"redshift test failed for {args}"
