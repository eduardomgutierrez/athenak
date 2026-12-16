"""
Regression test: Boltzmann (S_N, 12 groups x 12 angles) + bns_nurates single zone.

The counterpart of test_suite/m1/test_m1_singlezone_nurates: five identical cells of
hot, neutron-rich matter (rho = 1.619e-5, T = 50 MeV, Y_e = 0.1, SFHo test table)
start with no neutrinos and exchange energy and lepton number with four species until
they reach equilibrium.  Flat space, fluid at rest, geometry = adm.  Checks:

  * every cell stays identical;
  * total energy tau + sum_s E_s is conserved;
  * lepton number is conserved: D Y_e changes by -m_b (N_nue - N_anue), one m_b;
  * the final state is stationary, with nu_x and anti-nu_x equal;
  * the equilibrium (Y_e, T, E_s) matches the reference.  It also agrees with the grey
    M1 test's equilibrium for the same zone (Y_e 0.27601, T 42.488, E within 0.5%),
    since an optically thick zone equilibrates to thermodynamics, not to the scheme.

With -DAthena_RAD_FP32=ON the stored intensities round to float every stage, which
sets a floor of ~1e-7 per step on both conservation laws, so the tolerances there are
the fp32 ones.  (The lepton-number handoff must use the stored, rounded increment; a
cell at equilibrium does not distinguish that from the unrounded one, so this test
bounds the fp32 floor rather than catching that particular mistake.)

Needs -D Athena_ENABLE_NURATES=ON; skipped otherwise.
"""

import glob
import numpy as np
import pytest
import test_suite.testutils as testutils
from test_suite.boltz.boltz_common import nurates_enabled, rad_fp32_enabled, read_tab

input_file = "inputs/rad_boltz_singlezone_nurates.athinput"

# equilibrium of this run, fp64 CPU build, bns_nurates 7da55a84 (nonthermal-separation);
# the CI fetches that commit, so bump both together
REFERENCE = {"Y_e": 0.276826, "T": 42.5028,
             "E": [1.9661e-07, 6.2085e-07, 7.0360e-07, 7.0361e-07]}
REF_RTOL = 2e-3


def read_outputs():
    out = []
    for f in sorted(glob.glob("tab/singlezone.mhd_u.*.tab")):
        t, data = read_tab(f)
        if out and t == out[-1][0]:
            continue
        for v in ("mhd_w", "rad_m1_moments"):
            data.update(read_tab(f.replace("mhd_u", v))[1])
        out.append((t, data))
    return out


def test_rad_boltz_singlezone_nurates():
    if not nurates_enabled():
        pytest.skip("build does not have Athena_ENABLE_NURATES=ON")
    fp32 = rad_fp32_enabled()
    tol_e, tol_lep = (1e-5, 1e-5) if fp32 else (1e-12, 1e-10)
    try:
        testutils.cleanup()
        assert testutils.run(input_file), "single zone run failed"
        outputs = read_outputs()
        assert len(outputs) == 9, f"expected 9 dump times, found {len(outputs)}"

        E = [f"E:{s}" for s in range(4)]
        _, d0 = outputs[0]
        etot0 = d0["ener"][0] + sum(d0[e][0] for e in E)
        mb = []
        for t, d in outputs:
            for name, val in d.items():
                assert np.all(np.isfinite(val)), f"{name} not finite at t={t}"
                assert np.ptp(val) == 0.0, f"{name} differs between cells at t={t}"
            etot = d["ener"][0] + sum(d[e][0] for e in E)
            if abs(etot - etot0) > tol_e * abs(etot0):
                pytest.fail(f"total energy changed by {(etot - etot0) / etot0:g} "
                            f"at t={t}")
            if t > 0:
                dlep = d["N:0"][0] - d["N:1"][0]
                mb.append(-(d["r_00"][0] - d0["r_00"][0]) / dlep)
        mb = np.array(mb)
        if np.ptp(mb) > tol_lep * abs(mb.mean()):
            pytest.fail(f"lepton number not conserved: D Y_e / (N_nue - N_anue) "
                        f"varies by {np.ptp(mb) / mb.mean():g}")

        _, prev = outputs[-3]
        _, last = outputs[-1]
        column = {"Y_e": "s_00", "T": "temperature"}
        got = {key: last[col][0] for key, col in column.items()}
        for key, col in column.items():
            change = abs(got[key] - prev[col][0])
            if change > 1e-4 * got[key]:
                pytest.fail(f"{key} still changing at the end of the run: {change:g}")
        nux, anux = last["E:2"][0], last["E:3"][0]
        if abs(nux - anux) > 1e-4 * nux:
            pytest.fail(f"nu_x and anti-nu_x differ: {nux:g} vs {anux:g}")
        for key in got:
            if abs(got[key] - REFERENCE[key]) > REF_RTOL * REFERENCE[key]:
                pytest.fail(f"equilibrium {key} = {got[key]:g}, "
                            f"reference {REFERENCE[key]:g}")
        for s, ref in enumerate(REFERENCE["E"]):
            val = last[f"E:{s}"][0]
            if abs(val - ref) > REF_RTOL * ref:
                pytest.fail(f"equilibrium E_{s} = {val:g}, reference {ref:g}")
    finally:
        testutils.cleanup()
