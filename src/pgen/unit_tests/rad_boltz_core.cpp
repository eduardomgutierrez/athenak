//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_boltz_core.cpp
//  \brief Unit tests for the pointwise geometry of the discrete-ordinates (Boltzmann)
//         radiation solver: angular quadrature, the geometry = adm tetrad, the per-angle
//         redshift rate, and the storage type of the intensities.
//
//  Nothing is evolved.  The pgen writes a chosen metric into <adm>, calls
//  Radiation::PrepareADMGeometry once and checks what it produced against closed-form
//  answers, all on host mirrors.  It exits non-zero if any check fails, which is what
//  tst/test_suite/boltz/test_rad_boltz_core_cpu.py tests.
//
//   1. Quadrature.  The geodesic grid is centrally and icosahedrally symmetric, so for
//      every level (rotated or not) sum w = 4 pi, sum w n^i = 0 and sum w n^i n^j =
//      (4 pi/3) delta^ij hold to roundoff.  The last one is what makes an isotropic
//      field have P = E/3, i.e. the S_N solver's diffusion limit.
//   2. Tetrad.  On a metric with off-diagonal gamma_ij, a shift and a varying lapse,
//      e_(a)^mu e_(b)^nu g_mu nu = eta_ab, e_(0) = n (the Eulerian normal), tetcov_c is
//      the lowered tetrad and sqrt_detg_c = sqrt(det gamma).  On flat space with zero
//      shift and unit lapse the tetrad is the identity.
//   3. Redshift rate.  adm_geom_rate is alpha K_ij s^i s^j - s^i d_i alpha with s^i the
//      coordinate direction of each ray.  The lapse is linear in x, so the centred
//      difference used for d_i alpha is exact and the check is to roundoff.  With
//      K_ij = -H gamma_ij and alpha = 1 every ray redshifts at exactly -H.
//   4. Storage.  RadReal is float when built with -DAthena_RAD_FP32=ON and Real
//      otherwise, i0 holds RadReal, and a value stored in i0 reads back with at most
//      the rounding of that type.

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>

#include "athena.hpp"
#include "globals.hpp"
#include "coordinates/adm.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "radiation/radiation.hpp"

namespace {

int nfail = 0;
int nrun = 0;

// absolute check: |got - want| <= tol
void Check(const std::string &what, Real got, Real want, Real tol) {
  ++nrun;
  Real err = fabs(got - want);
  bool ok = (err <= tol) && std::isfinite(got);
  if (!ok) { ++nfail; }
  std::cout << (ok ? "  [ ok ] " : "  [FAIL] ") << std::left << std::setw(52) << what
            << std::right << std::scientific << std::setprecision(6)
            << " got " << got << "  want " << want << "  err " << err
            << "  tol " << tol << std::endl;
}

// the metric written into <adm> for sections 2 and 3: positive-definite gamma_ij with
// all off-diagonals nonzero, shift, lapse linear in x, constant K_ij
struct TestMetric {
  bool flat;
  Real hubble;
  KOKKOS_INLINE_FUNCTION
  void Fill(Real x, Real y, Real z, Real &alpha, Real beta[3], Real g[3][3],
            Real k[3][3]) const {
    if (flat) {
      alpha = 1.0;
      for (int a=0; a<3; ++a) {
        beta[a] = 0.0;
        for (int b=0; b<3; ++b) {
          g[a][b] = (a == b) ? 1.0 : 0.0;
          k[a][b] = -hubble*g[a][b];
        }
      }
      return;
    }
    alpha = 0.7 + 0.1*x;
    beta[0] = 0.10 + 0.05*y;
    beta[1] = -0.20 + 0.03*z;
    beta[2] = 0.15 - 0.04*x;
    g[0][0] = 1.30 + 0.1*y*y;  g[1][1] = 1.10 + 0.05*z;  g[2][2] = 0.90 + 0.05*x*x;
    g[0][1] = g[1][0] = 0.20;
    g[0][2] = g[2][0] = -0.10 + 0.02*z;
    g[1][2] = g[2][1] = 0.15;
    Real kk[6] = {0.03, -0.01, 0.02, -0.04, 0.05, 0.01};
    k[0][0] = kk[0]; k[0][1] = k[1][0] = kk[1]; k[0][2] = k[2][0] = kk[2];
    k[1][1] = kk[3]; k[1][2] = k[2][1] = kk[4]; k[2][2] = kk[5];
  }
};

void FillADM(MeshBlockPack *pmbp, const TestMetric tm) {
  auto &adm = pmbp->padm->adm;
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int n1 = indcs.nx1 + 2*indcs.ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  par_for("ut_boltz_adm", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1,
          0, n1-1, KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // cell centres continued into the ghost zones
    Real x = size.d_view(m).x1min + (i - is + 0.5)*size.d_view(m).dx1;
    Real y = size.d_view(m).x2min + (j - js + 0.5)*size.d_view(m).dx2;
    Real z = size.d_view(m).x3min + (k - ks + 0.5)*size.d_view(m).dx3;
    Real a, b[3], g[3][3], kk[3][3];
    tm.Fill(x, y, z, a, b, g, kk);
    adm.alpha(m,k,j,i) = a;
    adm.psi4(m,k,j,i) = 1.0;
    for (int p=0; p<3; ++p) {
      adm.beta_u(m,p,k,j,i) = b[p];
      for (int q=p; q<3; ++q) {
        adm.g_dd(m,p,q,k,j,i) = g[p][q];
        adm.vK_dd(m,p,q,k,j,i) = kk[p][q];
      }
    }
  });
}

void TestQuadrature() {
  std::cout << "--- 1. geodesic-grid quadrature moments" << std::endl;
  for (int rot=0; rot<2; ++rot) {
    for (int lev=rot; lev<=4; ++lev) {  // nlevel 0 cannot rotate
      GeodesicGrid g(lev, rot == 1, false);
      Real s0 = 0.0, s1[3] = {0.0, 0.0, 0.0}, s2[3][3] = {{0.0}};
      for (int n=0; n<g.nangles; ++n) {
        Real w = g.solid_angles.h_view(n);
        Real p[3] = {g.cart_pos.h_view(n,0), g.cart_pos.h_view(n,1),
                     g.cart_pos.h_view(n,2)};
        s0 += w;
        for (int a=0; a<3; ++a) {
          s1[a] += w*p[a];
          for (int b=0; b<3; ++b) s2[a][b] += w*p[a]*p[b];
        }
      }
      std::string tag = "nlevel " + std::to_string(lev) + (rot ? " rotated" : "") +
                        " (" + std::to_string(g.nangles) + " angles)";
      Check(tag + " sum w / 4pi", s0/(4.0*M_PI), 1.0, 1.0e-12);
      Real m1 = 0.0, m2 = 0.0;
      for (int a=0; a<3; ++a) {
        m1 = fmax(m1, fabs(s1[a])/(4.0*M_PI));
        for (int b=0; b<3; ++b) {
          m2 = fmax(m2, fabs(s2[a][b]/(4.0*M_PI) - ((a == b) ? 1.0/3.0 : 0.0)));
        }
      }
      Check(tag + " max|sum w n|/4pi", m1, 0.0, 1.0e-13);
      Check(tag + " max|sum w nn/4pi - delta/3|", m2, 0.0, 1.0e-13);
    }
  }
}

void TestTetrad(MeshBlockPack *pmbp, const TestMetric tm) {
  auto *prad = pmbp->prad;
  FillADM(pmbp, tm);
  prad->PrepareADMGeometry();
  auto tet = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->tet_c);
  auto tcov = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->tetcov_c);
  auto sqg = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->sqrt_detg_c);
  auto rate = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->adm_geom_rate);
  auto nh = prad->nh_c.h_view;
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto size_h = pmbp->pmb->mb_size.h_view;
  int nang = prad->prgeo->nangles;
  Real e_orth = 0.0, e_norm = 0.0, e_cov = 0.0, e_sqg = 0.0, e_rate = 0.0, e_id = 0.0;
  for (int m=0; m<pmbp->nmb_thispack; ++m) {
    for (int k=indcs.ks; k<=indcs.ke; ++k) for (int j=indcs.js; j<=indcs.je; ++j)
    for (int i=indcs.is; i<=indcs.ie; ++i) {
      Real x = size_h(m).x1min + (i - indcs.is + 0.5)*size_h(m).dx1;
      Real y = size_h(m).x2min + (j - indcs.js + 0.5)*size_h(m).dx2;
      Real z = size_h(m).x3min + (k - indcs.ks + 0.5)*size_h(m).dx3;
      Real a, b[3], g[3][3], kk[3][3];
      tm.Fill(x, y, z, a, b, g, kk);
      // 4-metric g_mu nu from (alpha, beta^i, gamma_ij)
      Real bl[3] = {0.0, 0.0, 0.0};
      for (int p=0; p<3; ++p) for (int q=0; q<3; ++q) bl[p] += g[p][q]*b[q];
      Real g4[4][4];
      g4[0][0] = -a*a + bl[0]*b[0] + bl[1]*b[1] + bl[2]*b[2];
      for (int p=0; p<3; ++p) {
        g4[0][p+1] = g4[p+1][0] = bl[p];
        for (int q=0; q<3; ++q) g4[p+1][q+1] = g[p][q];
      }
      for (int ta=0; ta<4; ++ta) {
        for (int tb=0; tb<4; ++tb) {
          Real dot = 0.0;
          for (int mu=0; mu<4; ++mu) for (int nu=0; nu<4; ++nu)
            dot += tet(m,ta,mu,k,j,i)*tet(m,tb,nu,k,j,i)*g4[mu][nu];
          Real eta = (ta != tb) ? 0.0 : ((ta == 0) ? -1.0 : 1.0);
          e_orth = fmax(e_orth, fabs(dot - eta));
        }
        for (int mu=0; mu<4; ++mu) {
          Real low = 0.0;
          for (int nu=0; nu<4; ++nu) low += g4[mu][nu]*tet(m,ta,nu,k,j,i);
          e_cov = fmax(e_cov, fabs(tcov(m,ta,mu,k,j,i) - low));
          if (tm.flat) {
            e_id = fmax(e_id, fabs(tet(m,ta,mu,k,j,i) - ((ta == mu) ? 1.0 : 0.0)));
          }
        }
      }
      // e_(0) is the Eulerian normal n^mu = (1/alpha, -beta^i/alpha)
      e_norm = fmax(e_norm, fabs(tet(m,0,0,k,j,i) - 1.0/a));
      for (int p=0; p<3; ++p)
        e_norm = fmax(e_norm, fabs(tet(m,0,p+1,k,j,i) + b[p]/a));
      Real detg = adm::SpatialDet(g[0][0], g[0][1], g[0][2], g[1][1], g[1][2], g[2][2]);
      e_sqg = fmax(e_sqg, fabs(sqg(m,k,j,i) - sqrt(detg)));
      // redshift rate: alpha K_ij s^i s^j - s^i d_i alpha, d_i alpha = (0.1, 0, 0) for
      // the curved metric (exact under centred differencing) and 0 for the flat one
      Real dalpha[3] = {tm.flat ? 0.0 : 0.1, 0.0, 0.0};
      for (int n=0; n<nang; ++n) {
        Real s[3] = {0.0, 0.0, 0.0};
        for (int p=0; p<3; ++p)
          for (int ta=1; ta<4; ++ta) s[p] += tet(m,ta,p+1,k,j,i)*nh(n,ta);
        Real want = -(s[0]*dalpha[0] + s[1]*dalpha[1] + s[2]*dalpha[2]);
        for (int p=0; p<3; ++p) for (int q=0; q<3; ++q) want += a*kk[p][q]*s[p]*s[q];
        if (tm.flat) want = -tm.hubble;
        e_rate = fmax(e_rate, fabs(rate(m,n,k,j,i) - want));
      }
    }
  }
  std::string tag = tm.flat ? "flat: " : "curved: ";
  Check(tag + "max|e_a.e_b - eta_ab|", e_orth, 0.0, 1.0e-12);
  Check(tag + "max|e_(0) - n|", e_norm, 0.0, 1.0e-12);
  Check(tag + "max|tetcov - g.tet|", e_cov, 0.0, 1.0e-12);
  Check(tag + "max|sqrt_detg - sqrt(det gamma)|", e_sqg, 0.0, 1.0e-12);
  Check(tag + "max|adm_geom_rate - (aK_ss - s.da)|", e_rate, 0.0, 1.0e-12);
  if (tm.flat) Check(tag + "max|tetrad - identity|", e_id, 0.0, 0.0);
}

void TestStorage(MeshBlockPack *pmbp) {
  std::cout << "--- 4. intensity storage type" << std::endl;
  constexpr bool want_float = (RAD_FP32_ENABLED != 0);
  using Stored = typename std::remove_reference<
      decltype(pmbp->prad->i0)>::type::non_const_value_type;
  ++nrun;
  bool ok = std::is_same<Stored, RadReal>::value &&
            (std::is_same<RadReal, float>::value == want_float) &&
            (want_float || std::is_same<RadReal, Real>::value);
  if (!ok) ++nfail;
  std::cout << (ok ? "  [ ok ] " : "  [FAIL] ") << "i0 holds RadReal, sizeof(RadReal) = "
            << sizeof(RadReal) << " (RAD_FP32_ENABLED = " << RAD_FP32_ENABLED << ")"
            << std::endl;
  // round trip through i0: exact in fp64, one float rounding in fp32
  const Real v = 1.0 + 1.0/3.0;
  auto i0 = pmbp->prad->i0;
  Kokkos::deep_copy(Kokkos::subview(i0, 0, 0, 0, 0, 0), static_cast<RadReal>(v));
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                               Kokkos::subview(i0, 0, 0, 0, 0, 0));
  Real tol = want_float ? 0.5*v*std::numeric_limits<float>::epsilon() : 0.0;
  Check("i0 store/load of 4/3", static_cast<Real>(h()), v, tol);
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::RadBoltzCore

void ProblemGenerator::RadBoltzCore(ParameterInput *pin, const bool restart) {
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->prad == nullptr || pmbp->padm == nullptr ||
      !pmbp->prad->use_adm_geometry) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "rad_boltz_core needs <radiation> with geometry = adm and <adm>"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  std::cout << std::endl << "=== rad_boltz_core unit tests" << std::endl;
  TestQuadrature();
  std::cout << "--- 2./3. ADM tetrad and redshift rate" << std::endl;
  TestTetrad(pmbp, TestMetric{false, 0.0});
  TestTetrad(pmbp, TestMetric{true, 0.5});
  TestStorage(pmbp);
  std::cout << "=== rad_boltz_core: " << nrun - nfail << " / " << nrun << " passed"
            << std::endl;
  if (nfail > 0) std::exit(EXIT_FAILURE);
}
