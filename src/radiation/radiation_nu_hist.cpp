//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_nu_hist.cpp
//! \brief Neutrino energy and number luminosities through spheres, for user histories.
//!
//! ## Energy and number currents from i0
//!
//! i0 = n^0 n_0 I_g, with I_g the intensity of ray n integrated over the energy bin g
//! (radnu_coord in outputs/derived_variables.cpp divides by n0*n_0 the same way).  The bins
//! are *lab* bins: g is an interval of the energy eps measured by the tetrad observer
//! (radiation_nurates_remap.hpp), and a neutrino of ray n in bin g has the 4-momentum
//! p^mu = eps n^mu, with n^mu = e_(d)^mu nh^d (nh^0 = 1) the same for every group.  With
//! the distribution f and d^3p/eps = eps deps dOmega in the tetrad frame,
//!
//!   R^{mu nu} = int f p^mu p^nu d^3p/eps = sum_n sum_g I_g n^mu n^nu dOmega_n,
//!   N^mu      = int f p^mu      d^3p/eps = sum_n sum_g (I_g/eps_g) n^mu dOmega_n,
//!
//! since I_eps = eps^3 f.  Dividing by eps_g is done before n^mu projects the ray onto
//! the coordinate basis, i.e. in the frame where the bin is defined, so N^mu needs no
//! fluid velocity and no frame transformation.  The one approximation is
//! int_g (I_eps/eps) deps = I_g/eps_g, exact for a flat dI/deps inside the bin with
//!   eps_g = (e_hi - e_lo)/ln(e_hi/e_lo),
//! and good to < 1% for a smooth spectrum on bins of x1.4.  (The source term counts
//! lepton number at the geometric mean, FreqBinMidMeV; the two differ by 0.5% at x1.4.)
//! eps_g is in MeV, so N^mu is in code luminosity per MeV:
//!   Ndot [1/s] = value * (c^5/G [erg/s]) / (1 MeV [erg]),
//! the same for any mass unit.
//!
//! Energy at infinity: R^i_t = R^{i nu} g_{nu t} = sum I_g n^i n_t dOmega, and
//! I_g n_t = i0/n^0, so R^i_t = sum i0 n^i/n^0 dOmega -- the contraction of radnu_coord's
//! R^{i nu} with g_{nu t}, without the metric.

#include "radiation_nu_hist.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "config.hpp"
#include "mesh/mesh.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "radiation.hpp"
#include "radiation_multi_freq.hpp"
#include "coordinates/adm.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "radiation_m1/radiation_m1.hpp"
#include "radiation_m1/radiation_m1_helpers.hpp"
#if ENABLE_NURATES
#include "radiation_nurates.hpp"
#endif

namespace radiation {

namespace {
constexpr int kNuHistMaxSpecies = 4;
} // namespace

//----------------------------------------------------------------------------------------
//! \fn bool NuHistEnabled

bool NuHistEnabled(MeshBlockPack *pmbp) {
#if ENABLE_NURATES
  return (pmbp->prad != nullptr && pmbp->prad->use_nurates && pmbp->prad->multi_freq);
#else
  return false;
#endif
}

//----------------------------------------------------------------------------------------
//! \fn std::string NuHistSpeciesTag

std::string NuHistSpeciesTag(int isp, int nspecies) {
  if (nspecies == 3) {
    const char *tags[3] = {"nue", "anue", "nux"};  // heavy leptons merged in slot 2
    return tags[isp];
  }
  return "s" + std::to_string(isp);
}

//----------------------------------------------------------------------------------------
//! \fn void NuFluxMoments
//! \brief One device pass over i0: per cell and species, R^i_t and N^i (see file header)

void NuFluxMoments(MeshBlockPack *pmbp, DvceArray5D<Real> &mom) {
#if ENABLE_NURATES
  Radiation *prad = pmbp->prad;
  const int nsp = prad->nspecies;
  const int nfreq = prad->nfreq;
  const int nang = prad->prgeo->nangles;
  if (nsp > kNuHistMaxSpecies) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "neutrino history supports at most " << kNuHistMaxSpecies
              << " species" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // cells including ghost zones: the sphere interpolation stencil reaches into them
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int ng = indcs.ng;
  const int n1 = indcs.nx1 + 2*ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;
  const int nmb = pmbp->nmb_thispack;
  const int nvar = kNuHistVarsPerSpecies*nsp;
  if (static_cast<int>(mom.extent(0)) != nmb || static_cast<int>(mom.extent(1)) != nvar ||
      static_cast<int>(mom.extent(2)) != n3 || static_cast<int>(mom.extent(3)) != n2 ||
      static_cast<int>(mom.extent(4)) != n1) {
    Kokkos::realloc(mom, nmb, nvar, n3, n2, n1);
  }

  // 1/eps_g [1/MeV], eps_g the bin's mean energy for a flat dI/deps
  DvceArray1D<Real> inv_eps("nu_hist_inv_eps", nfreq);
  auto freq_grid_ = prad->freq_grid;
  const int freq_scale = prad->flag_fscale;
  Kokkos::parallel_for("nu_hist_eps", Kokkos::RangePolicy<>(DevExeSpace(), 0, nfreq),
  KOKKOS_LAMBDA(const int ifr) {
    Real e_lo, e_hi;
    FreqBinEdgesMeV(freq_grid_, ifr, nfreq, freq_scale, e_lo, e_hi);
    Real eps = (e_lo > 0.0 && e_hi > e_lo) ? (e_hi - e_lo)/log(e_hi/e_lo) : 0.5*e_hi;
    inv_eps(ifr) = 1.0/eps;
  });

  auto i0_ = prad->i0;
  auto nh_c_ = prad->nh_c;
  auto tet_c_ = prad->tet_c;
  auto tetcov_c_ = prad->tetcov_c;
  auto solid_angles_ = prad->prgeo->solid_angles;
  auto mom_ = mom;
  par_for("nu_hist_moments", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real acc[kNuHistVarsPerSpecies*kNuHistMaxSpecies];
    for (int v=0; v<kNuHistVarsPerSpecies*kNuHistMaxSpecies; ++v) acc[v] = 0.0;
    const Real n0 = tet_c_(m,0,0,k,j,i);
    for (int n=0; n<nang; ++n) {
      // coordinate components n^i of the ray and its covariant n_0
      Real nx = 0.0, ny = 0.0, nz = 0.0, n_0 = 0.0;
      for (int d=0; d<4; ++d) {
        Real nhd = nh_c_.d_view(n,d);
        nx  += tet_c_(m,d,1,k,j,i)*nhd;
        ny  += tet_c_(m,d,2,k,j,i)*nhd;
        nz  += tet_c_(m,d,3,k,j,i)*nhd;
        n_0 += tetcov_c_(m,d,0,k,j,i)*nhd;
      }
      const Real we = solid_angles_.d_view(n)/n0;   // i0*we*n^i -> R^i_t
      const Real wn = we/n_0;                       // i0*wn*n^i -> I n^i dOmega
      for (int isp=0; isp<nsp; ++isp) {
        Real se = 0.0, sn = 0.0;
        for (int ifr=0; ifr<nfreq; ++ifr) {
          Real ii = i0_(m,isp*nfreq*nang + getFreqAngIndex(ifr,n,nang),k,j,i);
          se += ii;
          sn += ii*inv_eps(ifr);
        }
        Real *a = &acc[kNuHistVarsPerSpecies*isp];
        a[0] += we*se*nx;  a[1] += we*se*ny;  a[2] += we*se*nz;
        a[3] += wn*sn*nx;  a[4] += wn*sn*ny;  a[5] += wn*sn*nz;
      }
    }
    for (int v=0; v<nvar; ++v) mom_(m,v,k,j,i) = acc[v];
  });
#else
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "neutrino history requires a build with bns_nurates" << std::endl;
  std::exit(EXIT_FAILURE);
#endif
}

//----------------------------------------------------------------------------------------
//! \fn bool M1NuHistEnabled

bool M1NuHistEnabled(MeshBlockPack *pmbp) {
#if ENABLE_NURATES
  return (pmbp->prad == nullptr && pmbp->pradm1 != nullptr && pmbp->padm != nullptr &&
          pmbp->pradm1->nspecies == 4);
#else
  return false;
#endif
}

//----------------------------------------------------------------------------------------
//! \fn void M1NuFluxMoments
//! \brief NuFluxMoments' moments from the grey M1 state.
//!
//! u0 holds the densitized Eulerian moments sqrt(gamma) (E, F_i, N) (radiation_m1_tmunu.cpp).
//! The stress tensor is assembled as M1's fluxes and the rad_m1_* outputs assemble it: the
//! closure P_ab from the stored Eddington factor chi, R_ab = E n_a n_b + F_a n_b + n_a F_b
//! + P_ab, so R^i_t = g^{i mu} R_{mu t}/sqrt(gamma).  The number current is the one M1
//! advects (radiation_m1_fluxes.cpp): N^mu = n f^mu, f^mu = u^mu + H^mu/J, with the
//! fluid-frame n = N/(Gamma sqrt(gamma)) and Gamma = W (E/J)(1 - F.v/E).  chi is the stored
//! Eddington factor, as the rad_m1_* outputs read it: with the implicit source TimeUpdate
//! leaves the post-source value in the interior; ghost cells lag one stage.  Excised cells
//! (radiation_mask) get zero moments.

void M1NuFluxMoments(MeshBlockPack *pmbp, DvceArray5D<Real> &mom, Real n_to_hist) {
#if ENABLE_NURATES
  using namespace radiationm1;
  RadiationM1 *pradm1 = pmbp->pradm1;
  const int nsp_m1 = pradm1->nspecies;   // nue, anue, nux, anux
  constexpr int nsp = 3;                 // history slots: nue, anue, nux + anux
  const int nvars_ = pradm1->nvars;

  // cells including ghost zones: the sphere interpolation stencil reaches into them
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int ng = indcs.ng;
  const int n1 = indcs.nx1 + 2*ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;
  const int nmb = pmbp->nmb_thispack;
  const int nvar = kNuHistVarsPerSpecies*nsp;
  if (static_cast<int>(mom.extent(0)) != nmb || static_cast<int>(mom.extent(1)) != nvar ||
      static_cast<int>(mom.extent(2)) != n3 || static_cast<int>(mom.extent(3)) != n2 ||
      static_cast<int>(mom.extent(4)) != n1) {
    Kokkos::realloc(mom, nmb, nvar, n3, n2, n1);
  }

  auto u0_ = pradm1->u0;
  auto chi_ = pradm1->chi;
  auto mask_ = pradm1->radiation_mask;
  auto &adm = pmbp->padm->adm;
  RadiationM1Params params_ = pradm1->params;
  DvceArray5D<Real> w0_;
  if (pmbp->pmhd != nullptr) {
    w0_ = pmbp->pmhd->w0;
  } else if (pmbp->phydro != nullptr) {
    w0_ = pmbp->phydro->w0;
  } else {
    w0_ = pradm1->w0;
  }
  auto mom_ = mom;
  par_for("m1_nu_hist_moments", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real acc[kNuHistVarsPerSpecies*nsp];
    for (int v=0; v<kNuHistVarsPerSpecies*nsp; ++v) acc[v] = 0.0;
    if (!mask_(m,k,j,i)) {
      // 4-metric, its inverse, shift and normal (as the rad_m1_* outputs)
      Real garr_dd[16];
      Real garr_uu[16];
      AthenaPointTensor<Real, TensorSymm::SYM2, 4, 2> g_uu{};
      AthenaPointTensor<Real, TensorSymm::SYM2, 4, 2> g_dd{};
      AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> beta_u{};
      AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> n_d{};
      const Real alp = adm.alpha(m,k,j,i);
      pack_n_d(alp, n_d);
      adm::SpacetimeMetric(
        alp, adm.beta_u(m,0,k,j,i), adm.beta_u(m,1,k,j,i), adm.beta_u(m,2,k,j,i),
        adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i), adm.g_dd(m,0,2,k,j,i),
        adm.g_dd(m,1,1,k,j,i), adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i), garr_dd);
      adm::SpacetimeUpperMetric(
        alp, adm.beta_u(m,0,k,j,i), adm.beta_u(m,1,k,j,i), adm.beta_u(m,2,k,j,i),
        adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i), adm.g_dd(m,0,2,k,j,i),
        adm.g_dd(m,1,1,k,j,i), adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i), garr_uu);
      for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
          g_dd(a,b) = garr_dd[a + b * 4];
          g_uu(a,b) = garr_uu[a + b * 4];
        }
      }
      pack_beta_u(adm.beta_u(m,0,k,j,i), adm.beta_u(m,1,k,j,i), adm.beta_u(m,2,k,j,i),
                  beta_u);
      const Real ivol = 1.0/sqrt(adm::SpatialDet(
        adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i), adm.g_dd(m,0,2,k,j,i),
        adm.g_dd(m,1,1,k,j,i), adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i)));

      // Lorentz factor, 4-velocity, 3-velocity, fluid projector
      AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> u_u{};
      AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> u_d{};
      AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> v_u{};
      AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> v_d{};
      AthenaPointTensor<Real, TensorSymm::NONE, 4, 2> proj_ud{};
      const Real w_lorentz = get_w_lorentz(w0_(m,IVX,k,j,i), w0_(m,IVY,k,j,i),
                                           w0_(m,IVZ,k,j,i), g_dd);
      pack_u_u(w_lorentz / alp,
               w0_(m,IVX,k,j,i) - w_lorentz * adm.beta_u(m,0,k,j,i) / alp,
               w0_(m,IVY,k,j,i) - w_lorentz * adm.beta_u(m,1,k,j,i) / alp,
               w0_(m,IVZ,k,j,i) - w_lorentz * adm.beta_u(m,2,k,j,i) / alp, u_u);
      pack_v_u(u_u(0), u_u(1), u_u(2), u_u(3), alp, adm.beta_u(m,0,k,j,i),
               adm.beta_u(m,1,k,j,i), adm.beta_u(m,2,k,j,i), v_u);
      tensor_contract(g_dd, u_u, u_d);
      tensor_contract(g_dd, v_u, v_d);
      calc_proj(u_d, u_u, proj_ud);

      for (int nuidx = 0; nuidx < nsp_m1; ++nuidx) {
        const Real E = u0_(m, CombinedIdx(nuidx, M1_E_IDX, nvars_), k, j, i);
        AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> F_d{};
        pack_F_d(beta_u(1), beta_u(2), beta_u(3),
                 u0_(m, CombinedIdx(nuidx, M1_FX_IDX, nvars_), k, j, i),
                 u0_(m, CombinedIdx(nuidx, M1_FY_IDX, nvars_), k, j, i),
                 u0_(m, CombinedIdx(nuidx, M1_FZ_IDX, nvars_), k, j, i), F_d);
        AthenaPointTensor<Real, TensorSymm::SYM2, 4, 2> P_dd{};
        apply_closure(g_dd, g_uu, n_d, w_lorentz, u_u, v_d, proj_ud, E, F_d,
                      chi_(m,nuidx,k,j,i), P_dd, params_);
        AthenaPointTensor<Real, TensorSymm::SYM2, 4, 2> T_dd{};
        assemble_rT(n_d, E, F_d, P_dd, T_dd);

        // number current, as M1 advects it
        Real J = calc_J_from_rT(T_dd, u_u);
        AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> H_d{};
        AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> H_u{};
        AthenaPointTensor<Real, TensorSymm::NONE, 4, 1> fnu_u{};
        calc_H_from_rT(T_dd, u_u, proj_ud, H_d);
        apply_floor(g_uu, J, H_d, params_);
        tensor_contract(g_uu, H_d, H_u);
        assemble_fnu(u_u, J, H_u, fnu_u, params_);
        const Real Gamma = compute_Gamma(w_lorentz, v_u, J, E, F_d, params_);
        const Real N = u0_(m, CombinedIdx(nuidx, M1_N_IDX, nvars_), k, j, i);
        const Real n_fl = N/Gamma*ivol*n_to_hist;

        Real *a = &acc[kNuHistVarsPerSpecies*((nuidx < 2) ? nuidx : 2)];
        for (int c = 1; c < 4; ++c) {
          Real rt = 0.0;
          for (int b = 0; b < 4; ++b) { rt += g_uu(c,b)*T_dd(b,0); }
          a[c-1] += rt*ivol;          // R^i_t
          a[c+2] += n_fl*fnu_u(c);    // N^i
        }
      }
    }
    for (int v=0; v<kNuHistVarsPerSpecies*nsp; ++v) mom_(m,v,k,j,i) = acc[v];
  });
#else
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "neutrino history requires a build with bns_nurates" << std::endl;
  std::exit(EXIT_FAILURE);
#endif
}

//----------------------------------------------------------------------------------------
//! \fn void NuSphereLuminosities
//! \brief Radial contraction on the sphere, with the dr/dx^i and sqrt(-g) of spherical KS
//!        used by TorusFluxes (src/pgen/gr_torus_compose.cpp)

void NuSphereLuminosities(SphericalGrid *grid, DvceArray5D<Real> &mom, int nspecies,
                          Real spin, Real *lum, Real *ndot) {
  for (int isp=0; isp<nspecies; ++isp) {
    lum[isp] = 0.0;
    ndot[isp] = 0.0;
  }
  grid->InterpolateToSphere(kNuHistVarsPerSpecies*nspecies, mom);
  const Real r = grid->radius;
  const Real r2 = SQR(r);
  const Real a2 = SQR(spin);
  for (int n=0; n<grid->nangles; ++n) {
    Real theta = grid->polar_pos.h_view(n,0);
    Real x1 = grid->interp_coord.h_view(n,0);
    Real x2 = grid->interp_coord.h_view(n,1);
    Real x3 = grid->interp_coord.h_view(n,2);
    Real rad2 = SQR(x1) + SQR(x2) + SQR(x3);
    Real drdx = r*x1/(2.0*r2 - rad2 + a2);
    Real drdy = r*x2/(2.0*r2 - rad2 + a2);
    Real drdz = (r*x3 + a2*x3/r)/(2.0*r2 - rad2 + a2);
    Real dw = grid->solid_angles.h_view(n)*(r2 + SQR(spin*cos(theta)));
    for (int isp=0; isp<nspecies; ++isp) {
      const int v = kNuHistVarsPerSpecies*isp;
      auto &iv = grid->interp_vals;
      Real rrt = drdx*iv.h_view(n,v  ) + drdy*iv.h_view(n,v+1) + drdz*iv.h_view(n,v+2);
      Real nr  = drdx*iv.h_view(n,v+3) + drdy*iv.h_view(n,v+4) + drdz*iv.h_view(n,v+5);
      lum[isp]  += -rrt*dw;
      ndot[isp] +=   nr*dw;
    }
  }
}

} // namespace radiation
