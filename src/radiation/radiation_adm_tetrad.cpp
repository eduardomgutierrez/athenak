//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_adm_tetrad.cpp
//! \brief Eulerian tetrad and transport geometry from the ADM fields, for
//!        radiation/geometry = adm.  The kernels are Hengrui Zhu's dyn_radiation ADM
//!        branch of SetOrthonormalTetrad (project/m1_vs_boltzmann); adm_geom_rate is
//!        added here for the multi-frequency redshift.

#include <math.h>
#include <float.h>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "driver/driver.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "z4c/tmunu.hpp"
#include "z4c/z4c.hpp"
#include "radiation.hpp"
#include "radiation_adm_geometry.hpp"

namespace radiation {
//----------------------------------------------------------------------------------------
//! \fn  void Radiation::SetADMTetrad()
//! \brief Fill tet_c, tetcov_c, the face transport speeds tet_d?_x?f, sqrt(gamma), the
//!        angular drift na, norm_to_tet and adm_geom_rate from pmy_pack->padm.

void Radiation::SetADMTetrad() {
  auto &size = pmy_pack->pmb->mb_size;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;
  int &ie = indcs.ie;
  int &js = indcs.js;
  int &je = indcs.je;
  int &ks = indcs.ks;
  int &ke = indcs.ke;
  int &nmb = pmy_pack->nmb_thispack;

  int nang1 = prgeo->nangles - 1;
  auto &num_neighbors_ = prgeo->num_neighbors;
  auto nh_c_ = nh_c;

  auto &adm_ = pmy_pack->padm->adm;
  auto tet_c_ = tet_c;
  auto tetcov_c_ = tetcov_c;
  auto sqrt_detg_c_ = sqrt_detg_c;
  auto adm_alpha_c_ = adm_alpha_c;
  auto adm_beta_u_c_ = adm_beta_u_c;
  auto adm_g_dd_c_ = adm_g_dd_c;
  auto adm_g_uu_c_ = adm_g_uu_c;
  auto adm_K_dd_c_ = adm_K_dd_c;
  auto adm_cotriad_c_ = adm_cotriad_c;
  par_for("rad_adm_tet_c",DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real beta[3] = {adm_.beta_u(m,0,k,j,i),
                    adm_.beta_u(m,1,k,j,i),
                    adm_.beta_u(m,2,k,j,i)};
    Real g3d[6] = {adm_.g_dd(m,0,0,k,j,i), adm_.g_dd(m,0,1,k,j,i),
                   adm_.g_dd(m,0,2,k,j,i), adm_.g_dd(m,1,1,k,j,i),
                   adm_.g_dd(m,1,2,k,j,i), adm_.g_dd(m,2,2,k,j,i)};
    Real e[4][4], e_cov[4][4];
    BuildADMEulerianTetrad(adm_.alpha(m,k,j,i), beta, g3d, e, e_cov);
    Real detg = adm::SpatialDet(g3d[S11], g3d[S12], g3d[S13],
                                g3d[S22], g3d[S23], g3d[S33]);
    Real detginv = 1.0/fmax(detg, adm_metric_floor);
    Real guu[6];
    adm::SpatialInv(detginv, g3d[S11], g3d[S12], g3d[S13],
                    g3d[S22], g3d[S23], g3d[S33],
                    &guu[S11], &guu[S12], &guu[S13],
                    &guu[S22], &guu[S23], &guu[S33]);
    Real cotriad[3][3];
    BuildADMCoTriad(g3d[S11], g3d[S12], g3d[S13],
                    g3d[S22], g3d[S23], g3d[S33], cotriad);
    for (int d1=0; d1<4; ++d1) {
      for (int d2=0; d2<4; ++d2) {
        tet_c_   (m,d1,d2,k,j,i) = e[d1][d2];
        tetcov_c_(m,d1,d2,k,j,i) = e_cov[d1][d2];
      }
    }
    sqrt_detg_c_(m,k,j,i) = sqrt(fmax(detg, adm_metric_floor));
    adm_alpha_c_(m,k,j,i) = adm_.alpha(m,k,j,i);
    for (int a=0; a<3; ++a) {
      adm_beta_u_c_(m,a,k,j,i) = beta[a];
      for (int b=0; b<3; ++b) {
        adm_g_dd_c_(m,a,b,k,j,i) = adm_.g_dd(m,a,b,k,j,i);
        adm_g_uu_c_(m,a,b,k,j,i) = guu[Sym3Index(a,b)];
        adm_K_dd_c_(m,a,b,k,j,i) = adm_.vK_dd(m,a,b,k,j,i);
        adm_cotriad_c_(m,a,b,k,j,i) = cotriad[a][b];
      }
    }
  });

  auto adm_grad_alpha_c_ = adm_grad_alpha_c;
  auto adm_grad_beta_u_c_ = adm_grad_beta_u_c;
  auto adm_grad_g_dd_c_ = adm_grad_g_dd_c;
  auto adm_grad_g_uu_c_ = adm_grad_g_uu_c;
  auto adm_grad_cotriad_c_ = adm_grad_cotriad_c;
  auto adm_dt_cotriad_c_ = adm_dt_cotriad_c;
  bool multi_d = pmy_pack->pmesh->multi_d;
  bool three_d = pmy_pack->pmesh->three_d;
  par_for("rad_adm_grad_cache",DevExeSpace(),
  0,(nmb-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    int im[3] = {(i > 0) ? i-1 : i, j, k};
    int ip[3] = {(i < n1-1) ? i+1 : i, j, k};
    int jm[3] = {i, (j > 0) ? j-1 : j, k};
    int jp[3] = {i, (j < n2-1) ? j+1 : j, k};
    int km[3] = {i, j, (k > 0) ? k-1 : k};
    int kp[3] = {i, j, (k < n3-1) ? k+1 : k};
    Real inv_dx[3] = {
        1.0 / (size.d_view(m).dx1 *
               ((ip[0] == im[0]) ? 1.0 : static_cast<Real>(ip[0] - im[0]))),
        multi_d ? 1.0 / (size.d_view(m).dx2 *
                         ((jp[1] == jm[1]) ? 1.0 : static_cast<Real>(jp[1] - jm[1])))
                : 0.0,
        three_d ? 1.0 / (size.d_view(m).dx3 *
                         ((kp[2] == km[2]) ? 1.0 : static_cast<Real>(kp[2] - km[2])))
                : 0.0};
    int lo[3][3] = {
        {im[0], im[1], im[2]},
        {jm[0], jm[1], jm[2]},
        {km[0], km[1], km[2]}
    };
    int hi[3][3] = {
        {ip[0], ip[1], ip[2]},
        {jp[0], jp[1], jp[2]},
        {kp[0], kp[1], kp[2]}
    };

    Real grad_gdd[3][3][3];
    Real grad_beta[3][3];
    for (int d=0; d<3; ++d) {
      const bool active = (d == 0) || (d == 1 && multi_d) || (d == 2 && three_d);
      adm_grad_alpha_c_(m,d,k,j,i) = active ?
        (adm_alpha_c_(m,hi[d][2],hi[d][1],hi[d][0]) -
         adm_alpha_c_(m,lo[d][2],lo[d][1],lo[d][0]))*inv_dx[d] : 0.0;
      for (int a=0; a<3; ++a) {
        grad_beta[d][a] = active ?
          (adm_beta_u_c_(m,a,hi[d][2],hi[d][1],hi[d][0]) -
           adm_beta_u_c_(m,a,lo[d][2],lo[d][1],lo[d][0]))*inv_dx[d] : 0.0;
        adm_grad_beta_u_c_(m,3*d+a,k,j,i) = grad_beta[d][a];
        for (int b=0; b<3; ++b) {
          const int sym = Sym3Index(a,b);
          grad_gdd[d][a][b] = active ?
            (adm_g_dd_c_(m,a,b,hi[d][2],hi[d][1],hi[d][0]) -
             adm_g_dd_c_(m,a,b,lo[d][2],lo[d][1],lo[d][0]))*inv_dx[d] : 0.0;
          adm_grad_g_dd_c_(m,6*d+sym,k,j,i) = grad_gdd[d][a][b];
          adm_grad_g_uu_c_(m,6*d+sym,k,j,i) = active ?
            (adm_g_uu_c_(m,a,b,hi[d][2],hi[d][1],hi[d][0]) -
             adm_g_uu_c_(m,a,b,lo[d][2],lo[d][1],lo[d][0]))*inv_dx[d] : 0.0;
        }
      }
    }

    for (int d=0; d<3; ++d) {
      for (int a=0; a<3; ++a) {
        for (int b=0; b<3; ++b) {
          adm_grad_cotriad_c_(m,9*d+3*a+b,k,j,i) =
            ((d == 0) || (d == 1 && multi_d) || (d == 2 && three_d)) ?
            (adm_cotriad_c_(m,a,b,hi[d][2],hi[d][1],hi[d][0]) -
             adm_cotriad_c_(m,a,b,lo[d][2],lo[d][1],lo[d][0]))*inv_dx[d] : 0.0;
        }
      }
    }

    Real beta_d[3] = {0.0, 0.0, 0.0};
    for (int a=0; a<3; ++a) {
      for (int b=0; b<3; ++b) {
        beta_d[a] += adm_g_dd_c_(m,a,b,k,j,i)*adm_beta_u_c_(m,b,k,j,i);
      }
    }
    Real grad_beta_d[3][3];
    for (int d=0; d<3; ++d) {
      for (int a=0; a<3; ++a) {
        grad_beta_d[d][a] = 0.0;
        for (int b=0; b<3; ++b) {
          grad_beta_d[d][a] += grad_gdd[d][a][b]*adm_beta_u_c_(m,b,k,j,i)
                             + adm_g_dd_c_(m,a,b,k,j,i)*grad_beta[d][b];
        }
      }
    }

    Real dgdt[3][3];
    for (int a=0; a<3; ++a) {
      for (int b=0; b<3; ++b) {
        Real conn_ab = 0.0;
        Real conn_ba = 0.0;
        for (int c=0; c<3; ++c) {
          Real gamma_cab = 0.0;
          Real gamma_cba = 0.0;
          for (int e=0; e<3; ++e) {
            gamma_cab += 0.5*adm_g_uu_c_(m,c,e,k,j,i)*
              (grad_gdd[a][b][e] + grad_gdd[b][a][e] - grad_gdd[e][a][b]);
            gamma_cba += 0.5*adm_g_uu_c_(m,c,e,k,j,i)*
              (grad_gdd[b][a][e] + grad_gdd[a][b][e] - grad_gdd[e][b][a]);
          }
          conn_ab += gamma_cab*beta_d[c];
          conn_ba += gamma_cba*beta_d[c];
        }
        Real d_a_beta_b = grad_beta_d[a][b] - conn_ab;
        Real d_b_beta_a = grad_beta_d[b][a] - conn_ba;
        dgdt[a][b] = -2.0*adm_alpha_c_(m,k,j,i)*adm_K_dd_c_(m,a,b,k,j,i)
                   + d_a_beta_b + d_b_beta_a;
      }
    }

    Real dco_dt[3][3];
    BuildADMCoTriadDerivative(adm_g_dd_c_(m,0,0,k,j,i),
                              adm_g_dd_c_(m,0,1,k,j,i),
                              adm_g_dd_c_(m,0,2,k,j,i),
                              adm_g_dd_c_(m,1,1,k,j,i),
                              adm_g_dd_c_(m,1,2,k,j,i),
                              adm_g_dd_c_(m,2,2,k,j,i),
                              dgdt[0][0], dgdt[0][1], dgdt[0][2],
                              dgdt[1][1], dgdt[1][2], dgdt[2][2],
                              dco_dt);
    for (int a=0; a<3; ++a) {
      for (int b=0; b<3; ++b) {
        adm_dt_cotriad_c_(m,3*a+b,k,j,i) = dco_dt[a][b];
      }
    }
  });

  if (is_hydro_enabled || is_mhd_enabled) {
    auto norm_to_tet_ = norm_to_tet;
    par_for("rad_adm_norm_to_tet",DevExeSpace(),
    0,(nmb-1),ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      for (int a=0; a<4; ++a) {
        for (int b=0; b<4; ++b) {
          norm_to_tet_(m,a,b,k,j,i) = 0.0;
        }
      }
      norm_to_tet_(m,0,0,k,j,i) = 1.0;
      for (int a=0; a<3; ++a) {
        for (int b=0; b<3; ++b) {
          norm_to_tet_(m,a+1,b+1,k,j,i) = adm_cotriad_c_(m,a,b,k,j,i);
        }
      }
    });
  }

  if (angular_fluxes) {
    auto uflux = prgeo->unit_flux_cart;
    auto nh_f_ = nh_f;
    auto na_ = na;
    par_for("rad_adm_na",DevExeSpace(),0,(nmb-1),ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real beta[3] = {adm_beta_u_c_(m,0,k,j,i), adm_beta_u_c_(m,1,k,j,i),
                      adm_beta_u_c_(m,2,k,j,i)};
      Real triad[3][3];
      Real cotriad[3][3];
      for (int a=0; a<3; ++a) {
        for (int b=0; b<3; ++b) {
          triad[b][a] = tet_c_(m,a+1,b+1,k,j,i);
          cotriad[a][b] = adm_cotriad_c_(m,a,b,k,j,i);
        }
      }
      Real grad_alpha[3] = {adm_grad_alpha_c_(m,0,k,j,i),
                            adm_grad_alpha_c_(m,1,k,j,i),
                            adm_grad_alpha_c_(m,2,k,j,i)};
      Real grad_beta[3][3];
      Real grad_guu[3][3][3];
      Real grad_cotriad[3][3][3];
      Real dt_cotriad[3][3];
      for (int d=0; d<3; ++d) {
        for (int a=0; a<3; ++a) {
          grad_beta[d][a] = adm_grad_beta_u_c_(m,3*d+a,k,j,i);
          for (int b=0; b<3; ++b) {
            grad_guu[d][a][b] = adm_grad_g_uu_c_(m,6*d+Sym3Index(a,b),k,j,i);
            grad_cotriad[d][a][b] = adm_grad_cotriad_c_(m,9*d+3*a+b,k,j,i);
          }
        }
      }
      for (int a=0; a<3; ++a) {
        for (int b=0; b<3; ++b) {
          dt_cotriad[a][b] = adm_dt_cotriad_c_(m,3*a+b,k,j,i);
        }
      }
      Real q0[3];
      Real q1[3][3];
      Real q2[3][3][3];
      BuildADMGeodesicAngularCoeffs(adm_alpha_c_(m,k,j,i), beta, triad, cotriad,
                                    grad_alpha, grad_beta, grad_guu, grad_cotriad,
                                    dt_cotriad, q0, q1, q2);
      for (int n=0; n<=nang1; ++n) {
        for (int nb=0; nb<num_neighbors_.d_view(n); ++nb) {
          Real ell[3] = {nh_f_.d_view(n,nb,1), nh_f_.d_view(n,nb,2),
                         nh_f_.d_view(n,nb,3)};
          Real edge_t[3] = {uflux.d_view(n,nb,0), uflux.d_view(n,nb,1),
                            uflux.d_view(n,nb,2)};
          na_(m,n,k,j,i,nb) =
            ADMGeodesicAngularSpeedFromCoeffs(ell, edge_t, triad, q0, q1, q2);
        }
      }
    });
  }

  auto tet_d1_x1f_ = tet_d1_x1f;
  auto sqrt_detg_x1f_ = sqrt_detg_x1f;
  par_for("rad_adm_x1f",DevExeSpace(),0,(nmb-1),ks,ke,js,je,is,(ie+1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real g3d[6], beta[3], alpha;
    adm::Face1Metric(m, k, j, i, adm_.g_dd, adm_.beta_u, adm_.alpha, g3d, beta, alpha);
    Real coeff[4];
    BuildADMFaceTransportCoeffs(0, alpha, beta, g3d, coeff);
    for (int d = 0; d < 4; ++d) {
      tet_d1_x1f_(m, d, k, j, i) = coeff[d];
    }
    sqrt_detg_x1f_(m,k,j,i) = ADMDetSqrt(g3d[S11], g3d[S12], g3d[S13],
                                         g3d[S22], g3d[S23], g3d[S33]);
  });

  auto tet_d2_x2f_ = tet_d2_x2f;
  auto sqrt_detg_x2f_ = sqrt_detg_x2f;
  if (pmy_pack->pmesh->multi_d) {
    par_for("rad_adm_x2f",DevExeSpace(),0,(nmb-1),ks,ke,js,(je+1),is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real g3d[6], beta[3], alpha;
      adm::Face2Metric(m, k, j, i, adm_.g_dd, adm_.beta_u, adm_.alpha, g3d, beta,
                       alpha);
      Real coeff[4];
      BuildADMFaceTransportCoeffs(1, alpha, beta, g3d, coeff);
      for (int d = 0; d < 4; ++d) {
        tet_d2_x2f_(m, d, k, j, i) = coeff[d];
      }
      sqrt_detg_x2f_(m,k,j,i) = ADMDetSqrt(g3d[S11], g3d[S12], g3d[S13],
                                           g3d[S22], g3d[S23], g3d[S33]);
    });
  }

  auto tet_d3_x3f_ = tet_d3_x3f;
  auto sqrt_detg_x3f_ = sqrt_detg_x3f;
  if (pmy_pack->pmesh->three_d) {
    par_for("rad_adm_x3f",DevExeSpace(),0,(nmb-1),ks,(ke+1),js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real g3d[6], beta[3], alpha;
      adm::Face3Metric(m, k, j, i, adm_.g_dd, adm_.beta_u, adm_.alpha, g3d, beta,
                       alpha);
      Real coeff[4];
      BuildADMFaceTransportCoeffs(2, alpha, beta, g3d, coeff);
      for (int d = 0; d < 4; ++d) {
        tet_d3_x3f_(m, d, k, j, i) = coeff[d];
      }
      sqrt_detg_x3f_(m,k,j,i) = ADMDetSqrt(g3d[S11], g3d[S12], g3d[S13],
                                           g3d[S22], g3d[S23], g3d[S33]);
    });
  }


  // d ln(nu)/dt along each ray: the per-angle ADM energy source, and the frequency
  // velocity of the multi-frequency redshift (radiation_fluxes.cpp)
  auto adm_geom_rate_ = adm_geom_rate;
  par_for("rad_adm_geom_rate",DevExeSpace(),0,(nmb-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real kdd[3][3];
    for (int a=0; a<3; ++a) {
      for (int b=0; b<3; ++b) {
        kdd[a][b] = adm_K_dd_c_(m,a,b,k,j,i);
      }
    }
    Real grad_alpha[3] = {adm_grad_alpha_c_(m,0,k,j,i), adm_grad_alpha_c_(m,1,k,j,i),
                          adm_grad_alpha_c_(m,2,k,j,i)};
    for (int n=0; n<=nang1; ++n) {
      Real s[3] = {0.0, 0.0, 0.0};
      for (int a=0; a<3; ++a) {
        for (int d=0; d<3; ++d) {
          s[d] += tet_c_(m,a+1,d+1,k,j,i)*nh_c_.d_view(n,a+1);
        }
      }
      adm_geom_rate_(m,n,k,j,i) = ADMRedshiftRate(adm_alpha_c_(m,k,j,i), s, kdd,
                                                  grad_alpha);
    }
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void Radiation::PrepareADMGeometry()
//! \brief Rebuild the geometry from the current ADM fields.  Called after initial data,
//!        restarts and mesh refinement, when those fields are final.  A time-dependent
//!        analytic metric is re-evaluated first; a stationary one is not, because its
//!        callback may only be valid while the problem generator runs (dyngr_tov keeps
//!        its TOV solution only for dynamic or adaptive runs).

void Radiation::PrepareADMGeometry() {
  if (use_adm_geometry && pmy_pack->pz4c == nullptr && pmy_pack->padm->is_dynamic) {
    pmy_pack->padm->SetADMVariables(pmy_pack);
  }
  SetOrthonormalTetrad();
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::PrepareGeometryTask(Driver *pdriver, int stage)
//! \brief Rebuild the ADM geometry at the start of every stage.  Queued as a start
//!        task so it reads the stage's ADM fields before Z4c_Z4c2ADM overwrites them.
//!        A stationary analytic metric needs no stage work.

TaskStatus Radiation::PrepareGeometryTask(Driver *pdriver, int stage) {
  if (!use_adm_geometry) return TaskStatus::complete;
  if (pmy_pack->pz4c == nullptr && !pmy_pack->padm->is_dynamic) {
    return TaskStatus::complete;
  }
  SetADMTetrad();
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::SetTmunu(Driver *pdriver, int stage)
//! \brief Add the radiation stress-energy to the Z4c source, as RadiationM1::SetTmunu
//!        does: the Eulerian E = sum I dOmega, S_i = sum I s_i dOmega and
//!        S_ij = sum I s_i s_j dOmega over species, groups and angles, with
//!        I = i0/sqrt(gamma).
//!        DynGRMHD::SetTmunu sets the fluid part first; this adds to it.

TaskStatus Radiation::SetTmunu(Driver *pdriver, int stage) {
  if (!backreact_tmunu || !use_adm_geometry || pmy_pack->ptmunu == nullptr) {
    return TaskStatus::complete;
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &ie = indcs.ie;
  int &js = indcs.js, &je = indcs.je;
  int &ks = indcs.ks, &ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nang = prgeo->nangles;
  int nsf = nspecies*nfreq;

  auto &tmunu = pmy_pack->ptmunu->tmunu;
  auto &i0_ = i0;
  auto &nh_c_ = nh_c;
  auto &tet_c_ = tet_c;
  auto &sqg_ = sqrt_detg_c;
  auto &adm_g_dd_c_ = adm_g_dd_c;
  auto &solid_angles_ = prgeo->solid_angles;
  auto &excise = pmy_pack->pcoord->coord_data.bh_excise;
  auto &rad_mask_ = pmy_pack->pcoord->excision_floor;

  par_for("rad_tmunu",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (excise && rad_mask_(m,k,j,i)) return;
    Real e = 0.0;
    Real s_d[3] = {0.0, 0.0, 0.0};
    Real s_dd[3][3] = {{0.0}};
    for (int n=0; n<nang; ++n) {
      // all species and groups of one ray share its direction
      Real w = 0.0;
      for (int sf=0; sf<nsf; ++sf) {
        w += i0_(m, sf*nang + n, k, j, i);
      }
      w *= solid_angles_.d_view(n);
      Real su[3] = {0.0, 0.0, 0.0};
      for (int a=0; a<3; ++a) {
        for (int d=0; d<3; ++d) {
          su[d] += tet_c_(m,a+1,d+1,k,j,i)*nh_c_.d_view(n,a+1);
        }
      }
      Real sl[3] = {0.0, 0.0, 0.0};
      for (int a=0; a<3; ++a) {
        for (int b=0; b<3; ++b) {
          sl[a] += adm_g_dd_c_(m,a,b,k,j,i)*su[b];
        }
      }
      e += w;
      for (int a=0; a<3; ++a) {
        s_d[a] += w*sl[a];
        for (int b=a; b<3; ++b) {
          s_dd[a][b] += w*sl[a]*sl[b];
        }
      }
    }
    Real ivol = 1.0/sqg_(m,k,j,i);
    tmunu.E(m,k,j,i) += e*ivol;
    for (int a=0; a<3; ++a) {
      tmunu.S_d(m,a,k,j,i) += s_d[a]*ivol;
      for (int b=a; b<3; ++b) {
        tmunu.S_dd(m,a,b,k,j,i) += s_dd[a][b]*ivol;
      }
    }
  });
  return TaskStatus::complete;
}

} // namespace radiation
