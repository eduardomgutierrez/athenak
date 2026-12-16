#ifndef RADIATION_RADIATION_ADM_GEOMETRY_HPP_
#define RADIATION_RADIATION_ADM_GEOMETRY_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_adm_geometry.hpp
//! \brief Eulerian (ADM) tetrad, face transport speeds and geodesic angular drift for
//!        radiation/geometry = adm.  Ported from Hengrui Zhu's dyn_radiation solver
//!        (IAS-Astrophysics/athenak, project/m1_vs_boltzmann, dyn_radiation_tetrad.cpp)
//!        without functional change; see docs/dyngr_radiation_design.md there.
//!
//! The tetrad is e_(0) = n (the Eulerian observer) and e_(a) = (0, E_(a)^i), with the
//! spatial triad from the Cholesky factor of gamma_ij.  A ray with tetrad direction
//! l^(a) then moves with coordinate speed alpha s^i - beta^i, s^i = E_(a)^i l^(a).

#include <math.h>

#include "athena.hpp"
#include "coordinates/adm.hpp"

namespace radiation {

constexpr Real adm_metric_floor = 1.0e-30;

KOKKOS_INLINE_FUNCTION
int Sym3Index(const int a, const int b) {
  const int i = (a < b) ? a : b;
  const int j = (a < b) ? b : a;
  if (i == 0 && j == 0) return 0;
  if (i == 0 && j == 1) return 1;
  if (i == 0 && j == 2) return 2;
  if (i == 1 && j == 1) return 3;
  if (i == 1 && j == 2) return 4;
  return 5;
}

KOKKOS_INLINE_FUNCTION
void BuildADMSpatialTriad(const Real gxx, const Real gxy, const Real gxz,
                          const Real gyy, const Real gyz, const Real gzz,
                          Real e[3][3]) {
  // Cholesky factorization gamma_ij = L_iA L_jA.  The columns of e=L^{-T}
  // map orthonormal-frame direction cosines into coordinate spatial vectors.
  const Real l00 = sqrt(fmax(gxx, adm_metric_floor));
  const Real l10 = gxy/l00;
  const Real l20 = gxz/l00;
  const Real l11 = sqrt(fmax(gyy - SQR(l10), adm_metric_floor));
  const Real l21 = (gyz - l20*l10)/l11;
  const Real l22 = sqrt(fmax(gzz - SQR(l20) - SQR(l21), adm_metric_floor));

  e[0][0] = 1.0/l00;
  e[1][0] = 0.0;
  e[2][0] = 0.0;

  e[0][1] = -l10/(l00*l11);
  e[1][1] = 1.0/l11;
  e[2][1] = 0.0;

  e[0][2] = l10*l21/(l00*l11*l22) - l20/(l00*l22);
  e[1][2] = -l21/(l11*l22);
  e[2][2] = 1.0/l22;
}

KOKKOS_INLINE_FUNCTION
void BuildADMCoTriad(const Real gxx, const Real gxy, const Real gxz,
                     const Real gyy, const Real gyz, const Real gzz,
                     Real co[3][3]) {
  // Cholesky factor gamma_ij = L_iA L_jA.  co[A][i] = L_iA maps
  // coordinate spatial vectors into the Eulerian orthonormal frame.
  const Real l00 = sqrt(fmax(gxx, adm_metric_floor));
  const Real l10 = gxy/l00;
  const Real l20 = gxz/l00;
  const Real l11 = sqrt(fmax(gyy - SQR(l10), adm_metric_floor));
  const Real l21 = (gyz - l20*l10)/l11;
  const Real l22 = sqrt(fmax(gzz - SQR(l20) - SQR(l21), adm_metric_floor));

  co[0][0] = l00;
  co[0][1] = l10;
  co[0][2] = l20;

  co[1][0] = 0.0;
  co[1][1] = l11;
  co[1][2] = l21;

  co[2][0] = 0.0;
  co[2][1] = 0.0;
  co[2][2] = l22;
}

KOKKOS_INLINE_FUNCTION
void BuildADMCoTriadDerivative(const Real gxx, const Real gxy, const Real gxz,
                               const Real gyy, const Real gyz, const Real gzz,
                               const Real dgxx, const Real dgxy, const Real dgxz,
                               const Real dgyy, const Real dgyz, const Real dgzz,
                               Real dco[3][3]) {
  const Real l00 = sqrt(fmax(gxx, adm_metric_floor));
  const Real l10 = gxy/l00;
  const Real l20 = gxz/l00;
  const Real l11 = sqrt(fmax(gyy - SQR(l10), adm_metric_floor));
  const Real l21 = (gyz - l20*l10)/l11;
  const Real l22 = sqrt(fmax(gzz - SQR(l20) - SQR(l21), adm_metric_floor));

  const Real dl00 = 0.5*dgxx/l00;
  const Real dl10 = (dgxy - l10*dl00)/l00;
  const Real dl20 = (dgxz - l20*dl00)/l00;
  const Real dl11 = 0.5*(dgyy - 2.0*l10*dl10)/l11;
  const Real dl21 = (dgyz - dl20*l10 - l20*dl10 - l21*dl11)/l11;
  const Real dl22 = 0.5*(dgzz - 2.0*l20*dl20 - 2.0*l21*dl21)/l22;

  dco[0][0] = dl00;
  dco[0][1] = dl10;
  dco[0][2] = dl20;

  dco[1][0] = 0.0;
  dco[1][1] = dl11;
  dco[1][2] = dl21;

  dco[2][0] = 0.0;
  dco[2][1] = 0.0;
  dco[2][2] = dl22;
}

KOKKOS_INLINE_FUNCTION
Real ADMDetSqrt(const Real gxx, const Real gxy, const Real gxz,
                const Real gyy, const Real gyz, const Real gzz) {
  return sqrt(fmax(adm::SpatialDet(gxx, gxy, gxz, gyy, gyz, gzz), adm_metric_floor));
}

KOKKOS_INLINE_FUNCTION
void BuildADMEulerianTetrad(const Real alpha, const Real beta[3], const Real g3d[6],
                            Real e[4][4], Real e_cov[4][4]) {
  Real triad[3][3];
  BuildADMSpatialTriad(g3d[S11], g3d[S12], g3d[S13],
                       g3d[S22], g3d[S23], g3d[S33], triad);

  for (int a=0; a<4; ++a) {
    for (int mu=0; mu<4; ++mu) {
      e[a][mu] = 0.0;
      e_cov[a][mu] = 0.0;
    }
  }

  e[0][0] = 1.0/alpha;
  for (int d=0; d<3; ++d) {
    e[0][d+1] = -beta[d]/alpha;
  }
  for (int a=0; a<3; ++a) {
    for (int d=0; d<3; ++d) {
      e[a+1][d+1] = triad[d][a];
    }
  }

  Real g4[16];
  adm::SpacetimeMetric(alpha, beta[0], beta[1], beta[2],
                       g3d[S11], g3d[S12], g3d[S13],
                       g3d[S22], g3d[S23], g3d[S33], g4);
  for (int a=0; a<4; ++a) {
    for (int mu=0; mu<4; ++mu) {
      for (int nu=0; nu<4; ++nu) {
        e_cov[a][mu] += g4[4*mu + nu]*e[a][nu];
      }
    }
  }
}

KOKKOS_INLINE_FUNCTION
void BuildADMFaceTransportCoeffs(const int dir, const Real alpha, const Real beta[3],
                                 const Real g3d[6], Real coeff[4]) {
  Real triad[3][3];
  BuildADMSpatialTriad(g3d[S11], g3d[S12], g3d[S13],
                       g3d[S22], g3d[S23], g3d[S33], triad);
  coeff[0] = -beta[dir];
  for (int a=0; a<3; ++a) {
    coeff[a+1] = alpha*triad[dir][a];
  }
}
KOKKOS_INLINE_FUNCTION
void BuildADMGeodesicAngularCoeffs(const Real alpha, const Real beta[3],
                                   const Real triad[3][3], const Real cotriad[3][3],
                                   const Real grad_alpha[3],
                                   const Real grad_beta[3][3],
                                   const Real grad_guu[3][3][3],
                                   const Real grad_cotriad[3][3][3],
                                   const Real dt_cotriad[3][3],
                                   Real q0[3], Real q1[3][3], Real q2[3][3][3]) {
  for (int i=0; i<3; ++i) {
    q0[i] = -grad_alpha[i];
    for (int a=0; a<3; ++a) {
      q1[i][a] = -dt_cotriad[a][i];
      q2[i][a][0] = 0.0;
      q2[i][a][1] = 0.0;
      q2[i][a][2] = 0.0;
    }
  }

  for (int i=0; i<3; ++i) {
    for (int a=0; a<3; ++a) {
      for (int j=0; j<3; ++j) {
        q1[i][a] += cotriad[a][j]*grad_beta[i][j];
      }
      for (int d=0; d<3; ++d) {
        q1[i][a] += beta[d]*grad_cotriad[d][a][i];
      }
    }
  }

  for (int i=0; i<3; ++i) {
    for (int a=0; a<3; ++a) {
      for (int b=0; b<3; ++b) {
        Real guu_coeff = 0.0;
        for (int j=0; j<3; ++j) {
          for (int k=0; k<3; ++k) {
            guu_coeff += cotriad[a][j]*cotriad[b][k]*grad_guu[i][j][k];
          }
        }
        q2[i][a][b] -= 0.5*alpha*guu_coeff;
        for (int d=0; d<3; ++d) {
          q2[i][a][b] -= alpha*triad[d][a]*grad_cotriad[d][b][i];
        }
      }
    }
  }
}

KOKKOS_INLINE_FUNCTION
Real ADMGeodesicAngularSpeedFromCoeffs(const Real ell[3], const Real edge_t[3],
                                       const Real triad[3][3],
                                       const Real q0[3], const Real q1[3][3],
                                       const Real q2[3][3][3]) {
  const Real ell0 = ell[0];
  const Real ell1 = ell[1];
  const Real ell2 = ell[2];
  Real q[3];
  for (int i=0; i<3; ++i) {
    q[i] = q0[i];
    for (int a=0; a<3; ++a) {
      q[i] += q1[i][a]*ell[a];
      for (int b=0; b<3; ++b) {
        q[i] += q2[i][a][b]*ell[a]*ell[b];
      }
    }
  }

  Real elldot[3];
  for (int a=0; a<3; ++a) {
    elldot[a] = triad[0][a]*q[0] + triad[1][a]*q[1] + triad[2][a]*q[2];
  }

  Real radial = ell0*elldot[0] + ell1*elldot[1] + ell2*elldot[2];
  for (int a=0; a<3; ++a) {
    elldot[a] -= radial*ell[a];
  }

  // speed of the direction across the edge: the tangent velocity projected on the
  // edge's Cartesian unit tangent (GeodesicGrid::unit_flux_cart).  Equal to the polar
  // form theta_dot*unit_zeta + sin^2(theta) psi_dot*unit_psi, without its 1/sin(theta)
  // pole on the z axis.
  return elldot[0]*edge_t[0] + elldot[1]*edge_t[1] + elldot[2]*edge_t[2];
}

//----------------------------------------------------------------------------------------
//! \fn Real ADMRedshiftRate
//! \brief d ln(nu)/dt of a ray of Eulerian energy nu along tetrad direction l^(a):
//!        alpha K_ij s^i s^j - s^i d_i alpha.  It is the per-angle energy source of the
//!        grey ADM equation (sum over angles gives alpha P^ij K_ij - F^i d_i alpha) and,
//!        times nu, the frequency-space velocity of the multi-frequency one.

KOKKOS_INLINE_FUNCTION
Real ADMRedshiftRate(const Real alpha, const Real s[3], const Real kdd[3][3],
                     const Real grad_alpha[3]) {
  Real kss = 0.0;
  Real sdalpha = 0.0;
  for (int a=0; a<3; ++a) {
    sdalpha += s[a]*grad_alpha[a];
    for (int b=0; b<3; ++b) {
      kss += kdd[a][b]*s[a]*s[b];
    }
  }
  return alpha*kss - sdalpha;
}

//----------------------------------------------------------------------------------------
//! \fn Real PrimitiveNorm
//! \brief i0 over the reconstructed primitive: sqrt(gamma) for geometry = adm
//!        (primitive I), n^0 for cks (primitive n_0 I).

KOKKOS_INLINE_FUNCTION
Real PrimitiveNorm(const bool adm, const DvceArray4D<Real> &sqrt_detg,
                   const DvceArray6D<Real> &tet, const int m, const int k, const int j,
                   const int i) {
  return adm ? sqrt_detg(m,k,j,i) : tet(m,0,0,k,j,i);
}

} // namespace radiation

#endif // RADIATION_RADIATION_ADM_GEOMETRY_HPP_
