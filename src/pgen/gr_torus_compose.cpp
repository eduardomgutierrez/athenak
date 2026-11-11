//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gr_torus.cpp
//! \brief Problem generator to initialize rotational equilibrium tori in GR, using either
//! Fishbone-Moncrief (1976) or Chakrabarti (1985) ICs, specialized for cartesian
//! Kerr-Schild coordinates.  Based on gr_torus.cpp in Athena++, with edits by CJW and SR.
//! Simplified and implemented in Kokkos by JMS.
//!
//! References:
//!    Fishbone & Moncrief 1976, ApJ 207 962 (FM)
//!    Fishbone 1977, ApJ 215 323 (F)
//!    Chakrabarti, S. 1985, ApJ 288, 1

#include <stdio.h>
#include <math.h>

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include <algorithm>  // max(), max_element(), min(), min_element()
#include <fstream>
#include <iomanip>
#include <iostream>   // endl
#include <limits>     // numeric_limits::max()
#include <memory>
#include <sstream>    // stringstream
#include <string>     // c_str(), string
#include <type_traits>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "radiation/radiation.hpp"
#include "radiation/radiation_nu_hist.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "eos/primitive-solver/unit_system.hpp"
#include "utils/tr_table.hpp"
#if ENABLE_NURATES
#include "radiation/radiation_nurates.hpp"
#include "radiation_m1/radiation_m1.hpp"
#include "radiation_m1/radiation_m1_helpers.hpp"
#include "radiation_m1/radiation_m1_nurates.hpp"
#endif

#include <Kokkos_Random.hpp>

// prototypes for functions used internally to this pgen

// Useful container for physical parameters of torus
struct torus_pgen {
  Real spin;                                  // black hole spin
  Real dexcise, pexcise;                      // excision parameters
  Real gamma_adi;                             // EOS parameters
  Real arad;                                  // radiation constant
  bool prograde;                              // flag indicating disk is prograde (FM)
  Real r_edge, r_peak, l, rho_max;            // fixed torus parameters
  Real l_peak;                                // fixed torus parameters
  Real c_param;                               // calculated chakrabarti parameter
  Real n_param;                               // fixed or calculated chakrabarti parameter
  Real log_HAux_edge, log_h_peak;             // calculated torus parameters
  Real ptot_over_rho_peak, rho_peak;          // more calculated torus parameters
  Real pert_amp;                              // amplitude of perturbations to add to torus
  Real r_outer_edge;                          // even more calculated torus parameters
  Real psi, sin_psi, cos_psi;                 // tilt parameters
  Real rho_min, rho_pow, pgas_min, pgas_pow;  // background parameters
  bool is_vertical_field;                     // use vertical field configuration
  bool fm_torus, chakrabarti_torus;           // FM versus Chakrabarti torus ICs
  Real potential_cutoff, potential_falloff;   // sets region of torus to magnetize
  Real potential_r_pow;                       // set how vector potential scales
  Real potential_beta_min;                    // set how vector potential scales (cont.)
  Real potential_rho_pow;                     // set vector potential dependence on rho
  int npoints;
  Real delta_log_rho;                         // log(rho) spacing for EOS interpolation
  Real eos_log_rho_min;                       // minimum log(rho) in EOS table

  Real M_Msun;                                // mass unit in solar masses, for EOS table unit conversion
  Real rho_code_to_cgs;                       // code density -> g/cm^3 for mass unit M_Msun
  Real W_edge;

  // Parameters for analytic s(rho) function: s = s_0 - s_bar * arctan(rho/rho_0_s) for small rho
  // and s = s_transition - s_bar * log(rho/rho_star) / var for large rho
  Real s_0_param;                             // asymptotic entropy at low density
  Real s_bar;                                 // entropy variation amplitude
  Real rho_0_s;                               // density scale for arctan in s(rho)
  Real rho_star;                              // transition density between branches

  // Parameters for analytic Ye(rho) function: Ye = Ye_0_param - Ye_bar * arctan(rho/rho_0_Ye)
  Real Ye_0_param;                            // asymptotic Ye at low density
  Real Ye_bar;                                // Ye variation amplitude
  Real rho_0_Ye;                              // density scale for arctan in Ye(rho)
  // problem/Ye_beta_eq: Ye(rho) instead from neutrinoless beta equilibrium,
  // mu_nue = mu_e + mu_p - mu_n = 0, at each table density's own T(s, rho, Ye)
  bool ye_beta_eq = false;

  bool use_tabulated_eos = false;           // flag for tabulated vs ideal EOS

  DvceArray1D<Real> lrho;                   // 1D device arrays for EOS interpolation
  DvceArray1D<Real> lt;                     // 1D device arrays for EOS interpolation
  DvceArray1D<Real> le;                     // 1D device arrays for EOS interpolation
  DvceArray1D<Real> lp;                     // 1D device arrays for EOS interpolation
  DvceArray1D<Real> W;                      // 1D device arrays for EOS interpolation
  DvceArray1D<Real> ye_node;                // Ye on the same nodes (Ye_beta_eq)
};

template<class TorusEOS>
static void ConstructTorus(torus_pgen& torus, TorusEOS& eos);

KOKKOS_INLINE_FUNCTION
static Real Interpolate(Real x,
                        const Real x1, const Real x2, const Real y1, const Real y2);

KOKKOS_INLINE_FUNCTION
static Real GetRhoFromW(struct torus_pgen torus, Real RHS);

KOKKOS_INLINE_FUNCTION
static Real GetPressureFromRho(struct torus_pgen torus, Real rho);

KOKKOS_INLINE_FUNCTION
static Real GetWFromRho(struct torus_pgen torus, Real rho);

KOKKOS_INLINE_FUNCTION
static Real GetTemperatureFromRho(struct torus_pgen torus, Real rho);

KOKKOS_INLINE_FUNCTION
static Real GetYe(struct torus_pgen pgen, Real rho);

KOKKOS_INLINE_FUNCTION
static Real GetEntropy(struct torus_pgen pgen, Real rho);

KOKKOS_INLINE_FUNCTION
static void CalculateCN(struct torus_pgen pgen, Real *cparam, Real *nparam);

KOKKOS_INLINE_FUNCTION
static Real CalculateL(struct torus_pgen pgen, Real r, Real sin_theta);

KOKKOS_INLINE_FUNCTION
static Real CalculateCovariantUT(struct torus_pgen pgen, Real r, Real sin_theta, Real l);

KOKKOS_INLINE_FUNCTION
static Real CalculateLFromRPeak(struct torus_pgen pgen, Real r);

KOKKOS_INLINE_FUNCTION
static Real LogHAux(struct torus_pgen pgen, Real r, Real sin_theta);

KOKKOS_INLINE_FUNCTION
static Real CalculateT(struct torus_pgen pgen, Real rho, Real ptot_over_rho);

KOKKOS_INLINE_FUNCTION
static void GetBoyerLindquistCoordinates(struct torus_pgen pgen,
                                         Real x1, Real x2, Real x3,
                                         Real *pr, Real *ptheta, Real *pphi);

KOKKOS_INLINE_FUNCTION
static void CalculateVelocityInTiltedTorus(struct torus_pgen pgen,
                                           Real r, Real theta, Real phi, Real *pu0,
                                           Real *pu1, Real *pu2, Real *pu3);

KOKKOS_INLINE_FUNCTION
static void CalculateVelocityInTorus(struct torus_pgen pgen,
                                     Real r, Real sin_theta, Real *pu0, Real *pu3);

KOKKOS_INLINE_FUNCTION
static void CalculateVectorPotentialInTiltedTorus(struct torus_pgen pgen,
                                                  Real r, Real theta, Real phi,
                                                  Real *patheta, Real *paphi);

KOKKOS_INLINE_FUNCTION
static void TransformVector(struct torus_pgen pgen,
                            Real a0_bl, Real a1_bl, Real a2_bl, Real a3_bl,
                            Real x1, Real x2, Real x3,
                            Real *pa0, Real *pa1, Real *pa2, Real *pa3);

KOKKOS_INLINE_FUNCTION
Real A1(struct torus_pgen pgen, Real x1, Real x2, Real x3);
KOKKOS_INLINE_FUNCTION
Real A2(struct torus_pgen pgen, Real x1, Real x2, Real x3);
KOKKOS_INLINE_FUNCTION
Real A3(struct torus_pgen pgen, Real x1, Real x2, Real x3);

enum class LocationTag {Host, Device};

// EOS policies
class IdealGasEOS {
 private:
  Real gamma;

 public:
  explicit IdealGasEOS(ParameterInput* pin) {
    gamma = pin->GetReal("mhd", "gamma");
  }

};

class TabulatedEOS {
 private:
  DualArray1D<Real> m_log_rho;
  DualArray1D<Real> m_yq;
  DualArray1D<Real> m_log_t;
  DualArray3D<Real> m_log_s;
  DualArray3D<Real> m_log_e;
  DualArray3D<Real> m_log_p;
  DualArray3D<Real> m_q5;      // CompOSE Q5 = mu_le/m_n (Ye_beta_eq only)

  Real dlrho, dyq, dlt;
  Real lrho_min, lrho_max, m_id_log_rho;
  Real yq_min, yq_max, m_id_yq;
  Real lt_min, lt_max, m_id_log_t;

  std::string fname;
  size_t m_nn, m_ny, m_nt;

  /// Evaluate interpolation weight for density
  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  void weight_idx_lrho(Real *w0, Real *w1, int *in, Real log_rho)
      const {
    if constexpr (loc == LocationTag::Host) {
      *in = static_cast<int>((log_rho - m_log_rho.h_view(0))*m_id_log_rho);
      if (*in < 0) *in = 0;
      if (*in > static_cast<int>(m_nn) - 2) *in = static_cast<int>(m_nn) - 2;
      *w1 = (log_rho - m_log_rho.h_view(*in))*m_id_log_rho;
    } else {
      *in = static_cast<int>((log_rho - m_log_rho.d_view(0))*m_id_log_rho);
      if (*in < 0) *in = 0;
      if (*in > static_cast<int>(m_nn) - 2) *in = static_cast<int>(m_nn) - 2;
      *w1 = (log_rho - m_log_rho.d_view(*in))*m_id_log_rho;
    }
    *w0 = 1.0 - (*w1);
    return;
  }
  /// Evaluate interpolation weight for composition
  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION void weight_idx_yq(Real *w0, Real *w1, int *iy, Real yq) const {
    if constexpr (loc == LocationTag::Host) {
      *iy = static_cast<int>((yq - m_yq.h_view(0))*m_id_yq);
      if (*iy < 0) *iy = 0;
      if (*iy > static_cast<int>(m_ny) - 2) *iy = static_cast<int>(m_ny) - 2;
      *w1 = (yq - m_yq.h_view(*iy))*m_id_yq;
    } else {
      *iy = static_cast<int>((yq - m_yq.d_view(0))*m_id_yq);
      if (*iy < 0) *iy = 0;
      if (*iy > static_cast<int>(m_ny) - 2) *iy = static_cast<int>(m_ny) - 2;
      *w1 = (yq - m_yq.d_view(*iy))*m_id_yq;
    }
    *w0 = 1.0 - (*w1);
    return;
  }

  /// Evaluate interpolation weight for temperature
  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION void weight_idx_lt(Real *w0, Real *w1, int *it, Real log_t)
      const {
    if constexpr (loc == LocationTag::Host) {
      *it = static_cast<int>((log_t - m_log_t.h_view(0))*m_id_log_t);
      if (*it < 0) *it = 0;
      if (*it > static_cast<int>(m_nt) - 2) *it = static_cast<int>(m_nt) - 2;
      *w1 = (log_t - m_log_t.h_view(*it))*m_id_log_t;
    } else {
      *it = static_cast<int>((log_t - m_log_t.d_view(0))*m_id_log_t);
      if (*it < 0) *it = 0;
      if (*it > static_cast<int>(m_nt) - 2) *it = static_cast<int>(m_nt) - 2;
      *w1 = (log_t - m_log_t.d_view(*it))*m_id_log_t;
    }
    *w0 = 1.0 - (*w1);
    return;
  }

 public:
  explicit TabulatedEOS(ParameterInput* pin) {
    fname = pin->GetString("problem", "table");
    Real M_Msun = pin->GetOrAddReal("problem", "M_Msun", 1.0);

    Primitive::UnitSystem unit_geo = Primitive::MakeGeometricMass(M_Msun);
    Primitive::UnitSystem unit_nuc = Primitive::MakeNuclear();

    TableReader::Table table;

    auto read_result = table.ReadTable(fname);
    if (read_result.error != TableReader::ReadResult::SUCCESS) {
      std::cout << "TOV EOS table could not be read.\n";
      assert(false);
    }
    // Make sure table has correct dimentions
    assert(table.GetNDimensions()==3);
    // TODO(PH) check that required fields are present?

    // Read baryon (neutron) mass
    auto& table_scalars = table.GetScalars();
    Real mb = table_scalars.at("mn");

    // Get table dimesnions
    auto& point_info = table.GetPointInfo();
    m_nn = point_info[0].second;
    m_ny = point_info[1].second;
    m_nt = point_info[2].second;

    // (Re)Allocate device storage
    Kokkos::realloc(m_log_rho, m_nn);
    Kokkos::realloc(m_yq,     m_ny);
    Kokkos::realloc(m_log_t,  m_nt);
    Kokkos::realloc(m_log_s, m_nn, m_ny, m_nt);
    Kokkos::realloc(m_log_e, m_nn, m_ny, m_nt);
    Kokkos::realloc(m_log_p, m_nn, m_ny, m_nt);
    Kokkos::realloc(m_q5, m_nn, m_ny, m_nt);

    // read rho
    Real * table_nb = table["nb"];
    for (size_t in=0; in<m_nn; ++in) {
      m_log_rho.h_view(in) = log(table_nb[in]*mb*unit_nuc.MassDensityConversion(unit_geo));
    }
    dlrho = m_log_rho.h_view(1)-m_log_rho.h_view(0);
    lrho_min = m_log_rho.h_view(0);
    lrho_max = m_log_rho.h_view(m_nn-1);
    m_id_log_rho = 1.0/dlrho;

    { // read yq
      Real * table_yq = table["yq"];
      for (size_t iy=0; iy<m_ny; ++iy) {
        m_yq.h_view(iy) = table_yq[iy];
      }
      dyq = m_yq.h_view(1) - m_yq.h_view(0);
      yq_min = table_yq[0];
      yq_max = table_yq[m_ny-1];
      m_id_yq = 1.0/dyq;
    }

    { // read T
      Real * table_t = table["t"];
      for (size_t it=0; it<m_nt; ++it) {
        m_log_t.h_view(it) = log(table_t[it]);
      }
      dlt = m_log_t.h_view(1) - m_log_t.h_view(0);
      lt_min = log(table_t[1]);      // log(T) bounds, offset from edges on purpose
      lt_max = log(table_t[m_nt-2]);
      m_id_log_t = 1.0/dlt;
    }

    { // Read Q5 = mu_le/m_n: its sign is mu_nue's (mu_nue = mu_e + mu_p - mu_n = mu_le)
      Real * table_Q5 = table["Q5"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            m_q5.h_view(in,iy,it) = table_Q5[it + m_nt*(iy + m_ny*in)];
          }
        }
      }
    }

    // Read Q1 -> log(P)
    Real * table_Q1 = table["Q1"];
    for (size_t in=0; in<m_nn; ++in) {
      for (size_t iy=0; iy<m_ny; ++iy) {
        for (size_t it=0; it<m_nt; ++it) {
          size_t iflat = it + m_nt*(iy + m_ny*in);
          m_log_p.h_view(in,iy,it) = log(table_Q1[iflat]*table_nb[in]*
                                              unit_nuc.EnergyDensityConversion(unit_geo));
        }
      }
    }


    { // Read Q2 -> S
      Real * table_Q2 = table["Q2"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            m_log_s.h_view(in,iy,it) = log(table_Q2[iflat]);
          }
        }
      }
    }

    { // Read Q7-> log(e)
      Real * table_Q7 = table["Q7"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            m_log_e.h_view(in,iy,it) = log((1.0 + table_Q7[iflat])*mb*table_nb[in]*
                                            unit_nuc.EnergyDensityConversion(unit_geo));
          }
        }
      }
    }

    // // Compute minimum specific internal energy
    // for (int in = 0; in < m_nn; ++in) {
    //   Real const nb = table_nb[in];
    //   for (int it = 0; it < m_nt; ++it) {
    //     for (int iy = 0; iy < m_ny; ++iy) {
    //       Real loge = m_log_e.h_view(in,iy,it);
    //       m_min_loge = fmin(m_min_loge, loge);
    //     }
    //   }
    // }

    // Sync the views to the GPU
    m_log_rho.template modify<HostMemSpace>();
    m_log_p.template modify<HostMemSpace>();
    m_q5.template modify<HostMemSpace>();
    m_log_s.template modify<HostMemSpace>();
    m_log_e.template modify<HostMemSpace>();
    m_log_t.template modify<HostMemSpace>();
    m_yq.template modify<HostMemSpace>();

    m_log_rho.template sync<DevExeSpace>();
    m_log_p.template sync<DevExeSpace>();
    m_q5.template sync<DevExeSpace>();
    m_log_s.template sync<DevExeSpace>();
    m_log_e.template sync<DevExeSpace>();
    m_log_t.template sync<DevExeSpace>();
    m_yq.template sync<DevExeSpace>();
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetMinRho() const {
    return exp(lrho_min);
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetMaxRho() const {
    return exp(lrho_max);
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetMinYq() const {
    return yq_min;
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetMaxYq() const {
    return yq_max;
  }

  /// mu_le/m_n (CompOSE Q5) at (rho, T, Ye); host only, used to find beta equilibrium
  template<LocationTag loc>
  Real GetMuLeOverMn(Real rho, Real t, Real yq) const {
    static_assert(loc == LocationTag::Host, "GetMuLeOverMn is host-only");
    int in, iy, it;
    Real wn0, wn1, wy0, wy1, wt0, wt1;
    weight_idx_lrho<loc>(&wn0, &wn1, &in, log(rho));
    weight_idx_yq<loc>(&wy0, &wy1, &iy, yq);
    weight_idx_lt<loc>(&wt0, &wt1, &it, log(t));
    return wn0 * (wy0 * (wt0 * m_q5.h_view(in+0, iy+0, it+0)   +
                         wt1 * m_q5.h_view(in+0, iy+0, it+1))  +
                  wy1 * (wt0 * m_q5.h_view(in+0, iy+1, it+0)   +
                         wt1 * m_q5.h_view(in+0, iy+1, it+1))) +
           wn1 * (wy0 * (wt0 * m_q5.h_view(in+1, iy+0, it+0)   +
                         wt1 * m_q5.h_view(in+1, iy+0, it+1))  +
                  wy1 * (wt0 * m_q5.h_view(in+1, iy+1, it+0)   +
                         wt1 * m_q5.h_view(in+1, iy+1, it+1)));
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetDeltaLogRho() const {
    return dlrho;
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetNpoints() const {
    return m_nn;
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetPressure(Real rho, Real t, Real yq) const {
    int in, iy, it;
    Real wn0, wn1, wy0, wy1, wt0, wt1, logp;

    weight_idx_lrho<loc>(&wn0, &wn1, &in, log(rho));
    weight_idx_yq<loc>(&wy0, &wy1, &iy, yq);
    weight_idx_lt<loc>(&wt0, &wt1, &it, log(t));

    if constexpr (loc == LocationTag::Host) {
      logp = 
        wn0 * (wy0 * (wt0 * m_log_p.h_view(in+0, iy+0, it+0)   +
                      wt1 * m_log_p.h_view(in+0, iy+0, it+1))  +
               wy1 * (wt0 * m_log_p.h_view(in+0, iy+1, it+0)   +
                      wt1 * m_log_p.h_view(in+0, iy+1, it+1))) +
        wn1 * (wy0 * (wt0 * m_log_p.h_view(in+1, iy+0, it+0)   +
                      wt1 * m_log_p.h_view(in+1, iy+0, it+1))  +
               wy1 * (wt0 * m_log_p.h_view(in+1, iy+1, it+0)   +
                      wt1 * m_log_p.h_view(in+1, iy+1, it+1)));
    } else {
      logp =
        wn0 * (wy0 * (wt0 * m_log_p.d_view(in+0, iy+0, it+0)   +
                      wt1 * m_log_p.d_view(in+0, iy+0, it+1))  +
               wy1 * (wt0 * m_log_p.d_view(in+0, iy+1, it+0)   +
                      wt1 * m_log_p.d_view(in+0, iy+1, it+1))) +
        wn1 * (wy0 * (wt0 * m_log_p.d_view(in+1, iy+0, it+0)   +
                      wt1 * m_log_p.d_view(in+1, iy+0, it+1))  +
               wy1 * (wt0 * m_log_p.d_view(in+1, iy+1, it+0)   +
                      wt1 * m_log_p.d_view(in+1, iy+1, it+1)));
    }
    return exp(logp);
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetEnergyDensity(Real rho, Real t, Real yq) const {
    int in, iy, it;
    Real wn0, wn1, wy0, wy1, wt0, wt1, loge;

    weight_idx_lrho<loc>(&wn0, &wn1, &in, log(rho));
    weight_idx_yq<loc>(&wy0, &wy1, &iy, yq);
    weight_idx_lt<loc>(&wt0, &wt1, &it, log(t));

    if constexpr (loc == LocationTag::Host) {
      loge = 
        wn0 * (wy0 * (wt0 * m_log_e.h_view(in+0, iy+0, it+0)   +
                      wt1 * m_log_e.h_view(in+0, iy+0, it+1))  +
               wy1 * (wt0 * m_log_e.h_view(in+0, iy+1, it+0)   +
                      wt1 * m_log_e.h_view(in+0, iy+1, it+1))) +
        wn1 * (wy0 * (wt0 * m_log_e.h_view(in+1, iy+0, it+0)   +
                      wt1 * m_log_e.h_view(in+1, iy+0, it+1))  +
               wy1 * (wt0 * m_log_e.h_view(in+1, iy+1, it+0)   +
                      wt1 * m_log_e.h_view(in+1, iy+1, it+1)));
    } else {
      loge = 
        wn0 * (wy0 * (wt0 * m_log_e.d_view(in+0, iy+0, it+0)   +
                      wt1 * m_log_e.d_view(in+0, iy+0, it+1))  +
               wy1 * (wt0 * m_log_e.d_view(in+0, iy+1, it+0)   +
                      wt1 * m_log_e.d_view(in+0, iy+1, it+1))) +
        wn1 * (wy0 * (wt0 * m_log_e.d_view(in+1, iy+0, it+0)   +
                      wt1 * m_log_e.d_view(in+1, iy+0, it+1))  +
               wy1 * (wt0 * m_log_e.d_view(in+1, iy+1, it+0)   +
                      wt1 * m_log_e.d_view(in+1, iy+1, it+1)));
    }
    return exp(loge);
  }

  template<LocationTag loc>
  KOKKOS_INLINE_FUNCTION
  Real GetTemperatureFromS(Real logs, Real rho, Real yq) const {
    int in, iy;
    Real wn0, wn1, wy0, wy1;
    weight_idx_lrho<loc>(&wn0, &wn1, &in, log(rho));
    weight_idx_yq<loc>(&wy0, &wy1, &iy, yq);

    auto f = [=](int it){
      Real var_pt;
      if constexpr (loc == LocationTag::Host) {
        var_pt =
          wn0 * (wy0 * m_log_s.h_view(in+0, iy+0, it)  +
                 wy1 * m_log_s.h_view(in+0, iy+1, it)) +
          wn1 * (wy0 * m_log_s.h_view(in+1, iy+0, it)  +
                 wy1 * m_log_s.h_view(in+1, iy+1, it));
      } else {
        var_pt =
          wn0 * (wy0 * m_log_s.d_view(in+0, iy+0, it)  +
                 wy1 * m_log_s.d_view(in+0, iy+1, it)) +
          wn1 * (wy0 * m_log_s.d_view(in+1, iy+0, it)  +
                 wy1 * m_log_s.d_view(in+1, iy+1, it));
      }
      return logs - var_pt;
    };

    // Find the bracket by scanning through all temperature points
    // to find where f changes sign (i.e., where log_s crosses the target)
    int ilo = -1;
    int ihi = -1;
    Real flo = 0.0;
    Real fhi = 0.0;
    Real f_prev = f(0);
    for (int it = 1; it < static_cast<int>(m_nt); ++it) {
      Real f_curr = f(it);
      if (f_prev * f_curr <= 0) {
        // Found a sign change - this brackets the root
        ilo = it - 1;
        ihi = it;
        flo = f_prev;
        fhi = f_curr;
        break;
      }
      f_prev = f_curr;
    }

    // If no bracket found, extrapolate from the boundary
    if (ilo < 0) {
      Real f0 = f(0);
      Real fn = f(m_nt - 1);
      if (fabs(f0) < fabs(fn)) {
        // Target is below the table - return lowest T
        if constexpr (loc == LocationTag::Host) {
          return exp(m_log_t.h_view(0));
        } else {
          return exp(m_log_t.d_view(0));
        }
      } else {
        // Target is above the table - return highest T
        if constexpr (loc == LocationTag::Host) {
          return exp(m_log_t.h_view(m_nt - 1));
        } else {
          return exp(m_log_t.d_view(m_nt - 1));
        }
      }
    }

    // Bisection is not needed since we already have adjacent indices (ihi = ilo + 1)
    Real lthi, ltlo;
    if constexpr (loc == LocationTag::Host) {
      lthi = m_log_t.h_view(ihi);
      ltlo = m_log_t.h_view(ilo);
    } else {
      lthi = m_log_t.d_view(ihi);
      ltlo = m_log_t.d_view(ilo);
    }

    if (flo == 0) {
      return exp(ltlo);
    }
    if (fhi == 0) {
      return exp(lthi);
    }

    Real lt = ltlo - flo*(lthi - ltlo)/(fhi - flo);
    return exp(lt);
  }

};

// Prototypes for user-defined BCs and history functions
void NoInflowTorus(Mesh *pm);

//----------------------------------------------------------------------------------------
//! \fn SyncTorusUnitsWithEOS
//! \brief The torus is built from the pgen's own copy of the table (problem/table,
//! converted with problem/M_Msun), but evolved by the DynGRMHD EOS (mhd/table in the
//! units set by mhd/units). Default the problem parameters to the EOS ones, and stop if
//! they were set to something else: a mismatched mass unit rescales every density by M^2.

static void SyncTorusUnitsWithEOS(ParameterInput *pin, MeshBlockPack *pmbp) {
  Primitive::UnitSystem code_units{};
  bool found_code_units = false;
  auto *pnqt = dynamic_cast<dyngr::DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NQTLogs>,
                                              Primitive::ResetFloor> *>(pmbp->pdyngr);
  if (pnqt != nullptr) {
    code_units = pnqt->eos.ps.GetEOSMutable().GetCodeUnitSystem();
    found_code_units = true;
  }
  auto *plog = dynamic_cast<dyngr::DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NormalLogs>,
                                              Primitive::ResetFloor> *>(pmbp->pdyngr);
  if (plog != nullptr) {
    code_units = plog->eos.ps.GetEOSMutable().GetCodeUnitSystem();
    found_code_units = true;
  }
  if (!found_code_units || code_units.G != 1.0 || code_units.c != 1.0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Tabulated torus needs a CompOSE EOS in geometric code units "
              << "(mhd/units = geometric_solar or geometric_mass)" << std::endl;
    exit(EXIT_FAILURE);
  }

  // Code mass unit in solar masses
  Real M_eos = 1.0/Primitive::MakeGeometricSolar().MassConversion(code_units);
  if (pin->DoesParameterExist("problem", "M_Msun")) {
    Real M_in = pin->GetReal("problem", "M_Msun");
    if (fabs(M_in - M_eos) > 1.0e-6*M_eos) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "problem/M_Msun = " << M_in << " but the EOS code mass "
                << "unit is " << M_eos << " Msun. Set mhd/units = geometric_mass and "
                << "mhd/M_Msun to the black-hole mass, or drop problem/M_Msun."
                << std::endl;
      exit(EXIT_FAILURE);
    }
  } else {
    pin->SetReal("problem", "M_Msun", M_eos);
  }

  std::string eos_table = pin->GetString("mhd", "table");
  if (!pin->DoesParameterExist("problem", "table")) {
    pin->SetString("problem", "table", eos_table);
  } else if (pin->GetString("problem", "table") != eos_table &&
             global_variable::my_rank == 0) {
    std::cout << "WARNING: problem/table differs from mhd/table; the torus is built "
              << "from a different table than the one it is evolved with" << std::endl;
  }
}
void TorusFluxes(HistoryData *pdata, Mesh *pm);

#if ENABLE_NURATES
//----------------------------------------------------------------------------------------
//! \fn bool InTorus
//! \brief The in_torus test of SetupTorus (FM 3.6, tilt included) on its own, for the
//! neutrino seed.  It has to select exactly the cells SetupTorus fills with torus
//! material, so keep the two in step.

KOKKOS_INLINE_FUNCTION
static bool InTorus(const torus_pgen &trs, Real x1v, Real x2v, Real x3v) {
  Real r, theta, phi;
  GetBoyerLindquistCoordinates(trs, x1v, x2v, x3v, &r, &theta, &phi);
  Real sin_vartheta;
  if (trs.psi != 0.0) {
    Real x = sin(theta)*cos(phi);
    Real y = sin(theta)*sin(phi);
    Real z = cos(theta);
    Real varx = trs.cos_psi*x - trs.sin_psi*z;
    sin_vartheta = sqrt(SQR(varx) + SQR(y));
  } else {
    sin_vartheta = fabs(sin(theta));
  }
  if (r < trs.r_edge) return false;
  return (LogHAux(trs, r, sin_vartheta) - trs.log_HAux_edge >= 0.0);
}

//----------------------------------------------------------------------------------------
//! \fn void SeedTorusNeutrinosImpl
//! \brief Fill the torus with neutrinos in equilibrium with the matter: per species, a
//! Fermi-Dirac spectrum at the cell's temperature and beta-equilibrium chemical
//! potential (mu_nue = mu_e + mu_p - mu_n, mu_nuebar = -mu_nue, mu_x = 0), isotropic in
//! the fluid frame.  The matter is left as constructed; the atmosphere stays empty, and
//! so does any torus cell colder than tmin: the torus is built at a fixed Ye, so its cold
//! outer layers are far from beta equilibrium, and an equilibrium spectrum there is a
//! degenerate antineutrino sea far larger than the matter can hold.
//!
//! The seed is the spectrum the source term relaxes to.  T and the chemical potentials
//! come from the same EOS calls on the same primitives as CalcOpacityNurates, and each
//! bin is NuratesEqSpectrumBin, the integral the predictor's Kirchhoff law pairs with
//! kappa.  Ray a's lab bin [e_lo, e_hi] holds the comoving interval n0_cm*[e_lo, e_hi]
//! (n0_cm = -u.n), so it gets that interval's equilibrium energy density J, stored as
//! i0 = J/sfac with the source term's sfac = 4 pi n0_cm^4/(n^0 n_0).  The heavy-flavour
//! fold for nspecies = 3 is NuratesEqSpectrumBin's own.

template <class EOSPolicy, class ErrorPolicy>
static void SeedTorusNeutrinosImpl(MeshBlockPack *pmbp, const torus_pgen &torus,
                                   const Real tmin) {
  auto &eos = static_cast<dyngr::DynGRMHDPS<EOSPolicy, ErrorPolicy> *>(pmbp->pdyngr)
                  ->eos.ps.GetEOSMutable();
  const Real mb = eos.GetBaryonMass();
  auto code_units = eos.GetCodeUnitSystem();
  auto eos_units = eos.GetEOSUnitSystem();
  auto nurates_units = radiation::MakeNuratesUnitSystem();
  const Real unit_num_dens = eos_units.NumberDensityConversion(nurates_units);
  const Real unit_ene_dens = code_units.EnergyDensityConversion(nurates_units);

  auto *prad = pmbp->prad;
  const radiation::NuratesParams params = prad->nurates_params;
  const int nang = prad->prgeo->nangles;
  const int nfreq = prad->nfreq;
  const int nspecies = prad->nspecies;
  const int freq_scale = prad->flag_fscale;
  auto freq_grid = prad->freq_grid;
  auto nh_c = prad->nh_c;
  auto tet_c = prad->tet_c;
  auto tetcov_c = prad->tetcov_c;
  auto norm_to_tet = prad->norm_to_tet;
  auto i0 = prad->i0;
  auto w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;

  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  const int nmkji = pmbp->nmb_thispack*nkji;
  auto &size = pmbp->pmb->mb_size;
  const bool flat = pmbp->pcoord->coord_data.is_minkowski;
  const Real spin = pmbp->pcoord->coord_data.bh_spin;
  const torus_pgen trs = torus;

  // Cells seeded, left empty below tmin, and left empty because the EOS lookup failed
  Real nseed = 0.0, ncold = 0.0, nfail = 0.0;
  Kokkos::parallel_reduce("pgen_torus_nu_seed",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &l_nseed, Real &l_ncold, Real &l_nfail) {
    int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
    if (!InTorus(trs, x1v, x2v, x3v)) return;

    // The matter state, exactly as CalcOpacityNurates reads it
    Real rho = w0(m,IDN,k,j,i);
    Real nb = rho/mb;
    Real Ye = w0(m,IYF,k,j,i);
    Real T = eos.GetTemperatureFromP(nb, w0(m,IPR,k,j,i), &Ye);
    Real mu_b  = eos.GetBaryonChemicalPotential(nb, T, &Ye);
    Real mu_q  = eos.GetChargeChemicalPotential(nb, T, &Ye);
    Real mu_le = eos.GetElectronLeptonChemicalPotential(nb, T, &Ye);
    Real mu_n = mu_b;
    Real mu_p = mu_b + mu_q;
    Real mu_e = mu_le - mu_q;
    if (!(Kokkos::isfinite(T) && T > 0.0 && Kokkos::isfinite(mu_n) &&
          Kokkos::isfinite(mu_p) && Kokkos::isfinite(mu_e))) {
      l_nfail += 1.0;  // leave the cell empty
      return;
    }
    if (T < tmin) {
      l_ncold += 1.0;  // leave the cell empty
      return;
    }

    // Fluid velocity in the tetrad frame, as the source term builds it
    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, flat, spin, glower, gupper);
    Real uu1 = w0(m,IVX,k,j,i);
    Real uu2 = w0(m,IVY,k,j,i);
    Real uu3 = w0(m,IVZ,k,j,i);
    Real q = glower[1][1]*uu1*uu1 + 2.0*glower[1][2]*uu1*uu2 + 2.0*glower[1][3]*uu1*uu3
           + glower[2][2]*uu2*uu2 + 2.0*glower[2][3]*uu2*uu3 + glower[3][3]*uu3*uu3;
    Real uu0 = sqrt(1.0 + q);
    Real u_tet[4];
    for (int d=0; d<4; ++d) {
      u_tet[d] = (norm_to_tet(m,d,0,k,j,i)*uu0 + norm_to_tet(m,d,1,k,j,i)*uu1 +
                  norm_to_tet(m,d,2,k,j,i)*uu2 + norm_to_tet(m,d,3,k,j,i)*uu3);
    }
    Real n0 = tet_c(m,0,0,k,j,i);

    for (int n=0; n<nang; ++n) {
      Real n_0 = 0.0;
      for (int d=0; d<4; ++d) { n_0 += tetcov_c(m,d,0,k,j,i)*nh_c.d_view(n,d); }
      Real n0_cm = (u_tet[0]*nh_c.d_view(n,0) - u_tet[1]*nh_c.d_view(n,1) -
                    u_tet[2]*nh_c.d_view(n,2) - u_tet[3]*nh_c.d_view(n,3));
      Real sfac = 4.0*M_PI*SQR(SQR(n0_cm))/(n0*n_0);
      for (int ifr=0; ifr<nfreq; ++ifr) {
        Real e_lo = 0.0, e_hi = 0.0;
        radiation::FreqBinEdgesMeV(freq_grid, ifr, nfreq, freq_scale, e_lo, e_hi);
        Real n_eq[4], J_eq[4];
        radiation::NuratesEqSpectrumBin(n0_cm*e_lo, n0_cm*e_hi, T, mu_n, mu_p, mu_e,
                                        params.quadrature, unit_num_dens,
                                        unit_ene_dens, n_eq, J_eq, params);
        for (int isp=0; isp<nspecies; ++isp) {
          i0(m, (isp*nfreq + ifr)*nang + n, k, j, i) = J_eq[isp]/sfac;
        }
      }
    }
    l_nseed += 1.0;
  }, Kokkos::Sum<Real>(nseed), Kokkos::Sum<Real>(ncold), Kokkos::Sum<Real>(nfail));

#if MPI_PARALLEL_ENABLED
  Real sums[3] = {nseed, ncold, nfail};
  MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  nseed = sums[0];
  ncold = sums[1];
  nfail = sums[2];
#endif
  if (global_variable::my_rank == 0) {
    std::cout << "Neutrino seed: Fermi-Dirac in " << static_cast<long>(nseed)
              << " torus cells; empty: " << static_cast<long>(ncold) << " below T = "
              << tmin << " MeV, " << static_cast<long>(nfail) << " EOS lookup failures"
              << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void SeedTorusNeutrinos
//! \brief Dispatch SeedTorusNeutrinosImpl on the CompOSE EOS the run evolves with.

static void SeedTorusNeutrinos(MeshBlockPack *pmbp, const torus_pgen &torus,
                               const Real tmin) {
  using NQTPolicy = Primitive::EOSCompOSE<Primitive::NQTLogs>;
  using LogPolicy = Primitive::EOSCompOSE<Primitive::NormalLogs>;
  if (dynamic_cast<dyngr::DynGRMHDPS<NQTPolicy, Primitive::ResetFloor> *>(pmbp->pdyngr)
      != nullptr) {
    SeedTorusNeutrinosImpl<NQTPolicy, Primitive::ResetFloor>(pmbp, torus, tmin);
  } else if (dynamic_cast<dyngr::DynGRMHDPS<LogPolicy, Primitive::ResetFloor> *>(
                 pmbp->pdyngr) != nullptr) {
    SeedTorusNeutrinosImpl<LogPolicy, Primitive::ResetFloor>(pmbp, torus, tmin);
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "The torus neutrino seed needs DynGRMHD with a CompOSE EOS and "
              << "reset_floor errors" << std::endl;
    exit(EXIT_FAILURE);
  }
}

//----------------------------------------------------------------------------------------
//! \fn void SeedTorusNeutrinosM1Impl
//! \brief SeedTorusNeutrinosImpl for grey M1: the same torus cells (InTorus, T >= tmin, the
//! same EOS calls), each species at the comoving-isotropic equilibrium the M1 source term
//! relaxes to.  J and n are radiationm1::NeutrinoDens at the cell's T and beta-equilibrium
//! chemical potentials, the heavy-lepton total split evenly over M1 species 2 and 3 as
//! CalcOpacityNurates splits it.  Isotropic in the fluid frame, the Eulerian moments are
//! E = (4 W^2 - 1) J/3, F_i = (4/3) J W^2 v_i = (4/3) J W u~_i and N = W n
//! (dyngr_neutrino_shock.cpp), stored densitized with sqrt(gamma), as u0 holds them.

template <class EOSPolicy, class ErrorPolicy>
static void SeedTorusNeutrinosM1Impl(MeshBlockPack *pmbp, const torus_pgen &torus,
                                     const Real tmin) {
  auto &eos = static_cast<dyngr::DynGRMHDPS<EOSPolicy, ErrorPolicy> *>(pmbp->pdyngr)
                  ->eos.ps.GetEOSMutable();
  const Real mb = eos.GetBaryonMass();
  auto code_units = eos.GetCodeUnitSystem();
  auto eos_units = eos.GetEOSUnitSystem();
  auto nurates_units = Primitive::MakeNGS();

  auto *pm1 = pmbp->pradm1;
  const radiationm1::NuratesParams nu_params = pm1->nurates_params;
  const Real E_floor = pm1->params.rad_E_floor;
  const Real N_floor = pm1->params.rad_N_floor;
  const int nvars = pm1->nvars;
  const int nspecies = pm1->nspecies;
  auto u0m1 = pm1->u0;
  auto w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;

  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  const int nmkji = pmbp->nmb_thispack*nkji;
  auto &size = pmbp->pmb->mb_size;
  const bool flat = pmbp->pcoord->coord_data.is_minkowski;
  const Real spin = pmbp->pcoord->coord_data.bh_spin;
  const torus_pgen trs = torus;

  // Cells seeded, left empty below tmin, and left empty because the EOS lookup failed
  Real nseed = 0.0, ncold = 0.0, nfail = 0.0;
  Kokkos::parallel_reduce("pgen_torus_nu_seed_m1",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &l_nseed, Real &l_ncold, Real &l_nfail) {
    int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
    if (!InTorus(trs, x1v, x2v, x3v)) return;

    // The matter state, exactly as the multifrequency seed and CalcOpacityNurates read it
    Real rho = w0(m,IDN,k,j,i);
    Real nb = rho/mb;
    Real Ye = w0(m,IYF,k,j,i);
    Real T = eos.GetTemperatureFromP(nb, w0(m,IPR,k,j,i), &Ye);
    Real mu_b  = eos.GetBaryonChemicalPotential(nb, T, &Ye);
    Real mu_q  = eos.GetChargeChemicalPotential(nb, T, &Ye);
    Real mu_le = eos.GetElectronLeptonChemicalPotential(nb, T, &Ye);
    Real mu_n = mu_b;
    Real mu_p = mu_b + mu_q;
    Real mu_e = mu_le - mu_q;
    if (!(Kokkos::isfinite(T) && T > 0.0 && Kokkos::isfinite(mu_n) &&
          Kokkos::isfinite(mu_p) && Kokkos::isfinite(mu_e))) {
      l_nfail += 1.0;  // leave the cell empty
      return;
    }
    if (T < tmin) {
      l_ncold += 1.0;  // leave the cell empty
      return;
    }
    Real n_nue, n_anue, n_nux, e_nue, e_anue, e_nux;
    radiationm1::NeutrinoDens(mu_n, mu_p, mu_e, T, n_nue, n_anue, n_nux, e_nue, e_anue,
                              e_nux, nu_params, code_units, eos_units, nurates_units);
    if (!(Kokkos::isfinite(n_nue) && Kokkos::isfinite(n_anue) && Kokkos::isfinite(n_nux) &&
          Kokkos::isfinite(e_nue) && Kokkos::isfinite(e_anue) && Kokkos::isfinite(e_nux))) {
      l_nfail += 1.0;  // leave the cell empty
      return;
    }
    const Real nuN[4] = {n_nue, n_anue, 0.5*n_nux, 0.5*n_nux};
    const Real nuJ[4] = {e_nue, e_anue, 0.5*e_nux, 0.5*e_nux};

    // W and u~_i = gamma_ij u~^j from the normal-frame velocity u~^i = W v^i in w0
    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, flat, spin, glower, gupper);
    const Real uu[3] = {w0(m,IVX,k,j,i), w0(m,IVY,k,j,i), w0(m,IVZ,k,j,i)};
    Real ul[3];
    for (int a = 0; a < 3; ++a) {
      ul[a] = glower[a+1][1]*uu[0] + glower[a+1][2]*uu[1] + glower[a+1][3]*uu[2];
    }
    const Real W = sqrt(1.0 + uu[0]*ul[0] + uu[1]*ul[1] + uu[2]*ul[2]);
    const Real vol = sqrt(adm::SpatialDet(glower[1][1], glower[1][2], glower[1][3],
                                          glower[2][2], glower[2][3], glower[3][3]));
    const Real cE = (4.0*W*W - 1.0)/3.0;
    const Real cF = (4.0/3.0)*W;
    for (int isp = 0; isp < nspecies; ++isp) {
      u0m1(m, radiationm1::CombinedIdx(isp, M1_E_IDX, nvars), k, j, i) =
          fmax(vol*cE*nuJ[isp], E_floor);
      u0m1(m, radiationm1::CombinedIdx(isp, M1_FX_IDX, nvars), k, j, i) =
          vol*cF*nuJ[isp]*ul[0];
      u0m1(m, radiationm1::CombinedIdx(isp, M1_FY_IDX, nvars), k, j, i) =
          vol*cF*nuJ[isp]*ul[1];
      u0m1(m, radiationm1::CombinedIdx(isp, M1_FZ_IDX, nvars), k, j, i) =
          vol*cF*nuJ[isp]*ul[2];
      u0m1(m, radiationm1::CombinedIdx(isp, M1_N_IDX, nvars), k, j, i) =
          fmax(vol*W*nuN[isp], N_floor);
    }
    l_nseed += 1.0;
  }, Kokkos::Sum<Real>(nseed), Kokkos::Sum<Real>(ncold), Kokkos::Sum<Real>(nfail));

#if MPI_PARALLEL_ENABLED
  Real sums[3] = {nseed, ncold, nfail};
  MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  nseed = sums[0];
  ncold = sums[1];
  nfail = sums[2];
#endif
  // The Eddington factor of the seeded state: isotropic in the fluid frame (xi = 0), so
  // chi = 1/3 for every closure.  The first closure call recomputes chi from scratch; this is
  // for what reads it before that (the t = 0 history and outputs).  In cells left empty
  // E = F = 0 and chi does not enter.
  Kokkos::deep_copy(pm1->chi, 1.0/3.0);

  if (global_variable::my_rank == 0) {
    std::cout << "Neutrino seed (grey M1): equilibrium in " << static_cast<long>(nseed)
              << " torus cells; empty: " << static_cast<long>(ncold) << " below T = "
              << tmin << " MeV, " << static_cast<long>(nfail) << " EOS lookup failures"
              << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void SeedTorusNeutrinosM1
//! \brief Dispatch SeedTorusNeutrinosM1Impl on the CompOSE EOS the run evolves with.

static void SeedTorusNeutrinosM1(MeshBlockPack *pmbp, const torus_pgen &torus,
                                 const Real tmin) {
  using NQTPolicy = Primitive::EOSCompOSE<Primitive::NQTLogs>;
  using LogPolicy = Primitive::EOSCompOSE<Primitive::NormalLogs>;
  if (dynamic_cast<dyngr::DynGRMHDPS<NQTPolicy, Primitive::ResetFloor> *>(pmbp->pdyngr)
      != nullptr) {
    SeedTorusNeutrinosM1Impl<NQTPolicy, Primitive::ResetFloor>(pmbp, torus, tmin);
  } else if (dynamic_cast<dyngr::DynGRMHDPS<LogPolicy, Primitive::ResetFloor> *>(
                 pmbp->pdyngr) != nullptr) {
    SeedTorusNeutrinosM1Impl<LogPolicy, Primitive::ResetFloor>(pmbp, torus, tmin);
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "The torus neutrino seed needs DynGRMHD with a CompOSE EOS and "
              << "reset_floor errors" << std::endl;
    exit(EXIT_FAILURE);
  }
}
#endif  // ENABLE_NURATES

template<class TorusEOS>
void SetupTorus(ParameterInput* pin, Mesh* pmy_mesh_, torus_pgen& torus) {
  MeshBlockPack* pmbp = pmy_mesh_->pmb_pack;
  TorusEOS eos{pin};

   // Compute angular momentum and prepare constants describing primitives
  if (torus.fm_torus) {
    torus.l_peak = CalculateLFromRPeak(torus, torus.r_peak);
  } else if (torus.chakrabarti_torus) {
    CalculateCN(torus, &torus.c_param, &torus.n_param);
    torus.l_peak = CalculateL(torus, torus.r_peak, 1.0);
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Unrecognized torus type in input file" << std::endl;
    exit(EXIT_FAILURE);
  }

  ConstructTorus(torus, eos);
  constexpr bool use_ye = std::is_same<TorusEOS, TabulatedEOS>::value;

  // Select either Hydro or MHD
  DvceArray5D<Real> u0_, w0_;
  int nvars_;
  if (pmbp->phydro != nullptr) {
    u0_ = pmbp->phydro->u0;
    w0_ = pmbp->phydro->w0;
    nvars_ = pmbp->phydro->nhydro;
  } else if (pmbp->pmhd != nullptr) {
    u0_ = pmbp->pmhd->u0;
    w0_ = pmbp->pmhd->w0;
    nvars_ = pmbp->pmhd->nmhd;
  }

  // Capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is;
  int js = indcs.js;
  int ks = indcs.ks;
  int ie = indcs.ie;
  int je = indcs.je;
  int ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  auto &coord = pmbp->pcoord->coord_data;
  const Real r_excise = coord.rexcise;
  const bool is_radiation_enabled = (pmbp->prad != nullptr);
  bool use_dyngr = (pmbp->pdyngr != nullptr);
  // Extract radiation parameters if enabled
  int nangles_ = 0;
  int nfreq_ = 1;
  int nrad_ = 0;
  DualArray2D<Real> nh_c_;
  DvceArray6D<Real> norm_to_tet_, tet_c_, tetcov_c_;
  DvceArray5D<Real> i0_;
  // Photons get the original blackbody seed (and radiation pressure in the equilibrium);
  // neutrinos get a Fermi-Dirac seed in the torus only (SeedTorusNeutrinos), added on
  // top of the matter.
  bool photon_rad_ = false;
  if (is_radiation_enabled) {
    nangles_ = pmbp->prad->prgeo->nangles;
    nfreq_ = pmbp->prad->nfreq;
    nrad_ = pmbp->prad->nspecies*pmbp->prad->nfreq*nangles_;
    nh_c_ = pmbp->prad->nh_c;
    norm_to_tet_ = pmbp->prad->norm_to_tet;
    tet_c_ = pmbp->prad->tet_c;
    tetcov_c_ = pmbp->prad->tetcov_c;
    i0_ = pmbp->prad->i0;
    photon_rad_ = !pmbp->prad->use_nurates;
  }

  auto &size = pmbp->pmb->mb_size;
  auto &adm = pmbp->padm->adm;
  auto &trs = torus;
  auto &eos_ = eos;
  Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
  Real ptotmax = std::numeric_limits<float>::min();
  const int nmkji = (pmbp->nmb_thispack)*indcs.nx3*indcs.nx2*indcs.nx1;
  const int nkji = indcs.nx3*indcs.nx2*indcs.nx1;
  const int nji  = indcs.nx2*indcs.nx1;

  Real gm1 = torus.gamma_adi - 1.0;

  // Default to ideal EOS if DynGRMHD is not enabled
  DynGRMHD_EOS eos_policy = DynGRMHD_EOS::eos_ideal;
  if (pmbp->pdyngr != nullptr) {
    eos_policy = pmbp->pdyngr->eos_policy;
  }

  Kokkos::parallel_reduce("pgen_torus1", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &max_ptot) {
    // compute m,k,j,i indices of thread and call function
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/indcs.nx1;
    int i = (idx - m*nkji - k*nji - j*indcs.nx1) + is;
    k += ks;
    j += js;

    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    Real &dx1 = size.d_view(m).dx1;
    Real &dx2 = size.d_view(m).dx2;
    Real &dx3 = size.d_view(m).dx3;

    auto &use_ye_ = use_ye;

    // Extract metric and inverse
    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
                            glower, gupper);

    // Calculate Boyer-Lindquist coordinates of cell
    Real r, theta, phi;
    GetBoyerLindquistCoordinates(trs, x1v, x2v, x3v, &r, &theta, &phi);
    Real sin_theta = sin(theta);
    Real cos_theta = cos(theta);
    Real sin_phi = sin(phi);
    Real cos_phi = cos(phi);

    // Account for tilt
    Real sin_vartheta;
    if (trs.psi != 0.0) {
      Real x = sin_theta * cos_phi;
      Real y = sin_theta * sin_phi;
      Real z = cos_theta;
      Real varx = trs.cos_psi * x - trs.sin_psi * z;
      Real vary = y;
      sin_vartheta = sqrt(SQR(varx) + SQR(vary));
    } else {
      sin_vartheta = fabs(sin_theta);
    }

    // Determine if we are in the torus
    Real log_h;
    bool in_torus = false;
    if (r >= trs.r_edge) {
      log_h = LogHAux(trs, r, sin_vartheta) - trs.log_HAux_edge;  // (FM 3.6)
      if (log_h >= 0.0) {
        in_torus = true;
      }
    }

    // Calculate background primitives -- to be consistent with the excision algorithm,
    // we have to recalculate r; we try to avoid excising cells within the horizon which
    // might have a corner sticking out of the horizon.
    Real r_excise, theta_excise, phi_excise;
    GetBoyerLindquistCoordinates(trs, x1v + copysign(0.5*dx1,x1v),
                                      x2v + copysign(0.5*dx2,x2v),
                                      x3v + copysign(0.5*dx3,x3v), &r_excise,
                                      &theta_excise, &phi_excise);
    Real rho_bg, pgas_bg;
    if (r_excise > 1.0) {
      rho_bg = trs.rho_min * pow(r, trs.rho_pow);
      pgas_bg = trs.pgas_min * pow(r, trs.pgas_pow);
    } else {
      rho_bg = trs.dexcise;
      pgas_bg = trs.pexcise;
    }

    //std::cout << "r_excise = " << r_excise << ", rho_bg = " << rho_bg << ", pgas_bg = " << pgas_bg << std::endl;

    Real rho = rho_bg;
    Real pgas = pgas_bg;
    Real uu1 = 0.0;
    Real uu2 = 0.0;
    Real uu3 = 0.0;
    Real urad = 0.0;
    Real perturbation = 0.0;
    Real ye = 0.5;
    // Overwrite primitives inside torus
    if (in_torus) {
      // Calculate perturbation
      auto rand_gen = rand_pool64.get_state(); // get random number state this thread
      perturbation = 2.0*trs.pert_amp*(rand_gen.frand() - 0.5);
      rand_pool64.free_state(rand_gen);        // free state for use by other threads

      // Calculate thermodynamic variables
      if (eos_policy == DynGRMHD_EOS::eos_ideal) {
        Real ptot_over_rho = gm1/trs.gamma_adi * (exp(log_h) - 1.0);
        rho = pow(ptot_over_rho, 1.0/gm1) / trs.rho_peak;
        Real temp = ptot_over_rho;
        if (photon_rad_) temp = CalculateT(trs, rho, ptot_over_rho);
        pgas = temp * rho;

        // Calculate radiation variables (photon radiation only)
        if (photon_rad_) urad = trs.arad * SQR(SQR(temp));
      } else if (eos_policy == DynGRMHD_EOS::eos_compose) {
        rho = GetRhoFromW(trs, log_h);
        pgas = GetPressureFromRho(trs, rho);
      }
      //std::cout << "in_torus = " << in_torus << ", rho= " << rho << ", rho_bg = " << rho_bg << ", log_h = " << log_h << std::endl;

      // Calculate velocities in Boyer-Lindquist coordinates
      Real u0_bl, u1_bl, u2_bl, u3_bl;
      CalculateVelocityInTiltedTorus(trs, r, theta, phi,
                                     &u0_bl, &u1_bl, &u2_bl, &u3_bl);

      // Transform to preferred coordinates
      Real u0, u1, u2, u3;
      TransformVector(trs, u0_bl, 0.0, u2_bl, u3_bl,
                      x1v, x2v, x3v, &u0, &u1, &u2, &u3);

      Real glower[4][4], gupper[4][4];
      ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
                              glower, gupper);
      uu1 = u1 - gupper[0][1]/gupper[0][0] * u0;
      uu2 = u2 - gupper[0][2]/gupper[0][0] * u0;
      uu3 = u3 - gupper[0][3]/gupper[0][0] * u0;

      // Compute Ye(rho) using analytic function
      ye = GetYe(trs, rho);
    }

    // Set primitive values, including random perturbations to pressure
    w0_(m,IDN,k,j,i) = fmax(rho, rho_bg);
    if (!use_dyngr) {
      w0_(m,IEN,k,j,i) = fmax(pgas, pgas_bg) * (1.0 + perturbation) / gm1;
    } else {
      w0_(m,IPR,k,j,i) = fmax(pgas, pgas_bg) * (1.0 + perturbation);
    }
    w0_(m,IVX,k,j,i) = uu1;
    w0_(m,IVY,k,j,i) = uu2;
    w0_(m,IVZ,k,j,i) = uu3;
    // Force capture of nvars_ outside constexpr-if for CUDA compatibility
    int nvars_local = nvars_;
    if constexpr (use_ye) {
      w0_(m,nvars_local,k,j,i) = ye;
    }

    // Set coordinate frame intensity: a blackbody at the gas temperature for photons,
    // zero for neutrinos (SeedTorusNeutrinos fills the torus cells below)
    if (photon_rad_) {
      Real q = glower[1][1]*uu1*uu1 + 2.0*glower[1][2]*uu1*uu2 + 2.0*glower[1][3]*uu1*uu3
             + glower[2][2]*uu2*uu2 + 2.0*glower[2][3]*uu2*uu3
             + glower[3][3]*uu3*uu3;
      Real uu0 = sqrt(1.0 + q);
      Real u_tet_[4];
      u_tet_[0] = (norm_to_tet_(m,0,0,k,j,i)*uu0 + norm_to_tet_(m,0,1,k,j,i)*uu1 +
                   norm_to_tet_(m,0,2,k,j,i)*uu2 + norm_to_tet_(m,0,3,k,j,i)*uu3);
      u_tet_[1] = (norm_to_tet_(m,1,0,k,j,i)*uu0 + norm_to_tet_(m,1,1,k,j,i)*uu1 +
                   norm_to_tet_(m,1,2,k,j,i)*uu2 + norm_to_tet_(m,1,3,k,j,i)*uu3);
      u_tet_[2] = (norm_to_tet_(m,2,0,k,j,i)*uu0 + norm_to_tet_(m,2,1,k,j,i)*uu1 +
                   norm_to_tet_(m,2,2,k,j,i)*uu2 + norm_to_tet_(m,2,3,k,j,i)*uu3);
      u_tet_[3] = (norm_to_tet_(m,3,0,k,j,i)*uu0 + norm_to_tet_(m,3,1,k,j,i)*uu1 +
                   norm_to_tet_(m,3,2,k,j,i)*uu2 + norm_to_tet_(m,3,3,k,j,i)*uu3);

      // Go through each species/frequency/angle radiation variable.
      Real urad_freq = urad/static_cast<Real>(nfreq_);
      for (int nn=0; nn<nrad_; ++nn) {
        int n = nn % nangles_;
        // Calculate direction in fluid frame
        Real un_t = (u_tet_[1]*nh_c_.d_view(n,1) + u_tet_[2]*nh_c_.d_view(n,2) +
                     u_tet_[3]*nh_c_.d_view(n,3));
        Real n0_f = u_tet_[0]*nh_c_.d_view(n,0) - un_t;

        // Calculate intensity in tetrad frame
        Real n0 = tet_c_(m,0,0,k,j,i); Real n_0 = 0.0;
        for (int d=0; d<4; ++d) {  n_0 += tetcov_c_(m,d,0,k,j,i)*nh_c_.d_view(n,d);  }
        i0_(m,nn,k,j,i) = n0*n_0*(urad_freq/(4.0*M_PI))/SQR(SQR(n0_f));
      }
    } else if (is_radiation_enabled) {
      for (int nn=0; nn<nrad_; ++nn) {
        i0_(m,nn,k,j,i) = 0.0;
      }
    }

    // Compute total pressure (equal to gas pressure in non-radiating runs)
    Real ptot;
    if (!use_dyngr) {
      ptot = gm1*w0_(m,IEN,k,j,i);
    } else {
      ptot = w0_(m,IPR,k,j,i);
    }
    if (photon_rad_) ptot += urad/3.0;
    max_ptot = fmax(ptot, max_ptot);
  }, Kokkos::Max<Real>(ptotmax));

  // Neutrinos: a comoving-isotropic Fermi-Dirac seed in the torus cells with
  // T >= problem/nu_seed_tmin (MeV), in equilibrium with the matter just set; the rest
  // stays empty.  problem/nu_seed = false starts the whole domain empty instead.  The
  // same for grey M1 (SeedTorusNeutrinosM1), in the same cells.
#if ENABLE_NURATES
  if constexpr (use_ye) {
    if (is_radiation_enabled && !photon_rad_ &&
        pin->GetOrAddBoolean("problem", "nu_seed", true)) {
      SeedTorusNeutrinos(pmbp, torus,
                         pin->GetOrAddReal("problem", "nu_seed_tmin", 1.0));
    }
    if (pmbp->pradm1 != nullptr && pin->GetOrAddBoolean("problem", "nu_seed", true)) {
      SeedTorusNeutrinosM1(pmbp, torus,
                           pin->GetOrAddReal("problem", "nu_seed_tmin", 1.0));
    }
  }
#endif

  // initialize ADM variables -----------------------------------------
  if (pmbp->padm != nullptr) {
    pmbp->padm->SetADMVariables(pmbp);
  }

  // Compute torus mass and max rho, T, p -----------------------------
  // max_rho also normalizes the vector potential for the tabulated EOS (see below).
  Real torus_mass = 0.0;
  Real max_rho = 0.0;
  Real max_T = 0.0;
  Real max_p = 0.0;
  bool is_minkowski_ = coord.is_minkowski;
  Real bh_spin_ = coord.bh_spin;
  bool use_dyngr_ = use_dyngr;
  Real gm1_ = gm1;
  const bool use_tab_eos_ = use_ye;  // plain capture: CUDA lambdas reject constexpr-if
  Kokkos::parallel_reduce("torus_mass",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real& mass_sum,
                Real& lmax_rho, Real& lmax_T, Real& lmax_p) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/indcs.nx1;
    int i = (idx - m*nkji - k*nji - j*indcs.nx1) + is;
    k += ks;
    j += js;

    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real dx1 = (x1max - x1min)/static_cast<Real>(indcs.nx1);
    Real dx2 = (x2max - x2min)/static_cast<Real>(indcs.nx2);
    Real dx3 = (x3max - x3min)/static_cast<Real>(indcs.nx3);
    Real dV = dx1 * dx2 * dx3;

    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);
    
    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, is_minkowski_, bh_spin_,
                            glower, gupper);
    
    // Compute sqrt(gamma) = sqrt(det(3-metric)) from the analytic metric, which does
    // not need the ADM arrays (absent without DynGR).
    Real sqrt_gamma = std::sqrt(adm::SpatialDet(glower[1][1], glower[1][2], glower[1][3],
                                                glower[2][2], glower[2][3], glower[3][3]));
    
    Real rho = w0_(m,IDN,k,j,i);
    // Lorentz factor from the normal-frame velocity u~^i: the conserved rest-mass density is
    // D = sqrt(gamma) rho W, so the mass is int D d^3x = int rho u^t sqrt(-g) d^3x
    const Real &uu1 = w0_(m,IVX,k,j,i);
    const Real &uu2 = w0_(m,IVY,k,j,i);
    const Real &uu3 = w0_(m,IVZ,k,j,i);
    Real usq = glower[1][1]*uu1*uu1 + 2.0*glower[1][2]*uu1*uu2 + 2.0*glower[1][3]*uu1*uu3
             + glower[2][2]*uu2*uu2 + 2.0*glower[2][3]*uu2*uu3 + glower[3][3]*uu3*uu3;
    Real lorentz = sqrt(1.0 + usq);
    Real p;
    if (!use_dyngr_) {
      p = gm1_*w0_(m,IEN,k,j,i);
    } else {
      p = w0_(m,IPR,k,j,i);
    }
    Real T = 0.0;  // the temperature table only exists for the tabulated EOS
    if (use_tab_eos_) {
      T = GetTemperatureFromRho(trs, rho);
    }

    mass_sum += rho * lorentz * sqrt_gamma * dV;
    lmax_rho = fmax(rho, lmax_rho);
    lmax_T   = fmax(T,   lmax_T);
    lmax_p   = fmax(p,   lmax_p);
  }, torus_mass, Kokkos::Max<Real>(max_rho),
     Kokkos::Max<Real>(max_T), Kokkos::Max<Real>(max_p));

#if MPI_PARALLEL_ENABLED
  Real global_mass;
  MPI_Allreduce(&torus_mass, &global_mass, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  torus_mass = global_mass;
  Real global_max[3], local_max[3] = {max_rho, max_T, max_p};
  MPI_Allreduce(local_max, global_max, 3, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  max_rho = global_max[0];
  max_T   = global_max[1];
  max_p   = global_max[2];
#endif
  if (global_variable::my_rank == 0) {
    std::cout << "Torus rest mass [M_sun] = " << torus_mass * trs.M_Msun
              << " (int sqrt(gamma) rho W d^3x over the mesh, atmosphere included)" << std::endl;
    std::cout << "Max rho    = " << max_rho << std::endl;
    std::cout << "Max T      = " << max_T << std::endl;
    std::cout << "Max p      = " << max_p << std::endl;
  }

  // initialize magnetic fields ---------------------------------------

  if (pmbp->pmhd != nullptr) {
    // parse some more parameters from input
    if (eos_policy == DynGRMHD_EOS::eos_compose) {
      torus.rho_max = max_rho;
    }
    torus.potential_beta_min = pin->GetOrAddReal("problem", "potential_beta_min", 100.0);
    torus.potential_cutoff   = pin->GetOrAddReal("problem", "potential_cutoff", 0.2);
    torus.is_vertical_field = pin->GetOrAddBoolean("problem", "vertical_field", false);

    // for FM torus:
    // Eqns 33, 34 of arxiv/2202.11721
    //  SANE -> potential_r_pow = 0
    //          potential_falloff = 0  (when 0 -> falloff is disabled)
    //          potential_rho_pow = 1
    //   MAD -> potential_r_pow = 3
    //          potential_falloff = 400
    //          potential_rho_pow = 1
    torus.potential_falloff  = pin->GetOrAddReal("problem", "potential_falloff", 0.0);
    torus.potential_r_pow    = pin->GetOrAddReal("problem", "potential_r_pow", 0.0);
    torus.potential_rho_pow  = pin->GetOrAddReal("problem", "potential_rho_pow", 1.0);

    // compute vector potential over all faces
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    DvceArray4D<Real> a1, a2, a3;
    Kokkos::realloc(a1, nmb,ncells3,ncells2,ncells1);
    Kokkos::realloc(a2, nmb,ncells3,ncells2,ncells1);
    Kokkos::realloc(a3, nmb,ncells3,ncells2,ncells1);

    auto &nghbr = pmbp->pmb->nghbr;
    auto &mblev = pmbp->pmb->mb_lev;
    auto trs = torus;

    par_for("pgen_vector_potential", DevExeSpace(), 0,nmb-1,ks,ke+1,js,je+1,is,ie+1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      int nx1 = indcs.nx1;
      Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
      Real x1f   = LeftEdgeX(i  -is, nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      int nx2 = indcs.nx2;
      Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
      Real x2f   = LeftEdgeX(j  -js, nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      int nx3 = indcs.nx3;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
      Real x3f   = LeftEdgeX(k  -ks, nx3, x3min, x3max);

      Real dx1 = size.d_view(m).dx1;
      Real dx2 = size.d_view(m).dx2;
      Real dx3 = size.d_view(m).dx3;

      a1(m,k,j,i) = A1(trs, x1v, x2f, x3f);
      a2(m,k,j,i) = A2(trs, x1f, x2v, x3f);
      a3(m,k,j,i) = A3(trs, x1f, x2f, x3v);

      // When neighboring MeshBock is at finer level, compute vector potential as sum of
      // values at fine grid resolution.  This guarantees flux on shared fine/coarse
      // faces is identical.

      // Correct A1 at x2-faces, x3-faces, and x2x3-edges
      if ((nghbr.d_view(m,8 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,9 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,10).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,11).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,12).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,13).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,14).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,15).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,40).lev > mblev.d_view(m) && j==js && k==ks) ||
          (nghbr.d_view(m,41).lev > mblev.d_view(m) && j==js && k==ks) ||
          (nghbr.d_view(m,42).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
          (nghbr.d_view(m,43).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
          (nghbr.d_view(m,44).lev > mblev.d_view(m) && j==js && k==ke+1) ||
          (nghbr.d_view(m,45).lev > mblev.d_view(m) && j==js && k==ke+1) ||
          (nghbr.d_view(m,46).lev > mblev.d_view(m) && j==je+1 && k==ke+1) ||
          (nghbr.d_view(m,47).lev > mblev.d_view(m) && j==je+1 && k==ke+1)) {
        Real xl = x1v + 0.25*dx1;
        Real xr = x1v - 0.25*dx1;
        a1(m,k,j,i) = 0.5*(A1(trs, xl,x2f,x3f) + A1(trs, xr,x2f,x3f));
      }

      // Correct A2 at x1-faces, x3-faces, and x1x3-edges
      if ((nghbr.d_view(m,0 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,1 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,2 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,3 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,4 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,5 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,6 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,7 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
          (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
          (nghbr.d_view(m,32).lev > mblev.d_view(m) && i==is && k==ks) ||
          (nghbr.d_view(m,33).lev > mblev.d_view(m) && i==is && k==ks) ||
          (nghbr.d_view(m,34).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
          (nghbr.d_view(m,35).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
          (nghbr.d_view(m,36).lev > mblev.d_view(m) && i==is && k==ke+1) ||
          (nghbr.d_view(m,37).lev > mblev.d_view(m) && i==is && k==ke+1) ||
          (nghbr.d_view(m,38).lev > mblev.d_view(m) && i==ie+1 && k==ke+1) ||
          (nghbr.d_view(m,39).lev > mblev.d_view(m) && i==ie+1 && k==ke+1)) {
        Real xl = x2v + 0.25*dx2;
        Real xr = x2v - 0.25*dx2;
        a2(m,k,j,i) = 0.5*(A2(trs, x1f,xl,x3f) + A2(trs, x1f,xr,x3f));
      }

      // Correct A3 at x1-faces, x2-faces, and x1x2-edges
      if ((nghbr.d_view(m,0 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,1 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,2 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,3 ).lev > mblev.d_view(m) && i==is) ||
          (nghbr.d_view(m,4 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,5 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,6 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,7 ).lev > mblev.d_view(m) && i==ie+1) ||
          (nghbr.d_view(m,8 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,9 ).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,10).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,11).lev > mblev.d_view(m) && j==js) ||
          (nghbr.d_view(m,12).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,13).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,14).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,15).lev > mblev.d_view(m) && j==je+1) ||
          (nghbr.d_view(m,16).lev > mblev.d_view(m) && i==is && j==js) ||
          (nghbr.d_view(m,17).lev > mblev.d_view(m) && i==is && j==js) ||
          (nghbr.d_view(m,18).lev > mblev.d_view(m) && i==ie+1 && j==js) ||
          (nghbr.d_view(m,19).lev > mblev.d_view(m) && i==ie+1 && j==js) ||
          (nghbr.d_view(m,20).lev > mblev.d_view(m) && i==is && j==je+1) ||
          (nghbr.d_view(m,21).lev > mblev.d_view(m) && i==is && j==je+1) ||
          (nghbr.d_view(m,22).lev > mblev.d_view(m) && i==ie+1 && j==je+1) ||
          (nghbr.d_view(m,23).lev > mblev.d_view(m) && i==ie+1 && j==je+1)) {
        Real xl = x3v + 0.25*dx3;
        Real xr = x3v - 0.25*dx3;
        a3(m,k,j,i) = 0.5*(A3(trs, x1f,x2f,xl) + A3(trs, x1f,x2f,xr));
      }
    });

    auto &b0 = pmbp->pmhd->b0;
    par_for("pgen_b0", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      // Compute face-centered fields from curl(A).
      Real dx1 = size.d_view(m).dx1;
      Real dx2 = size.d_view(m).dx2;
      Real dx3 = size.d_view(m).dx3;

      b0.x1f(m,k,j,i) = ((a3(m,k,j+1,i) - a3(m,k,j,i))/dx2 -
                          (a2(m,k+1,j,i) - a2(m,k,j,i))/dx3);
      b0.x2f(m,k,j,i) = ((a1(m,k+1,j,i) - a1(m,k,j,i))/dx3 -
                          (a3(m,k,j,i+1) - a3(m,k,j,i))/dx1);
      b0.x3f(m,k,j,i) = ((a2(m,k,j,i+1) - a2(m,k,j,i))/dx1 -
                          (a1(m,k,j+1,i) - a1(m,k,j,i))/dx2);

      // Include extra face-component at edge of block in each direction
      if (i==ie) {
        b0.x1f(m,k,j,i+1) = ((a3(m,k,j+1,i+1) - a3(m,k,j,i+1))/dx2 -
                              (a2(m,k+1,j,i+1) - a2(m,k,j,i+1))/dx3);
      }
      if (j==je) {
        b0.x2f(m,k,j+1,i) = ((a1(m,k+1,j+1,i) - a1(m,k,j+1,i))/dx3 -
                              (a3(m,k,j+1,i+1) - a3(m,k,j+1,i))/dx1);
      }
      if (k==ke) {
        b0.x3f(m,k+1,j,i) = ((a2(m,k+1,j,i+1) - a2(m,k+1,j,i))/dx1 -
                              (a1(m,k+1,j+1,i) - a1(m,k+1,j,i))/dx2);
      }
    });

    // Compute cell-centered fields
    auto &bcc_ = pmbp->pmhd->bcc0;
    par_for("pgen_bcc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      // cell-centered fields are simple linear average of face-centered fields
      Real& w_bx = bcc_(m,IBX,k,j,i);
      Real& w_by = bcc_(m,IBY,k,j,i);
      Real& w_bz = bcc_(m,IBZ,k,j,i);
      w_bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
      w_by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
      w_bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
    });

    // find maximum bsq
    Real bsqmax = std::numeric_limits<float>::min();
    Real bsqmax_intorus = std::numeric_limits<float>::min();
    const int nmkji = (pmbp->nmb_thispack)*indcs.nx3*indcs.nx2*indcs.nx1;
    const int nkji = indcs.nx3*indcs.nx2*indcs.nx1;
    const int nji  = indcs.nx2*indcs.nx1;
    Kokkos::parallel_reduce("torus_beta", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &max_bsq, Real &max_bsq_intorus) {
      // compute m,k,j,i indices of thread and call function
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/indcs.nx1;
      int i = (idx - m*nkji - k*nji - j*indcs.nx1) + is;
      k += ks;
      j += js;

      // Extract metric components
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);
      Real glower[4][4], gupper[4][4];
      ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
                              glower, gupper);

      // Calculate Boyer-Lindquist coordinates of cell
      Real r, theta, phi;
      GetBoyerLindquistCoordinates(trs, x1v, x2v, x3v, &r, &theta, &phi);
      Real sin_theta = sin(theta);
      Real cos_theta = cos(theta);
      Real sin_phi = sin(phi);
      Real cos_phi = cos(phi);

      // Account for tilt
      Real sin_vartheta;
      if (trs.psi != 0.0) {
        Real x = sin_theta * cos_phi;
        Real y = sin_theta * sin_phi;
        Real z = cos_theta;
        Real varx = trs.cos_psi * x - trs.sin_psi * z;
        Real vary = y;
        sin_vartheta = sqrt(SQR(varx) + SQR(vary));
      } else {
        sin_vartheta = fabs(sin_theta);
      }

      // Determine if we are in the torus
      Real log_h;
      bool in_torus = false;
      if (r >= trs.r_edge) {
        log_h = LogHAux(trs, r, sin_vartheta) - trs.log_HAux_edge;  // (FM 3.6)
        if (log_h >= 0.0) {
          in_torus = true;
        }
      }

      // Extract primitive velocity, magnetic field B^i, and gas pressure
      Real &wvx = w0_(m,IVX,k,j,i);
      Real &wvy = w0_(m,IVY,k,j,i);
      Real &wvz = w0_(m,IVZ,k,j,i);
      Real &wbx = bcc_(m,IBX,k,j,i);
      Real &wby = bcc_(m,IBY,k,j,i);
      Real &wbz = bcc_(m,IBZ,k,j,i);

      // Calculate 4-velocity (exploiting symmetry of metric)
      Real q = glower[1][1]*wvx*wvx +2.0*glower[1][2]*wvx*wvy +2.0*glower[1][3]*wvx*wvz
              + glower[2][2]*wvy*wvy +2.0*glower[2][3]*wvy*wvz
              + glower[3][3]*wvz*wvz;
      Real alpha = sqrt(-1.0/gupper[0][0]);
      Real lor = sqrt(1.0 + q);
      Real u0 = lor / alpha;
      Real u1 = wvx - alpha * lor * gupper[0][1];
      Real u2 = wvy - alpha * lor * gupper[0][2];
      Real u3 = wvz - alpha * lor * gupper[0][3];

      // lower vector indices
      Real u_1 = glower[1][0]*u0 + glower[1][1]*u1 + glower[1][2]*u2 + glower[1][3]*u3;
      Real u_2 = glower[2][0]*u0 + glower[2][1]*u1 + glower[2][2]*u2 + glower[2][3]*u3;
      Real u_3 = glower[3][0]*u0 + glower[3][1]*u1 + glower[3][2]*u2 + glower[3][3]*u3;

      // Calculate 4-magnetic field
      Real b0 = u_1*wbx + u_2*wby + u_3*wbz;
      Real b1 = (wbx + b0 * u1) / u0;
      Real b2 = (wby + b0 * u2) / u0;
      Real b3 = (wbz + b0 * u3) / u0;

      // lower vector indices and compute bsq
      Real b_0 = glower[0][0]*b0 + glower[0][1]*b1 + glower[0][2]*b2 + glower[0][3]*b3;
      Real b_1 = glower[1][0]*b0 + glower[1][1]*b1 + glower[1][2]*b2 + glower[1][3]*b3;
      Real b_2 = glower[2][0]*b0 + glower[2][1]*b1 + glower[2][2]*b2 + glower[2][3]*b3;
      Real b_3 = glower[3][0]*b0 + glower[3][1]*b1 + glower[3][2]*b2 + glower[3][3]*b3;
      Real bsq = b0*b_0 + b1*b_1 + b2*b_2 + b3*b_3;

      max_bsq = fmax(bsq, max_bsq);
      if (in_torus) {
        max_bsq_intorus = fmax(bsq, max_bsq_intorus);
      }
    }, Kokkos::Max<Real>(bsqmax), Kokkos::Max<Real>(bsqmax_intorus));

  #if MPI_PARALLEL_ENABLED
      // get maximum value of gas pressure and bsq over all MPI ranks
      MPI_Allreduce(MPI_IN_PLACE, &ptotmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &bsqmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &bsqmax_intorus, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  #endif

    // Apply renormalization of magnetic field
    Real bnorm = sqrt((ptotmax/(0.5*bsqmax))/torus.potential_beta_min);
    // Since vertical field extends beyond torus, normalize based on values in torus
    if (torus.is_vertical_field) {
      bnorm = sqrt((ptotmax/(0.5*bsqmax_intorus))/torus.potential_beta_min);
    }

    par_for("pgen_normb0", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      b0.x1f(m,k,j,i) *= bnorm;
      b0.x2f(m,k,j,i) *= bnorm;
      b0.x3f(m,k,j,i) *= bnorm;
      if (i==ie) { b0.x1f(m,k,j,i+1) *= bnorm; }
      if (j==je) { b0.x2f(m,k,j+1,i) *= bnorm; }
      if (k==ke) { b0.x3f(m,k+1,j,i) *= bnorm; }
    });

    // Recompute cell-centered magnetic field
    par_for("pgen_normbcc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      // cell-centered fields are simple linear average of face-centered fields
      Real& w_bx = bcc_(m,IBX,k,j,i);
      Real& w_by = bcc_(m,IBY,k,j,i);
      Real& w_bz = bcc_(m,IBZ,k,j,i);
      w_bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
      w_by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
      w_bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
    });
  }

  // Convert primitives to conserved
  if (pmbp->padm == nullptr) {
    if (pmbp->phydro != nullptr) {
      pmbp->phydro->peos->PrimToCons(w0_, u0_, is, ie, js, je, ks, ke);
    } else if (pmbp->pmhd != nullptr) {
      auto &bcc0_ = pmbp->pmhd->bcc0;
      pmbp->pmhd->peos->PrimToCons(w0_, bcc0_, u0_, is, ie, js, je, ks, ke);
    }
  } else {
    //pmbp->pdyngr->PrimToConInit(0, (n1-1), 0, (n2-1), 0, (n3-1));
    pmbp->pdyngr->PrimToConInit(is, ie, js, je, ks, ke);
  }

  return;

}

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Sets initial conditions for either Fishbone-Moncrief or Chakrabarti torus in GR
//! Compile with '-D PROBLEM=gr_torus' to enroll as user-specific problem generator
//!  assumes x3 is axisymmetric direction

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (!pmbp->pcoord->is_general_relativistic &&
      !pmbp->pcoord->is_dynamical_relativistic) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "GR torus problem can only be run when GR defined in <coord> block"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  torus_pgen torus;

  // User boundary function
  user_bcs_func = NoInflowTorus;

  // Select either Hydro or MHD
  std::string block;
  if (pmbp->phydro != nullptr) {
    block = std::string("hydro");
  } else if (pmbp->pmhd != nullptr) {
    block = std::string("mhd");
  }
  torus.gamma_adi = pin->GetOrAddReal(block, "gamma", 5.0/3.0);
  //torus.rho_min = pin->GetOrAddReal(block, "dfloor", (FLT_MIN));
  
  // Get Radiation constant (if radiation enabled)
  if (pmbp->prad != nullptr) {
    torus.arad = pmbp->prad->arad;
  }

  auto &coord = pmbp->pcoord->coord_data;
  // Extract BH parameters
  torus.spin = coord.bh_spin;
  const Real r_excise = coord.rexcise;
  const bool is_radiation_enabled = (pmbp->prad != nullptr);

  // Spherical Grid for user-defined history.  The innermost sphere defaults to the horizon,
  // or with radiation (multifrequency or grey M1) to the first integer radius 1 M outside the
  // excision; problem/hst_r_inner sets it, so that a fluid run and its radiation twin can
  // share every sphere.
  auto &grids = spherical_grids;
  const bool any_radiation = is_radiation_enabled || (pmbp->pradm1 != nullptr);
  const Real rflux = pin->GetOrAddReal("problem", "hst_r_inner",
    (any_radiation) ? ceil(r_excise + 1.0) : 1.0 + sqrt(1.0 - SQR(torus.spin)));
  // Only spheres that fit inside the mesh: outside it the interpolation returns zeros.
  auto &msize = pmy_mesh_->mesh_size;
  const Real rbox = fmin(fmin(fmin(-msize.x1min, msize.x1max), fmin(-msize.x2min, msize.x2max)),
                         fmin(-msize.x3min, msize.x3max));
  for (Real rad : {rflux, 12.0, 24.0, 50.0, 100.0, 200.0, 300.0, 400.0}) {
    if (rad < rbox) {
      grids.push_back(std::make_unique<SphericalGrid>(pmbp, 5, rad));
    } else if (global_variable::my_rank == 0) {
      std::cout << "Torus history: skipping the flux sphere at r = " << rad
                << " M, outside the mesh" << std::endl;
    }
  }
  user_hist_func = TorusFluxes;

  // return if restart
  if (restart) return;

  // Read problem-specific parameters from input file
  // global parameters
  torus.rho_min = pin->GetReal("problem", "rho_min");
  torus.rho_pow = pin->GetReal("problem", "rho_pow");
  torus.pgas_min = pin->GetReal("problem", "pgas_min");
  torus.pgas_pow = pin->GetReal("problem", "pgas_pow");
  torus.psi = pin->GetOrAddReal("problem", "tilt_angle", 0.0) * (M_PI/180.0);
  torus.sin_psi = sin(torus.psi);
  torus.cos_psi = cos(torus.psi);
  torus.rho_max = pin->GetReal("problem", "rho_max");
  torus.r_edge = pin->GetReal("problem", "r_edge");
  torus.r_peak = pin->GetReal("problem", "r_peak");
  torus.n_param = pin->GetOrAddReal("problem", "n_param",0.0);
  torus.prograde = pin->GetOrAddBoolean("problem","prograde",true);
  torus.fm_torus = pin->GetOrAddBoolean("problem", "fm_torus", false);
  torus.chakrabarti_torus = pin->GetOrAddBoolean("problem", "chakrabarti_torus", false);
  if (pmbp->pdyngr != nullptr &&
      pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_compose) {
    SyncTorusUnitsWithEOS(pin, pmbp);
  }
  torus.M_Msun = pin->GetOrAddReal("problem", "M_Msun", 1.0);
  torus.rho_code_to_cgs =
      Primitive::MakeGeometricMass(torus.M_Msun).MassDensityConversion(Primitive::MakeCGS());

  // Parameters for analytic s(rho) function
  // s(rho) = s_0_param - s_bar * arctan(rho/rho_0_s) for rho <= rho_star
  // s(rho) = s_transition - s_bar * log(rho/rho_star) / var for rho > rho_star
  torus.s_0_param = pin->GetOrAddReal("problem", "s_0_param", 17.0);
  torus.s_bar = pin->GetOrAddReal("problem", "s_bar", 6.0);
  torus.rho_0_s = pin->GetOrAddReal("problem", "rho_0_s", 0.3e10);
  torus.rho_star = pin->GetOrAddReal("problem", "rho_star", 3.0e10);

  // Parameters for analytic Ye(rho) function
  // Ye(rho) = Ye_0_param - Ye_bar * arctan(rho/rho_0_Ye)
  torus.Ye_0_param = pin->GetOrAddReal("problem", "Ye_0_param", 0.35);
  torus.Ye_bar = pin->GetOrAddReal("problem", "Ye_bar", 0.15);
  torus.rho_0_Ye = pin->GetOrAddReal("problem", "rho_0_Ye", 0.63e10);
  torus.ye_beta_eq = pin->GetOrAddBoolean("problem", "Ye_beta_eq", false);

  // excision parameters
  torus.dexcise = coord.dexcise;
  torus.pexcise = coord.pexcise;

  torus.pert_amp = pin->GetOrAddReal("problem", "pert_amp", 0.0);

  // Select the right Torus template based on the EOS we need.
  // Default to ideal EOS if DynGRMHD is not enabled
  DynGRMHD_EOS eos_policy = DynGRMHD_EOS::eos_ideal;
  if (pmbp->pdyngr != nullptr) {
    eos_policy = pmbp->pdyngr->eos_policy;
  }

  if (eos_policy == DynGRMHD_EOS::eos_ideal) {
    SetupTorus<IdealGasEOS>(pin, pmy_mesh_, torus);
  } else if (eos_policy == DynGRMHD_EOS::eos_compose) {
    SetupTorus<TabulatedEOS>(pin, pmy_mesh_, torus);
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Unknown EOS requested for torus problem (got eos_policy=" 
              << static_cast<int>(eos_policy) << ")" << std::endl;
    exit(EXIT_FAILURE);
  }

  return;
}

//----------------------------------------------------------------------------------------
// Function for calculating angular momentum variable l in Fishbone-Moncrief torus
// Inputs:
//   r: desired radius of pressure maximum
// Outputs:
//   returned value: l = u^t u_\phi such that pressure maximum occurs at r_peak
// Notes:
//   beware many different definitions of l abound; this is *not* -u_phi/u_t
//   Harm has a similar function: lfish_calc() in init.c
//     Harm's function assumes M = 1 and that corotation is desired
//     it is equivalent to this, though seeing this requires much manipulation
//   implements (3.8) from Fishbone & Moncrief 1976, ApJ 207 962
//   assumes corotation

KOKKOS_INLINE_FUNCTION
static Real CalculateLFromRPeak(struct torus_pgen pgen, Real r) {
  Real sgn = (pgen.prograde) ? 1.0 : -1.0;
  Real num = sgn*(SQR(r*r) + SQR(pgen.spin*r) - 2.0*SQR(pgen.spin)*r)
           - pgen.spin*(r*r - pgen.spin*pgen.spin)*sqrt(r);
  Real denom = SQR(r) - 3.0*r + sgn*2.0*pgen.spin*sqrt(r);
  return 1.0/r * sqrt(1.0/r) * num/denom;
}


//----------------------------------------------------------------------------------------
// Function to calculate enthalpy in Fishbone-Moncrief torus or Chakrabarti torus
// Inputs:
//   r: radial Boyer-Lindquist coordinate
//   sin_theta: sine of polar Boyer-Lindquist coordinate
// Outputs:
//   returned value: log(h)
// Notes:
//   enthalpy defined here as h = p_gas/rho
//   references Fishbone & Moncrief 1976, ApJ 207 962 (FM)
//   implements first half of (FM 3.6)
//   references Chakrabarti, S. 1985, ApJ 288, 1

KOKKOS_INLINE_FUNCTION
static Real LogHAux(struct torus_pgen pgen, Real r, Real sin_theta) {
  bool use_aurora = true;
  Real logh;
  if (pgen.fm_torus) {
    Real sin_sq_theta = SQR(sin_theta);
    Real cos_sq_theta = 1.0 - sin_sq_theta;
    Real delta = SQR(r) - 2.0*r + SQR(pgen.spin);            // \Delta
    Real sigma = SQR(r) + SQR(pgen.spin)*cos_sq_theta;       // \Sigma
    Real aa = SQR(SQR(r)+SQR(pgen.spin)) - delta*SQR(pgen.spin)*sin_sq_theta;  // A
    Real exp_2nu = sigma * delta / aa;                       // \exp(2\nu) (FM 3.5)
    Real exp_2psi = aa / sigma * sin_sq_theta;               // \exp(2\psi) (FM 3.5)
    Real exp_neg2chi = exp_2nu / exp_2psi;                   // \exp(-2\chi) (cf. FM 2.15)
    Real omega = 2.0*pgen.spin*r/aa;                         // \omega (FM 3.5)
    Real var_a = sqrt(1.0 + 4.0*SQR(pgen.l_peak)*exp_neg2chi);
    Real var_b = 0.5 * log((1.0+var_a) / (sigma*delta/aa));
    Real var_c = -0.5 * var_a;
    Real var_d = -pgen.l_peak * omega;
    logh = var_b + var_c + var_d;                            // (FM 3.4)
  } else { // Chakrabarti
    Real l = CalculateL(pgen, r, sin_theta);
    Real u_t = CalculateCovariantUT(pgen, r, sin_theta, l);
    Real l_edge = CalculateL(pgen, pgen.r_edge, 1.0);
    Real u_t_edge = CalculateCovariantUT(pgen, pgen.r_edge, 1.0, l_edge);
    Real h = u_t_edge/u_t;
    if (pgen.n_param==1.0) {
      h *= pow(l_edge/l, SQR(pgen.c_param)/(SQR(pgen.c_param)-1.0));
    } else {
      Real pow_c = 2.0/pgen.n_param;
      Real pow_l = 2.0-2.0/pgen.n_param;
      Real pow_abs = pgen.n_param/(2.0-2.0*pgen.n_param);
      h *= (pow(fabs(1.0 - pow(pgen.c_param, pow_c)*pow(l   , pow_l)), pow_abs) *
            pow(fabs(1.0 - pow(pgen.c_param, pow_c)*pow(l_edge, pow_l)), -1.0*pow_abs));
    }
    if (use_aurora) { 
      if (std::isfinite(h) && h >= 1.0) {
        logh = log(h);
      } else if (fabs(h-1.0) <= 1e-15) {
        logh = 0.0;
      } else { 
        logh = -1.0;
      } 
    } else {
      if (std::isfinite(h) && h >= 1.0) {
        logh = log(h);
      } else {
        logh = -1.0;
      }
    }
  }
  return logh;
}

//----------------------------------------------------------------------------------------
// Function to calculate T for radiating runs, assuming pressure and temp equilibrium
// Outputs:
//   returned value: temperature (p_gas / rho)
// Notes:
//   equation has form b4 * T^4 + T + b0 = 0

KOKKOS_INLINE_FUNCTION
static Real CalculateT(struct torus_pgen pgen, Real rho, Real ptot_over_rho) {
  // Calculate quartic coefficients
  Real b4 = pgen.arad / (3.0 * rho);
  Real b0 = -ptot_over_rho;

  // Calculate real root of z^3 - 4*b0/b4 * z - 1/b4^2 = 0
  Real delta1 = 0.25 - 64.0 * b0 * b0 * b0 * b4 / 27.0;
  if (delta1 < 0.0) {
    return 0.0;
  }
  delta1 = sqrt(delta1);
  if (delta1 < 0.5) {
    return 0.0;
  }
  Real zroot;
  if (delta1 > 1.0e11) {  // to avoid small number cancellation
    zroot = pow(delta1, -2.0/3.0) / 3.0;
  } else {
    zroot = pow(0.5 + delta1, 1.0/3.0) - pow(-0.5 + delta1, 1.0/3.0);
  }
  if (zroot < 0.0) {
    return 0.0;
  }
  zroot *= pow(b4, -2.0/3.0);

  // Calculate quartic root using cubic root
  Real rcoef = sqrt(zroot);
  Real delta2 = -zroot + 2.0 / (b4 * rcoef);
  if (delta2 < 0.0) {
    return 0.0;
  }
  delta2 = sqrt(delta2);
  Real root = 0.5 * (delta2 - rcoef);
  if (root < 0.0) {
    return 0.0;
  }
  return root;
}

//----------------------------------------------------------------------------------------
// Function for calculating c, n parameters controlling angular momentum profile
// in Chakrabarti torus, where l = c * lambda^n. edited so that n can be pre-specified
// such that the assumption of keplerian angular momentum at the inner edge is dropped

KOKKOS_INLINE_FUNCTION
static void CalculateCN(struct torus_pgen pgen, Real *cparam, Real *nparam) {
  Real n_input = pgen.n_param;
  Real nn; // slope of angular momentum profile
  Real cc; // constant of angular momentum profile
  Real l_edge = ((SQR(pgen.r_edge) + SQR(pgen.spin) - 2.0*pgen.spin*sqrt(pgen.r_edge))/
                 (sqrt(pgen.r_edge)*(pgen.r_edge - 2.0) + pgen.spin));
  Real l_peak = ((SQR(pgen.r_peak) + SQR(pgen.spin) - 2.0*pgen.spin*sqrt(pgen.r_peak))/
                 (sqrt(pgen.r_peak)*(pgen.r_peak - 2.0) + pgen.spin));
  Real lambda_edge = sqrt((l_edge*(-2.0*pgen.spin*l_edge + SQR(pgen.r_edge)*pgen.r_edge
                                   + SQR(pgen.spin)*(2.0+pgen.r_edge)))/
                          (2.0*pgen.spin + l_edge*(pgen.r_edge - 2.0)));
  Real lambda_peak = sqrt((l_peak*(-2.0*pgen.spin*l_peak + SQR(pgen.r_peak)*pgen.r_peak
                                   + SQR(pgen.spin)*(2.0+pgen.r_peak)))/
                          (2.0*pgen.spin + l_peak*(pgen.r_peak - 2.0)));
  if (n_input == 0.0) {
    nn = log(l_peak/l_edge)/log(lambda_peak/lambda_edge);
    cc = l_edge*pow(lambda_edge, -nn);
  } else {
    nn = n_input;
    cc = l_peak*pow(lambda_peak, -nn);
  }
  *cparam = cc;
  *nparam = nn;
  return;
}

//----------------------------------------------------------------------------------------
// Function for calculating l in Chakrabarti torus

KOKKOS_INLINE_FUNCTION
static Real CalculateL(struct torus_pgen pgen, Real r, Real sin_theta) {
  // Compute BL metric components
  Real sigma = SQR(r) + SQR(pgen.spin)*(1.0-SQR(sin_theta));
  Real g_00 = -1.0 + 2.0*r/sigma;
  Real g_03 = -2.0*pgen.spin*r/sigma*SQR(sin_theta);
  Real g_33 = (SQR(r) + SQR(pgen.spin) +
               2.0*SQR(pgen.spin)*r/sigma*SQR(sin_theta))*SQR(sin_theta);

  // Perform bisection
  Real l_min = 1.0;
  Real l_max = 100.0;
  Real l_val = 0.5*(l_min + l_max);
  int max_iterations = 25;
  Real tol_rel = 1.0e-8;
  for (int n=0; n<max_iterations; ++n) {
    Real error_rel = 0.5*(l_max - l_min)/l_val;
    if (error_rel < tol_rel) {
      break;
    }
    Real residual = pow(l_val/pgen.c_param, 2.0/pgen.n_param) +
                    (l_val*g_33 + SQR(l_val)*g_03)/(g_03 + l_val*g_00);
    if (residual < 0.0) {
      l_min = l_val;
      l_val = 0.5 * (l_min + l_max);
    } else if (residual > 0.0) {
      l_max = l_val;
      l_val = 0.5 * (l_min + l_max);
    } else if (residual == 0.0) {
      break;
    }
  }
  return l_val;
}

//----------------------------------------------------------------------------------------
// Function to calculate time component of contravariant four velocity in BL
// Inputs:
//   r: radial Boyer-Lindquist coordinate
//   sin_theta: sine of polar Boyer-Lindquist coordinate
// Outputs:
//   returned value: u_t

KOKKOS_INLINE_FUNCTION
static Real CalculateCovariantUT(struct torus_pgen pgen, Real r, Real sin_theta, Real l) {
  // Compute BL metric components
  Real sigma = SQR(r) + SQR(pgen.spin)*(1.0-SQR(sin_theta));
  Real g_00 = -1.0 + 2.0*r/sigma;
  Real g_03 = -2.0*pgen.spin*r/sigma*SQR(sin_theta);
  Real g_33 = (SQR(r) + SQR(pgen.spin) +
               2.0*SQR(pgen.spin)*r/sigma*SQR(sin_theta))*SQR(sin_theta);

  // Compute time component of covariant BL 4-velocity
  Real u_t = -sqrt(fmax((SQR(g_03) - g_00*g_33)/(g_33 + 2.0*l*g_03 + SQR(l)*g_00), 0.0));
  return u_t;
}

//----------------------------------------------------------------------------------------
// Function for returning corresponding Boyer-Lindquist coordinates of point
// Inputs:
//   x1,x2,x3: global coordinates to be converted
// Outputs:
//   pr,ptheta,pphi: variables pointed to set to Boyer-Lindquist coordinates

KOKKOS_INLINE_FUNCTION
static void GetBoyerLindquistCoordinates(struct torus_pgen pgen,
                                         Real x1, Real x2, Real x3,
                                         Real *pr, Real *ptheta, Real *pphi) {
  Real rad = sqrt(SQR(x1) + SQR(x2) + SQR(x3));
  Real r = fmax((sqrt( SQR(rad) - SQR(pgen.spin) + sqrt(SQR(SQR(rad)-SQR(pgen.spin))
                      + 4.0*SQR(pgen.spin)*SQR(x3)) ) / sqrt(2.0)), 1.0);
  *pr = r;
  *ptheta = (fabs(x3/r) < 1.0) ? acos(x3/r) : acos(copysign(1.0, x3));
  *pphi = atan2(r*x2-pgen.spin*x1, pgen.spin*x2+r*x1) -
          pgen.spin*r/(SQR(r)-2.0*r+SQR(pgen.spin));
  return;
}

//----------------------------------------------------------------------------------------
// Function for computing 4-velocity components at a given position inside tilted torus
// Inputs:
//   r: Boyer-Lindquist r
//   theta,phi: Boyer-Lindquist theta and phi in BH-aligned coordinates
// Outputs:
//   pu0,pu1,pu2,pu3: u^\mu set (Boyer-Lindquist coordinates)
// Notes:
//   first finds corresponding location in untilted torus
//   next calculates velocity at that point in untilted case
//   finally transforms that velocity into coordinates in which torus is tilted

KOKKOS_INLINE_FUNCTION
static void CalculateVelocityInTiltedTorus(struct torus_pgen pgen,
                                           Real r, Real theta, Real phi, Real *pu0,
                                           Real *pu1, Real *pu2, Real *pu3) {
  // Calculate corresponding location
  Real sin_theta = sin(theta);
  Real cos_theta = cos(theta);
  Real sin_phi = sin(phi);
  Real cos_phi = cos(phi);
  Real sin_vartheta, cos_vartheta, varphi;
  if (pgen.psi != 0.0) {
    Real x = sin_theta * cos_phi;
    Real y = sin_theta * sin_phi;
    Real z = cos_theta;
    Real varx = pgen.cos_psi * x - pgen.sin_psi * z;
    Real vary = y;
    Real varz = pgen.sin_psi * x + pgen.cos_psi * z;
    sin_vartheta = sqrt(SQR(varx) + SQR(vary));
    cos_vartheta = varz;
    varphi = atan2(vary, varx);
  } else {
    sin_vartheta = fabs(sin_theta);
    cos_vartheta = cos_theta;
    varphi = (sin_theta < 0.0) ? (phi - M_PI) : phi;
  }
  Real sin_varphi = sin(varphi);
  Real cos_varphi = cos(varphi);

  // Calculate untilted velocity
  Real u0_tilt, u3_tilt;
  CalculateVelocityInTorus(pgen, r, sin_vartheta, &u0_tilt, &u3_tilt);
  Real u1_tilt = 0.0;
  Real u2_tilt = 0.0;

  // Account for tilt
  *pu0 = u0_tilt;
  *pu1 = u1_tilt;
  if (pgen.psi != 0.0) {
    Real dtheta_dvartheta =
        (pgen.cos_psi * sin_vartheta
         + pgen.sin_psi * cos_vartheta * cos_varphi) / sin_theta;
    Real dtheta_dvarphi = -pgen.sin_psi * sin_vartheta * sin_varphi / sin_theta;
    Real dphi_dvartheta = pgen.sin_psi * sin_varphi / SQR(sin_theta);
    Real dphi_dvarphi = sin_vartheta / SQR(sin_theta)
        * (pgen.cos_psi * sin_vartheta + pgen.sin_psi * cos_vartheta * cos_varphi);
    *pu2 = dtheta_dvartheta * u2_tilt + dtheta_dvarphi * u3_tilt;
    *pu3 = dphi_dvartheta * u2_tilt + dphi_dvarphi * u3_tilt;
  } else {
    *pu2 = u2_tilt;
    *pu3 = u3_tilt;
  }
  if (sin_theta < 0.0) {
    *pu2 *= -1.0;
    *pu3 *= -1.0;
  }
  return;
}

//----------------------------------------------------------------------------------------
// Function for computing 4-velocity components at a given position inside untilted disk
// Inputs:
//   r: Boyer-Lindquist r
//   sin_theta: sine of Boyer-Lindquist theta
// Outputs:
//   pu0: u^t set (Boyer-Lindquist coordinates)
//   pu3: u^\phi set (Boyer-Lindquist coordinates)
// Notes:
//   The formula for u^3 as a function of u_{(\phi)} is tedious to derive, but this
//       matches the formula used in Harm (init.c).

KOKKOS_INLINE_FUNCTION
static void CalculateVelocityInTorus(struct torus_pgen pgen,
                                    Real r, Real sin_theta, Real *pu0, Real *pu3) {
  // Compute BL metric components
  Real sin_sq_theta = SQR(sin_theta);
  Real cos_sq_theta = 1.0 - sin_sq_theta;
  Real delta = SQR(r) - 2.0*r + SQR(pgen.spin);              // \Delta
  Real sigma = SQR(r) + SQR(pgen.spin)*cos_sq_theta;         // \Sigma
  Real aa = SQR(SQR(r)+SQR(pgen.spin)) - delta*SQR(pgen.spin)*sin_sq_theta;  // A
  Real g_00 = -(1.0 - 2.0*r/sigma); // g_tt
  Real g_03 = -2.0*pgen.spin*r/sigma * sin_sq_theta; // g_tp
  Real g_33 = (sigma + (1.0 + 2.0*r/sigma) *
              SQR(pgen.spin) * sin_sq_theta) * sin_sq_theta; // g_pp
  Real g00 = -aa/(delta*sigma); // g^tt
  Real g03 = -2.0*pgen.spin*r/(delta*sigma); // g^tp

  Real u0 = 0.0, u3 = 0.0;
  // Compute non-zero components of 4-velocity
  if (pgen.fm_torus) {
    Real exp_2nu = sigma * delta / aa;                 // \exp(2\nu) (FM 3.5)
    Real exp_2psi = aa / sigma * sin_sq_theta;         // \exp(2\psi) (FM 3.5)
    Real exp_neg2chi = exp_2nu / exp_2psi;             // \exp(-2\chi) (cf. FM 2.15)
    Real u_phi_proj_a = 1.0 + 4.0*SQR(pgen.l_peak)*exp_neg2chi;
    Real u_phi_proj_b = -1.0 + sqrt(u_phi_proj_a);
    Real u_phi_proj = sqrt(0.5 * u_phi_proj_b);        // (FM 3.3)
    u_phi_proj *= (pgen.prograde) ? 1.0 : -1.0;
    Real u3_a = (1.0+SQR(u_phi_proj)) / (aa*sigma*delta);
    Real u3_b = 2.0*pgen.spin*r * sqrt(u3_a);
    Real u3_c = sqrt(sigma/aa) / sin_theta;
    u3 = u3_b + u3_c * u_phi_proj;
    Real u0_a = (SQR(g_03) - g_00*g_33) * SQR(u3);
    Real u0_b = sqrt(u0_a - g_00);
    u0 = -1.0/g_00 * (g_03*u3 + u0_b);
  } else { // Chakrabarti torus
    Real l = CalculateL(pgen, r, sin_theta);
    Real u_0 = CalculateCovariantUT(pgen, r, sin_theta, l); // u_t
    Real omega = -(g_03 + l*g_00)/(g_33 + l*g_03);
    u0 = (g00 - l*g03) * u_0; // u^t
    u3 = omega * u0; // u^p
  }
  *pu0 = u0;
  *pu3 = u3;
  return;
}

//----------------------------------------------------------------------------------------
// Function for transforming 4-vector from Boyer-Lindquist to desired coordinates
// Inputs:
//   a0_bl,a1_bl,a2_bl,a3_bl: upper 4-vector components in Boyer-Lindquist coordinates
//   x1,x2,x3: Cartesian Kerr-Schild coordinates of point
// Outputs:
//   pa0,pa1,pa2,pa3: pointers to upper 4-vector components in desired coordinates
// Notes:
//   Schwarzschild coordinates match Boyer-Lindquist when a = 0

KOKKOS_INLINE_FUNCTION
static void TransformVector(struct torus_pgen pgen,
                            Real a0_bl, Real a1_bl, Real a2_bl, Real a3_bl,
                            Real x1, Real x2, Real x3,
                            Real *pa0, Real *pa1, Real *pa2, Real *pa3) {
  Real rad = sqrt( SQR(x1) + SQR(x2) + SQR(x3) );
  Real r = fmax((sqrt( SQR(rad) - SQR(pgen.spin) + sqrt(SQR(SQR(rad)-SQR(pgen.spin))
                      + 4.0*SQR(pgen.spin)*SQR(x3)) ) / sqrt(2.0)), 1.0);
  Real delta = SQR(r) - 2.0*r + SQR(pgen.spin);
  *pa0 = a0_bl + 2.0*r/delta * a1_bl;
  *pa1 = a1_bl * ( (r*x1+pgen.spin*x2)/(SQR(r) + SQR(pgen.spin)) - x2*pgen.spin/delta) +
         a2_bl * x1*x3/r * sqrt((SQR(r) + SQR(pgen.spin))/(SQR(x1) + SQR(x2))) -
         a3_bl * x2;
  *pa2 = a1_bl * ( (r*x2-pgen.spin*x1)/(SQR(r) + SQR(pgen.spin)) + x1*pgen.spin/delta) +
         a2_bl * x2*x3/r * sqrt((SQR(r) + SQR(pgen.spin))/(SQR(x1) + SQR(x2))) +
         a3_bl * x1;
  *pa3 = a1_bl * x3/r -
         a2_bl * r * sqrt((SQR(x1) + SQR(x2))/(SQR(r) + SQR(pgen.spin)));
  return;
}

//----------------------------------------------------------------------------------------
// Function for calculating vector potential in Spherical KS given CKS coordinates
// Inputs:
//   r,theta,phi spherical Boyer-Lindquist coordinates of point
// Outputs:
//   patheta,paphi: pointers to lower theta, phi components in desired coordinates

KOKKOS_INLINE_FUNCTION
static void CalculateVectorPotentialInTiltedTorus(struct torus_pgen pgen,
                                                  Real r, Real theta, Real phi,
                                                  Real *patheta, Real *paphi) {
  // Find vector potential components, accounting for tilt
  Real atheta = 0.0, aphi = 0.0;

  Real sin_theta = sin(theta);
  Real cos_theta = cos(theta);
  Real sin_phi = sin(phi);
  Real cos_phi = cos(phi);
  Real sin_vartheta;

  if (pgen.psi != 0.0) {
    Real x = sin_theta * cos_phi;
    Real y = sin_theta * sin_phi;
    Real z = cos_theta;
    Real varx = pgen.cos_psi * x - pgen.sin_psi * z;
    Real vary = y;
    sin_vartheta = sqrt(SQR(varx) + SQR(vary));
  } else {
    sin_vartheta = fabs(sin(theta));
  }

  if (pgen.is_vertical_field) {
    // Determine if we are in the torus
    Real rho;
    bool in_torus = false;
    Real log_h = LogHAux(pgen, r, sin_vartheta) - pgen.log_HAux_edge;  // (FM 3.6)
    if (log_h >= 0.0) {
      in_torus = true;
      if (pgen.use_tabulated_eos) {
        rho = GetRhoFromW(pgen, log_h);
      } else {
        Real gm1 = pgen.gamma_adi - 1.0;
        Real ptot_over_rho = gm1/pgen.gamma_adi * (exp(log_h) - 1.0);
        rho = pow(ptot_over_rho, 1.0/gm1) / pgen.rho_peak;
      }
    }

    // more-or-less vertical geometry but falling to zero on edges
    Real cyl_radius = r * sin_vartheta;
    Real rcyl_in = pgen.r_edge;
    Real rcyl_falloff = pgen.potential_falloff;

    Real aphi_tilt = pow(cyl_radius/rcyl_in, pgen.potential_r_pow);
    if (pgen.potential_falloff != 0) {
      aphi_tilt *= exp(-cyl_radius/rcyl_falloff);
    }

    Real aphi_offset = exp(-rcyl_in/rcyl_falloff);
    if (cyl_radius < rcyl_in) {
      aphi_tilt = 0.0;
    } else {
      aphi_tilt -= aphi_offset;
    }

    if (pgen.potential_rho_pow != 0) {
      if (in_torus) {
        aphi_tilt *= pow(rho/pgen.rho_max, pgen.potential_rho_pow);
      } else {
        aphi_tilt = 0.0;
      }
    }

    if (pgen.psi != 0.0) {
      Real dvarphi_dtheta = -pgen.sin_psi * sin_phi / SQR(sin_vartheta);
      Real dvarphi_dphi = sin_theta / SQR(sin_vartheta)
          * (pgen.cos_psi * sin_theta - pgen.sin_psi * cos_theta * cos_phi);
      atheta = dvarphi_dtheta * aphi_tilt;
      aphi = dvarphi_dphi * aphi_tilt;
    } else {
      atheta = 0.0;
      aphi = aphi_tilt;
    }

  } else {
    if (r >= pgen.r_edge) {
      // Determine if we are in the torus
      Real rho;
      bool in_torus = false;
      Real log_h = LogHAux(pgen, r, sin_vartheta) - pgen.log_HAux_edge;  // (FM 3.6)
      if (log_h >= 0.0) {
        in_torus = true;
        if (pgen.use_tabulated_eos) {
          rho = GetRhoFromW(pgen, log_h);
        } else {
          Real gm1 = pgen.gamma_adi - 1.0;
          Real ptot_over_rho = gm1/pgen.gamma_adi * (exp(log_h) - 1.0);
          rho = pow(ptot_over_rho, 1.0/gm1) / pgen.rho_peak;
        }
      }

      Real aphi_tilt = 0.0;
      if (in_torus) {
        Real scaling_param = pow((r/pgen.r_edge)*sin_vartheta, pgen.potential_r_pow);
        if (pgen.potential_falloff != 0) {
          scaling_param *= exp(-r/pgen.potential_falloff);
        }
        aphi_tilt = pow(rho/pgen.rho_max, pgen.potential_rho_pow)*scaling_param;
        aphi_tilt -= pgen.potential_cutoff;
        aphi_tilt = fmax(aphi_tilt, 0.0);
        if (pgen.psi != 0.0) {
          Real dvarphi_dtheta = -pgen.sin_psi * sin_phi / SQR(sin_vartheta);
          Real dvarphi_dphi = sin_theta / SQR(sin_vartheta)
              * (pgen.cos_psi * sin_theta - pgen.sin_psi * cos_theta * cos_phi);
          atheta = dvarphi_dtheta * aphi_tilt;
          aphi = dvarphi_dphi * aphi_tilt;
        } else {
          atheta = 0.0;
          aphi = aphi_tilt;
        }
      }
    }
  }

  *patheta = atheta;
  *paphi = aphi;

  return;
}
//----------------------------------------------------------------------------------------
// Function to compute 1-component of vector potential.  First computes phi-componenent
// in spherical KS coordinates, then transforms to Cartesian KS

KOKKOS_INLINE_FUNCTION
Real A1(struct torus_pgen pgen, Real x1, Real x2, Real x3) {
  // BL coordinates
  Real r, theta, phi;
  GetBoyerLindquistCoordinates(pgen, x1, x2, x3, &r, &theta, &phi);

  // calculate vector potential in spherical KS
  Real atheta, aphi;
  CalculateVectorPotentialInTiltedTorus(pgen, r, theta, phi, &atheta, &aphi);

  Real big_r = sqrt( SQR(x1) + SQR(x2) + SQR(x3) );
  Real sqrt_term =  2.0*SQR(r) - SQR(big_r) + SQR(pgen.spin);
  Real isin_term = sqrt((SQR(pgen.spin)+SQR(r))/fmax(SQR(x1)+SQR(x2),1.0e-12));

  return atheta*(x1*x3*isin_term/(r*sqrt_term)) +
         aphi*(-x2/(SQR(x1)+SQR(x2))+pgen.spin*x1*r/((SQR(pgen.spin)+SQR(r))*sqrt_term));
}

//----------------------------------------------------------------------------------------
// Function to compute 2-component of vector potential. See comments for A1.

KOKKOS_INLINE_FUNCTION
Real A2(struct torus_pgen pgen, Real x1, Real x2, Real x3) {
  // BL coordinates
  Real r, theta, phi;
  GetBoyerLindquistCoordinates(pgen, x1, x2, x3, &r, &theta, &phi);

  // calculate vector potential in spherical KS
  Real atheta, aphi;
  CalculateVectorPotentialInTiltedTorus(pgen, r, theta, phi, &atheta, &aphi);

  Real big_r = sqrt( SQR(x1) + SQR(x2) + SQR(x3) );
  Real sqrt_term =  2.0*SQR(r) - SQR(big_r) + SQR(pgen.spin);
  Real isin_term = sqrt((SQR(pgen.spin)+SQR(r))/fmax(SQR(x1)+SQR(x2),1.0e-12));

  return atheta*(x2*x3*isin_term/(r*sqrt_term)) +
         aphi*(x1/(SQR(x1)+SQR(x2))+pgen.spin*x2*r/((SQR(pgen.spin)+SQR(r))*sqrt_term));
}

//----------------------------------------------------------------------------------------
// Function to compute 3-component of vector potential. See comments for A1.

KOKKOS_INLINE_FUNCTION
Real A3(struct torus_pgen pgen, Real x1, Real x2, Real x3) {
  // BL coordinates
  Real r, theta, phi;
  GetBoyerLindquistCoordinates(pgen, x1, x2, x3, &r, &theta, &phi);

  // calculate vector potential in spherical KS
  Real atheta, aphi;
  CalculateVectorPotentialInTiltedTorus(pgen, r, theta, phi, &atheta, &aphi);

  Real big_r = sqrt( SQR(x1) + SQR(x2) + SQR(x3) );
  Real sqrt_term =  2.0*SQR(r) - SQR(big_r) + SQR(pgen.spin);
  Real isin_term = sqrt((SQR(pgen.spin)+SQR(r))/fmax(SQR(x1)+SQR(x2),1.0e-12));

  return atheta*(((1.0+SQR(pgen.spin/r))*SQR(x3)-sqrt_term)*isin_term/(r*sqrt_term)) +
         aphi*(pgen.spin*x3/(r*sqrt_term));
}

KOKKOS_INLINE_FUNCTION
Real GetPressureFromRho(struct torus_pgen torus, Real rho) {
  Real lrho = log(rho);
  if (lrho < torus.eos_log_rho_min) {
    return 0.0;
  }
  int lb = static_cast<int>((lrho - torus.eos_log_rho_min) / torus.delta_log_rho);
  // Clamp to valid range to avoid out-of-bounds access
  if (lb >= torus.npoints - 1) {
    lb = torus.npoints - 2;
  }
  int ub = lb + 1;
  return exp(Interpolate(lrho, torus.lrho(lb), torus.lrho(ub),
                          torus.lp(lb), torus.lp(ub)));
}

KOKKOS_INLINE_FUNCTION
Real GetWFromRho(struct torus_pgen torus, Real rho) {
  Real lrho = log(rho);
  if (lrho < torus.eos_log_rho_min) {
    return 0.0;
  }
  int lb = static_cast<int>((lrho - torus.eos_log_rho_min) / torus.delta_log_rho);
  // Clamp to valid range to avoid out-of-bounds access
  if (lb >= torus.npoints - 1) {
    lb = torus.npoints - 2;
  }
  int ub = lb + 1;
  return Interpolate(lrho, torus.lrho(lb), torus.lrho(ub),
                          torus.W(lb), torus.W(ub));
}

KOKKOS_INLINE_FUNCTION
Real GetTemperatureFromRho(struct torus_pgen torus, Real rho) {
  Real lrho = log(rho);
  if (lrho < torus.eos_log_rho_min) {
    return 0.0;
  }
  int lb = static_cast<int>((lrho - torus.eos_log_rho_min) / torus.delta_log_rho);
  // Clamp to valid range to avoid out-of-bounds access
  if (lb >= torus.npoints - 1) {
    lb = torus.npoints - 2;
  }
  int ub = lb + 1;
  return exp(Interpolate(lrho, torus.lrho(lb), torus.lrho(ub),
                          torus.lt(lb), torus.lt(ub)));
}

//----------------------------------------------------------------------------------------
// Function to compute Ye(rho) from analytic prescription
// Ye = Ye_0_param - Ye_bar * arctan(rho_cgs / rho_0_Ye)
// With problem/Ye_beta_eq, Ye(rho) is instead interpolated (linear in ln rho) in ye_node,
// the beta-equilibrium Ye that ConstructTorus finds on the table density nodes.
KOKKOS_INLINE_FUNCTION
Real GetYe(struct torus_pgen pgen, Real rho) {
  if (pgen.ye_beta_eq && pgen.use_tabulated_eos) {
    Real lrho = log(rho);
    if (lrho <= pgen.eos_log_rho_min) {
      return pgen.ye_node(0);
    }
    int lb = static_cast<int>((lrho - pgen.eos_log_rho_min) / pgen.delta_log_rho);
    if (lb >= pgen.npoints - 1) {
      return pgen.ye_node(pgen.npoints - 1);
    }
    return Interpolate(lrho, pgen.lrho(lb), pgen.lrho(lb + 1),
                       pgen.ye_node(lb), pgen.ye_node(lb + 1));
  }
  Real rho_cgs = rho * pgen.rho_code_to_cgs;
  return pgen.Ye_0_param - pgen.Ye_bar * atan(rho_cgs / pgen.rho_0_Ye);
}

//----------------------------------------------------------------------------------------
// Function to compute s(rho) from analytic prescription
// s = s_0_param - s_bar * arctan(rho_cgs / rho_0_s) for rho_cgs <= rho_star
// s = s_transition - s_bar * log(rho_cgs / rho_star) / var for rho_cgs > rho_star
KOKKOS_INLINE_FUNCTION
Real GetEntropy(struct torus_pgen pgen, Real rho) {
  Real rho_cgs = rho * pgen.rho_code_to_cgs;

  Real s_1 = pgen.s_0_param - pgen.s_bar * atan(rho_cgs / pgen.rho_0_s);
  if (rho_cgs <= pgen.rho_star) {
    return s_1;
  } else {
    Real var = pgen.rho_0_s / pgen.rho_star + pgen.rho_star / pgen.rho_0_s;
    Real s_transition = pgen.s_0_param - pgen.s_bar * atan(pgen.rho_star / pgen.rho_0_s);
    Real s_2 = s_transition - pgen.s_bar * log(rho_cgs / pgen.rho_star) / var;
    return s_2;
  }
}

KOKKOS_INLINE_FUNCTION
Real GetRhoFromW(struct torus_pgen torus, Real RHS) {
  Real target = RHS + torus.W_edge;
  if (target <= torus.W(0)) {
    return exp(torus.lrho(0));
  }
  if (target >= torus.W(torus.npoints - 1)) {
    return exp(torus.lrho(torus.npoints - 1));
  }

  int ilo = 0;
  int ihi = torus.npoints - 1;
  while (ihi - ilo > 1) {
    int imid = ilo + (ihi - ilo)/2;
    if (torus.W(imid) <= target) {
      ilo = imid;
    } else {
      ihi = imid;
    }
  }

  Real lrho = Interpolate(target, torus.W(ilo), torus.W(ihi),
                          torus.lrho(ilo), torus.lrho(ihi));
  return exp(lrho);
}

// Construct a Torus object by evaluating the EOS on a grid of points in log(rho) space.  This is used for interpolation when setting the initial conditions in the torus.
template<class TorusEOS>
static void ConstructTorus(torus_pgen& torus, TorusEOS& eos) {

  if constexpr (std::is_same<TorusEOS, TabulatedEOS>::value) {
    torus.use_tabulated_eos = true;
    torus.npoints = eos.template GetNpoints<LocationTag::Host>();

    // Use local DualArrays for host-side construction; only d_views stored in struct
    // to keep the struct lightweight for device kernel captures (important for SYCL).
    DualArray1D<Real> lrho_dual("lrho", torus.npoints);
    DualArray1D<Real> lt_dual("lt", torus.npoints);
    DualArray1D<Real> le_dual("le", torus.npoints);
    DualArray1D<Real> lp_dual("lp", torus.npoints);
    DualArray1D<Real> lye_dual("lye", torus.npoints);
    DualArray1D<Real> ls_dual("ls", torus.npoints);

    auto &lrho = lrho_dual.h_view;
    auto &lt = lt_dual.h_view;
    auto &le = le_dual.h_view;
    auto &lp = lp_dual.h_view;
    auto &lye = lye_dual.h_view;
    auto &ls = ls_dual.h_view;

    Real log_rho_min = log(eos.template GetMinRho<LocationTag::Host>());
    Real delta_log_rho = eos.template GetDeltaLogRho<LocationTag::Host>();
    torus.eos_log_rho_min = log_rho_min;
    torus.delta_log_rho = delta_log_rho;
    auto torus_in = torus;
    Kokkos::parallel_for("construct_torus_eos",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, torus.npoints),
      [=, &eos](const int i) {
        lrho(i) = log_rho_min + i * delta_log_rho;
        Real rho_ = exp(lrho(i));
        Real s_val = GetEntropy(torus_in, rho_);
        Real Ye_val;
        if (torus_in.ye_beta_eq) {
          // Neutrinoless beta equilibrium: mu_nue = mu_le = 0, with T re-solved from
          // s(rho) at every trial Ye.  mu_nue rises with Ye, so bisect on the table's Ye
          // range, and clamp where the root lies outside it.
          auto mu_le = [&](Real y) {
            Real T_y = eos.template GetTemperatureFromS<LocationTag::Host>(log(s_val), rho_, y);
            return eos.template GetMuLeOverMn<LocationTag::Host>(rho_, T_y, y);
          };
          Real ylo = eos.template GetMinYq<LocationTag::Host>();
          Real yhi = eos.template GetMaxYq<LocationTag::Host>();
          if (mu_le(ylo) >= 0.0) {
            Ye_val = ylo;
          } else if (mu_le(yhi) <= 0.0) {
            Ye_val = yhi;
          } else {
            for (int it = 0; it < 50; ++it) {
              Real ym = 0.5*(ylo + yhi);
              if (mu_le(ym) < 0.0) {
                ylo = ym;
              } else {
                yhi = ym;
              }
            }
            Ye_val = 0.5*(ylo + yhi);
          }
        } else {
          Ye_val = GetYe(torus_in, rho_);
        }
        lye(i) = Ye_val;
        ls(i) = log(s_val);
        lt(i) = log(eos.template GetTemperatureFromS<LocationTag::Host>(
                    log(s_val), rho_, Ye_val));
        le(i) = log(eos.template GetEnergyDensity<LocationTag::Host>(
                    rho_, exp(lt(i)), Ye_val));
        lp(i) = log(eos.template GetPressure<LocationTag::Host>(
                    rho_, exp(lt(i)), Ye_val));
      });
    Kokkos::DefaultHostExecutionSpace().fence();

    DualArray1D<Real> W_dual("W", torus.npoints);
    auto &W = W_dual.h_view;

    // Using trapezoidal rule for cumulative integration
    W(0) = 0.0;
    for (int i = 1; i < torus.npoints; i++) {
      Real p_i = exp(lp(i));
      Real e_i = exp(le(i));
      Real p_im1 = exp(lp(i-1));
      Real e_im1 = exp(le(i-1));
      
      // Integrand at i and i-1
      Real f_i = (p_i / (p_i + e_i));
      Real f_im1 = (p_im1 / (p_im1 + e_im1));
      
      // Trapezoidal rule
      //Real dlnrho = lrho(i) - lrho(i-1);
      Real dlnp = lp(i) - lp(i-1);
      W(i) = W(i-1) + 0.5 * (f_i + f_im1) * dlnp;
    }

    // Ensure lh is monotonically increasing (required for GetRhoFromW)
    // At low densities where target entropy isn't achievable, lh may be wrong
    int first_valid = 0;
    for (int i = 1; i < torus.npoints; i++) {
      if (W(i) <= W(i-1)) {
        // Non-monotonic: h should increase with rho on isentropic curve
        // This indicates the entropy target wasn't achieved at index i-1 or i
        first_valid = i;
      }
    }
    if (first_valid > 0) {
      std::cout << "WARNING: W not monotonic for i < " << first_valid 
                << " (lrho < " << lrho(first_valid) << ")" << std::endl;
      std::cout << "  These points are outside the valid isentropic range" << std::endl;
      // Extrapolate W backwards to ensure monotonicity
      // Use slope from first valid region
      Real slope = (W(first_valid+1) - W(first_valid)) / 
                   (lrho(first_valid+1) - lrho(first_valid));
      for (int i = first_valid - 1; i >= 0; i--) {
        W(i) = W(i+1) - slope * (lrho(i+1) - lrho(i));
        // Also extrapolate lp for consistency
        Real slope_p = (lp(first_valid+1) - lp(first_valid)) / 
                       (lrho(first_valid+1) - lrho(first_valid));
        lp(i) = lp(i+1) - slope_p * (lrho(i+1) - lrho(i));
      }
    }

    // Output torus arrays to file
    std::ofstream torus_file("torus_arrays.dat");
    torus_file << "# i  lrho  lt  W  lp  Ye  ls  le" << std::endl;
    torus_file << std::setprecision(15) << std::scientific;
    for (int i = 0; i < torus.npoints; i++) {
      torus_file << i << " " << lrho(i) << " " << lt(i) << " " 
                 << W(i) << " " << lp(i) << " " << lye(i) << " "
                 << ls(i) << " " << le(i) << std::endl;
    }
    torus_file.close();

    // Compute derived torus quantities while host views are still in scope
    Real gm1 = torus.gamma_adi - 1.0;

    torus.log_HAux_edge = LogHAux(torus, torus.r_edge, 1.0);

    // find "outer edge" of torus (first place log_h > 0)
    Real ra = torus.r_peak;
    Real rb = 2. * ra;
    Real log_h_trial = LogHAux(torus, rb, 1.) - torus.log_HAux_edge;
    for (int iter=0; iter<10000; ++iter) {
      if (log_h_trial <= 0) {
        break;
      }
      rb *= 2.;
      log_h_trial = LogHAux(torus, rb, 1.) - torus.log_HAux_edge;
    }
    for (int iter=0; iter<10000; ++iter) {
      if (fabs(ra - rb) < 1.e-3) {
        break;
      }
      Real r_trial = (ra + rb) / 2.;
      if (LogHAux(torus, r_trial, 1.) > torus.log_HAux_edge) {
        ra = r_trial;
      } else {
        rb = r_trial;
      }
    }
    torus.r_outer_edge = ra;

    // Compute W_edge using host views
    {
      Real rho_edge = torus.rho_min * pow(torus.r_outer_edge, torus.rho_pow);
      Real lrho_edge = log(rho_edge);
      if (lrho_edge < torus.eos_log_rho_min) {
        torus.W_edge = 0.0;
      } else {
        int lb = static_cast<int>((lrho_edge - torus.eos_log_rho_min)
                                  / torus.delta_log_rho);
        if (lb >= torus.npoints - 1) lb = torus.npoints - 2;
        int ub = lb + 1;
        torus.W_edge = Interpolate(lrho_edge, lrho(lb), lrho(ub), W(lb), W(ub));
      }
    }

    torus.log_h_peak = LogHAux(torus, torus.r_peak, 1.0) - torus.log_HAux_edge;
    torus.ptot_over_rho_peak = gm1/torus.gamma_adi * (exp(torus.log_h_peak)-1.0);
    torus.rho_peak = pow(torus.ptot_over_rho_peak, 1.0/gm1) / torus.rho_max;

    // Sync local DualArrays to device and store d_views in struct
    lrho_dual.template modify<HostMemSpace>();
    lt_dual.template modify<HostMemSpace>();
    le_dual.template modify<HostMemSpace>();
    lp_dual.template modify<HostMemSpace>();
    W_dual.template modify<HostMemSpace>();
    lye_dual.template modify<HostMemSpace>();
    lrho_dual.template sync<DevExeSpace>();
    lt_dual.template sync<DevExeSpace>();
    le_dual.template sync<DevExeSpace>();
    lp_dual.template sync<DevExeSpace>();
    W_dual.template sync<DevExeSpace>();
    lye_dual.template sync<DevExeSpace>();

    // Store only lightweight device views in struct (not full DualViews)
    torus.lrho = lrho_dual.d_view;
    torus.lt = lt_dual.d_view;
    torus.le = le_dual.d_view;
    torus.lp = lp_dual.d_view;
    torus.W = W_dual.d_view;
    torus.ye_node = lye_dual.d_view;
    if (torus.ye_beta_eq && global_variable::my_rank == 0) {
      std::cout << "Torus Ye(rho): beta equilibrium (mu_nue = 0) on the table nodes; Ye = "
                << lye(torus.npoints - 1) << " at the densest node, ";
      for (Real rc : {1e11, 1e10, 1e9, 1e8}) {
        int k = static_cast<int>((log(rc/torus.rho_code_to_cgs) - log_rho_min)/delta_log_rho);
        if (k >= 0 && k < torus.npoints) {
          std::cout << lye(k) << " at " << rc << " g/cc, ";
        }
      }
      std::cout << std::endl;
    }
  }
}

KOKKOS_INLINE_FUNCTION
static Real Interpolate(Real x, const Real x1, const Real x2,
                        const Real y1, const Real y2) {
  return ((y2 - y1)*x + (y1*x2 - y2*x1))/(x2 - x1);
}

//----------------------------------------------------------------------------------------
//! \fn NoInflowTorus
//  \brief Sets boundary condition on surfaces of computational domain
// FIXME: Boundaries need to be adjusted for DynGRMHD

void NoInflowTorus(Mesh *pm) {
  auto &indcs = pm->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;
  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;

  // Select either Hydro or MHD
  DvceArray5D<Real> u0_, w0_;
  if (pm->pmb_pack->phydro != nullptr) {
    u0_ = pm->pmb_pack->phydro->u0;
    w0_ = pm->pmb_pack->phydro->w0;
  } else if (pm->pmb_pack->pmhd != nullptr) {
    u0_ = pm->pmb_pack->pmhd->u0;
    w0_ = pm->pmb_pack->pmhd->w0;
  }
  int nmb = pm->pmb_pack->nmb_thispack;
  int nvar = u0_.extent_int(1);

  // DynGRMHD recovers primitives in the boundary strips before calling the user BCs and
  // rebuilds the conserved variables after (dyn_grmhd.cpp), so here only w0 is set. Its
  // (M)HD EOS object is a no-op that aborts if called.
  const bool use_dyngr = (pm->pmb_pack->pdyngr != nullptr);

  // Determine if radiation is enabled
  const bool is_radiation_enabled = (pm->pmb_pack->prad != nullptr);
  DvceArray5D<Real> i0_; int nrad1; int nang;
  DualArray2D<Real> nh_c_;
  DvceArray5D<Real> t1d1, t2d2, t3d3;
  if (is_radiation_enabled) {
    i0_ = pm->pmb_pack->prad->i0;
    nang = pm->pmb_pack->prad->prgeo->nangles;
    nrad1 = (pm->pmb_pack->prad->nspecies*
             pm->pmb_pack->prad->nfreq*nang) - 1;
    nh_c_ = pm->pmb_pack->prad->nh_c;
    t1d1 = pm->pmb_pack->prad->tet_d1_x1f;
    t2d2 = pm->pmb_pack->prad->tet_d2_x2f;
    t3d3 = pm->pmb_pack->prad->tet_d3_x3f;
  }

  // X1-Boundary
  // Set X1-BCs on b0 if Meshblock face is at the edge of computational domain
  if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    par_for("noinflow_field_x1", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int k, int j) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          b0.x1f(m,k,j,is-i-1) = b0.x1f(m,k,j,is);
          b0.x2f(m,k,j,is-i-1) = b0.x2f(m,k,j,is);
          if (j == n2-1) {b0.x2f(m,k,j+1,is-i-1) = b0.x2f(m,k,j+1,is);}
          b0.x3f(m,k,j,is-i-1) = b0.x3f(m,k,j,is);
          if (k == n3-1) {b0.x3f(m,k+1,j,is-i-1) = b0.x3f(m,k+1,j,is);}
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          b0.x1f(m,k,j,ie+i+2) = b0.x1f(m,k,j,ie+1);
          b0.x2f(m,k,j,ie+i+1) = b0.x2f(m,k,j,ie);
          if (j == n2-1) {b0.x2f(m,k,j+1,ie+i+1) = b0.x2f(m,k,j+1,ie);}
          b0.x3f(m,k,j,ie+i+1) = b0.x3f(m,k,j,ie);
          if (k == n3-1) {b0.x3f(m,k+1,j,ie+i+1) = b0.x3f(m,k+1,j,ie);}
        }
      }
    });
  }
  // ConsToPrim over all X1 ghost zones *and* at the innermost/outermost X1-active zones
  // of Meshblocks, even if Meshblock face is not at the edge of computational domain
  if (use_dyngr) {
    // primitives already recovered by DynGRMHD
  } else if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,is-ng,is,0,(n2-1),0,(n3-1));
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,ie,ie+ng,0,(n2-1),0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,is-ng,is,0,(n2-1),0,(n3-1));
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,ie,ie+ng,0,(n2-1),0,(n3-1));
  }
  // Set X1-BCs on w0 if Meshblock face is at the edge of computational domain
  par_for("noinflow_hydro_x1", DevExeSpace(),0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n2-1),
  KOKKOS_LAMBDA(int m, int n, int k, int j) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
      for (int i=0; i<ng; ++i) {
        if (n==(IVX)) {
          w0_(m,n,k,j,is-i-1) = fmin(0.0,w0_(m,n,k,j,is));
        } else {
          w0_(m,n,k,j,is-i-1) = w0_(m,n,k,j,is);
        }
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
      for (int i=0; i<ng; ++i) {
        if (n==(IVX)) {
          w0_(m,n,k,j,ie+i+1) = fmax(0.0,w0_(m,n,k,j,ie));
        } else {
          w0_(m,n,k,j,ie+i+1) = w0_(m,n,k,j,ie);
        }
      }
    }
  });
  if (is_radiation_enabled) {
    // Set X1-BCs on i0 if Meshblock face is at the edge of computational domain
    par_for("noinflow_rad_x1", DevExeSpace(),0,(nmb-1),0,nrad1,0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int n, int k, int j) {
      // Vacuum for rays entering the domain (n^1 at the boundary face, as used for
      // upwinding in radiation_fluxes.cpp), outflow for rays leaving it
      int iang = n % nang;
      if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
        Real n1 = 0.0;
        for (int a=0; a<4; ++a) { n1 += t1d1(m,a,k,j,is)*nh_c_.d_view(iang,a); }
        for (int i=0; i<ng; ++i) {
          i0_(m,n,k,j,is-i-1) = (n1 > 0.0) ? 0.0 : i0_(m,n,k,j,is);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        Real n1 = 0.0;
        for (int a=0; a<4; ++a) { n1 += t1d1(m,a,k,j,ie+1)*nh_c_.d_view(iang,a); }
        for (int i=0; i<ng; ++i) {
          i0_(m,n,k,j,ie+i+1) = (n1 < 0.0) ? 0.0 : i0_(m,n,k,j,ie);
        }
      }
    });
  }
  // PrimToCons on X1 ghost zones
  if (use_dyngr) {
    // conserved variables rebuilt by DynGRMHD
  } else if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,is-ng,is-1,0,(n2-1),0,(n3-1));
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,ie+1,ie+ng,0,(n2-1),0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &bcc0_ = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,is-ng,is-1,0,(n2-1),0,(n3-1));
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,ie+1,ie+ng,0,(n2-1),0,(n3-1));
  }

  // X2-Boundary
  // Set X2-BCs on b0 if Meshblock face is at the edge of computational domain
  if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    par_for("noinflow_field_x2", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int k, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          b0.x1f(m,k,js-j-1,i) = b0.x1f(m,k,js,i);
          if (i == n1-1) {b0.x1f(m,k,js-j-1,i+1) = b0.x1f(m,k,js,i+1);}
          b0.x2f(m,k,js-j-1,i) = b0.x2f(m,k,js,i);
          b0.x3f(m,k,js-j-1,i) = b0.x3f(m,k,js,i);
          if (k == n3-1) {b0.x3f(m,k+1,js-j-1,i) = b0.x3f(m,k+1,js,i);}
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          b0.x1f(m,k,je+j+1,i) = b0.x1f(m,k,je,i);
          if (i == n1-1) {b0.x1f(m,k,je+j+1,i+1) = b0.x1f(m,k,je,i+1);}
          b0.x2f(m,k,je+j+2,i) = b0.x2f(m,k,je+1,i);
          b0.x3f(m,k,je+j+1,i) = b0.x3f(m,k,je,i);
          if (k == n3-1) {b0.x3f(m,k+1,je+j+1,i) = b0.x3f(m,k+1,je,i);}
        }
      }
    });
  }
  // ConsToPrim over all X2 ghost zones *and* at the innermost/outermost X2-active zones
  // of Meshblocks, even if Meshblock face is not at the edge of computational domain
  if (use_dyngr) {
    // primitives already recovered by DynGRMHD
  } else if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),js-ng,js,0,(n3-1));
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),je,je+ng,0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),js-ng,js,0,(n3-1));
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),je,je+ng,0,(n3-1));
  }
  // Set X2-BCs on w0 if Meshblock face is at the edge of computational domain
  par_for("noinflow_hydro_x2", DevExeSpace(),0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int n, int k, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
      for (int j=0; j<ng; ++j) {
        if (n==(IVY)) {
          w0_(m,n,k,js-j-1,i) = fmin(0.0,w0_(m,n,k,js,i));
        } else {
          w0_(m,n,k,js-j-1,i) = w0_(m,n,k,js,i);
        }
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
      for (int j=0; j<ng; ++j) {
        if (n==(IVY)) {
          w0_(m,n,k,je+j+1,i) = fmax(0.0,w0_(m,n,k,je,i));
        } else {
          w0_(m,n,k,je+j+1,i) = w0_(m,n,k,je,i);
        }
      }
    }
  });
  if (is_radiation_enabled) {
    // Set X2-BCs on i0 if Meshblock face is at the edge of computational domain
    par_for("noinflow_rad_x2", DevExeSpace(),0,(nmb-1),0,nrad1,0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int k, int i) {
      int iang = n % nang;  // vacuum for incoming rays, outflow for outgoing ones
      if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
        Real n2 = 0.0;
        for (int a=0; a<4; ++a) { n2 += t2d2(m,a,k,js,i)*nh_c_.d_view(iang,a); }
        for (int j=0; j<ng; ++j) {
          i0_(m,n,k,js-j-1,i) = (n2 > 0.0) ? 0.0 : i0_(m,n,k,js,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
        Real n2 = 0.0;
        for (int a=0; a<4; ++a) { n2 += t2d2(m,a,k,je+1,i)*nh_c_.d_view(iang,a); }
        for (int j=0; j<ng; ++j) {
          i0_(m,n,k,je+j+1,i) = (n2 < 0.0) ? 0.0 : i0_(m,n,k,je,i);
        }
      }
    });
  }
  // PrimToCons on X2 ghost zones
  if (use_dyngr) {
    // conserved variables rebuilt by DynGRMHD
  } else if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &bcc0_ = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));
  }

  // X3-Boundary
  // Set X3-BCs on b0 if Meshblock face is at the edge of computational domain
  if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    par_for("noinflow_field_x3", DevExeSpace(),0,(nmb-1),0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          b0.x1f(m,ks-k-1,j,i) = b0.x1f(m,ks,j,i);
          if (i == n1-1) {b0.x1f(m,ks-k-1,j,i+1) = b0.x1f(m,ks,j,i+1);}
          b0.x2f(m,ks-k-1,j,i) = b0.x2f(m,ks,j,i);
          if (j == n2-1) {b0.x2f(m,ks-k-1,j+1,i) = b0.x2f(m,ks,j+1,i);}
          b0.x3f(m,ks-k-1,j,i) = b0.x3f(m,ks,j,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          b0.x1f(m,ke+k+1,j,i) = b0.x1f(m,ke,j,i);
          if (i == n1-1) {b0.x1f(m,ke+k+1,j,i+1) = b0.x1f(m,ke,j,i+1);}
          b0.x2f(m,ke+k+1,j,i) = b0.x2f(m,ke,j,i);
          if (j == n2-1) {b0.x2f(m,ke+k+1,j+1,i) = b0.x2f(m,ke,j+1,i);}
          b0.x3f(m,ke+k+2,j,i) = b0.x3f(m,ke+1,j,i);
        }
      }
    });
  }
  // ConsToPrim over all X3 ghost zones *and* at the innermost/outermost X3-active zones
  // of Meshblocks, even if Meshblock face is not at the edge of computational domain
  if (use_dyngr) {
    // primitives already recovered by DynGRMHD
  } else if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  }
  // Set X3-BCs on w0 if Meshblock face is at the edge of computational domain
  par_for("noinflow_hydro_x3", DevExeSpace(),0,(nmb-1),0,(nvar-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int n, int j, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
      for (int k=0; k<ng; ++k) {
        if (n==(IVZ)) {
          w0_(m,n,ks-k-1,j,i) = fmin(0.0,w0_(m,n,ks,j,i));
        } else {
          w0_(m,n,ks-k-1,j,i) = w0_(m,n,ks,j,i);
        }
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
      for (int k=0; k<ng; ++k) {
        if (n==(IVZ)) {
          w0_(m,n,ke+k+1,j,i) = fmax(0.0,w0_(m,n,ke,j,i));
        } else {
          w0_(m,n,ke+k+1,j,i) = w0_(m,n,ke,j,i);
        }
      }
    }
  });
  if (is_radiation_enabled) {
    // Set X3-BCs on i0 if Meshblock face is at the edge of computational domain
    par_for("noinflow_rad_x3", DevExeSpace(),0,(nmb-1),0,nrad1,0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int j, int i) {
      int iang = n % nang;  // vacuum for incoming rays, outflow for outgoing ones
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        Real n3 = 0.0;
        for (int a=0; a<4; ++a) { n3 += t3d3(m,a,ks,j,i)*nh_c_.d_view(iang,a); }
        for (int k=0; k<ng; ++k) {
          i0_(m,n,ks-k-1,j,i) = (n3 > 0.0) ? 0.0 : i0_(m,n,ks,j,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        Real n3 = 0.0;
        for (int a=0; a<4; ++a) { n3 += t3d3(m,a,ke+1,j,i)*nh_c_.d_view(iang,a); }
        for (int k=0; k<ng; ++k) {
          i0_(m,n,ke+k+1,j,i) = (n3 < 0.0) ? 0.0 : i0_(m,n,ke,j,i);
        }
      }
    });
  }
  // PrimToCons on X3 ghost zones
  if (use_dyngr) {
    // conserved variables rebuilt by DynGRMHD
  } else if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &bcc0_ = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  }

  return;
}

//----------------------------------------------------------------------------------------
// Function for computing accretion fluxes through constant spherical KS radius surfaces

void TorusFluxes(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;

  // Commit a crime against humanity to get access to the EOS
  
  
  Primitive::EOS<Primitive::EOSCompOSE<Primitive::NormalLogs>, Primitive::ResetFloor>& eos =
    static_cast<
      dyngr::DynGRMHDPS<
        Primitive::EOSCompOSE<Primitive::NormalLogs>,
        Primitive::ResetFloor
      >*
    >(pmbp->pdyngr)->eos.ps.GetEOSMutable();
  

  // extract BH parameters
  bool &flat = pmbp->pcoord->coord_data.is_minkowski;
  Real &spin = pmbp->pcoord->coord_data.bh_spin;

  // set nvars, adiabatic index, primitive array w0, and field array bcc0 if is_mhd
  int nvars; Real gamma; bool is_mhd = false;
  DvceArray5D<Real> w0_, bcc0_;
  if (pmbp->phydro != nullptr) {
    nvars = pmbp->phydro->nhydro + pmbp->phydro->nscalars;
    gamma = pmbp->phydro->peos->eos_data.gamma;
    w0_ = pmbp->phydro->w0;
  } else if (pmbp->pmhd != nullptr) {
    is_mhd = true;
    nvars = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
    gamma = pmbp->pmhd->peos->eos_data.gamma;
    w0_ = pmbp->pmhd->w0;
    bcc0_ = pmbp->pmhd->bcc0;
  }

  // Calculate conversion for P to e if using DynGRMHD.
  Real to_ien = 1.0 / (gamma - 1.0);
  DynGRMHD_EOS eos_policy = DynGRMHD_EOS::eos_ideal;
  if (pmbp->pdyngr != nullptr) {
    eos_policy = pmbp->pdyngr->eos_policy;
  }

  // extract grids, number of radii, number of fluxes, and history appending index
  auto &grids = pm->pgen->spherical_grids;
  int nradii = grids.size();
  // neutrino luminosities with the multifrequency nurates radiation, or with grey M1 and
  // nurates (its four species folded into the same three columns: nue, anue, nux)
  const bool nu_hist_mf = radiation::NuHistEnabled(pmbp);
  const bool nu_hist_m1 = !nu_hist_mf && radiation::M1NuHistEnabled(pmbp);
  const bool nu_hist = nu_hist_mf || nu_hist_m1;
  const int nsp_nu = (nu_hist_mf) ? pmbp->prad->nspecies : ((nu_hist_m1) ? 3 : 0);
  const int inu = (is_mhd) ? 5 : 3;   // first neutrino column of a sphere
  const int iunb = inu + 2*nsp_nu;    // first unbound-outflow column of a sphere
  const int nflux = iunb + 2;

  // set number of and names of history variables for hydro or mhd, per sphere
  //  (1) mass accretion rate
  //  (2) energy flux
  //  (3) angular momentum flux
  //  (4) magnetic flux (iff MHD)
  //  (5) Poynting flux (iff MHD)
  //  (6) neutrino energy luminosity at infinity per species, L = -oint R^r_t sqrt(-g)
  //      dOmega (code units, c^5/G; iff multifrequency or grey M1 nurates)
  //  (7) neutrino number luminosity per species, Ndot = oint N^r sqrt(-g) dOmega, in code
  //      luminosity per MeV: Ndot[1/s] = value*(c^5/G [erg/s])/(1 MeV [erg])
  //      (iff multifrequency or grey M1 nurates; see radiation/radiation_nu_hist.cpp)
  //  (8) outward rest-mass flux of unbound matter, Bernoulli criterion -h u_t > 1
  //  (9) the same, geodesic criterion -u_t > 1
  // and once, at the end, the total rest mass M_rest = int D d^3x over the mesh.
  pdata->nhist = nradii*nflux + 1;
  if (pdata->nhist > NHISTORY_VARIABLES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "User history function specified pdata->nhist larger than"
              << " NHISTORY_VARIABLES" << std::endl;
    exit(EXIT_FAILURE);
  }
  for (int g=0; g<nradii; ++g) {
    std::stringstream stream;
    stream << std::fixed << std::setprecision(1) << grids[g]->radius;
    std::string rad_str = stream.str();
    pdata->label[nflux*g+0] = "mdot_" + rad_str;
    pdata->label[nflux*g+1] = "edot_" + rad_str;
    pdata->label[nflux*g+2] = "ldot_" + rad_str;
    if (is_mhd) {
      pdata->label[nflux*g+3] = "phi_" + rad_str;
      pdata->label[nflux*g+4] = "poynt_" + rad_str;
    }
    for (int isp=0; isp<nsp_nu; ++isp) {
      std::string tag = radiation::NuHistSpeciesTag(isp, nsp_nu);
      pdata->label[nflux*g+inu+isp] = "L" + tag + "_" + rad_str;
      pdata->label[nflux*g+inu+nsp_nu+isp] = "N" + tag + "_" + rad_str;
    }
    pdata->label[nflux*g+iunb] = "mdot_unb_" + rad_str;
    pdata->label[nflux*g+iunb+1] = "mdot_ugeo_" + rad_str;
  }
  pdata->label[nradii*nflux] = "M_rest";

  // zero all fluxes
  for (int n=0; n<pdata->nhist; ++n) {
    pdata->hdata[n] = 0.0;
  }

  // neutrino radial-flux moments, once for all spheres
  DvceArray5D<Real> nu_mom;
  if (nu_hist_mf) {
    radiation::NuFluxMoments(pmbp, nu_mom);
  } else if (nu_hist_m1) {
    // M1 number densities are in EOS units, the multifrequency N^i in code energy density
    // per MeV: n[nurates units, 1/nm^3] over the code energy-density unit [MeV/nm^3]
    auto nurates_units = Primitive::MakeNGS();
    const Real n_to_hist =
        pmbp->pdyngr->GetEOSUnitSystem().NumberDensityConversion(nurates_units) /
        pmbp->pdyngr->GetCodeUnitSystem().EnergyDensityConversion(nurates_units);
    radiation::M1NuFluxMoments(pmbp, nu_mom, n_to_hist);
  }

  // go through angles at each radii:
  DualArray2D<Real> interpolated_bcc;  // needed for MHD
  for (int g=0; g<nradii; ++g) {

    // interpolate primitives (and cell-centered magnetic fields iff mhd)
    if (is_mhd) {
      grids[g]->InterpolateToSphere(3, bcc0_);
      Kokkos::realloc(interpolated_bcc, grids[g]->nangles, 3);
      Kokkos::deep_copy(interpolated_bcc, grids[g]->interp_vals);
      interpolated_bcc.template modify<DevExeSpace>();
      interpolated_bcc.template sync<HostMemSpace>();
    }
    // The CompOSE energy needs the temperature, which DynGRMHD keeps with the primitives:
    // interpolate it first (each call overwrites interp_vals) instead of inverting p(T),
    // which fails on floor and atmosphere points.
    const bool compose_ = (pmbp->pdyngr != nullptr &&
                           eos_policy == DynGRMHD_EOS::eos_compose);
    DvceArray1D<Real> dev_T;
    if (compose_) {
      int nang = grids[g]->nangles;
      dev_T = DvceArray1D<Real>("dev_T", nang);
      grids[g]->InterpolateToSphere(1, pmbp->pdyngr->temperature);
      auto interp_t = grids[g]->interp_vals.d_view;
      Kokkos::parallel_for("TorusFluxes_T", nang, KOKKOS_LAMBDA(const int idx) {
        dev_T(idx) = interp_t(idx, 0);
      });
    }
    grids[g]->InterpolateToSphere(nvars, w0_);

    // Pre-compute internal energy on device for CompOSE EOS (table lives in device mem)
    HostArray1D<Real> host_int_ie("host_int_ie", grids[g]->nangles);
    HostArray1D<Real> host_int_p("host_int_p", grids[g]->nangles);
    if (compose_) {
      int nang = grids[g]->nangles;
      DvceArray1D<Real> dev_int_ie("dev_int_ie", nang);
      DvceArray1D<Real> dev_int_p("dev_int_p", nang);
      auto interp_d = grids[g]->interp_vals.d_view;
      Real baryon_mass = eos.GetBaryonMass();
      auto eos_local = eos;
      Kokkos::parallel_for("TorusFluxes_compose_ie", nang,
        KOKKOS_LAMBDA(const int idx) {
          Real dn = interp_d(idx, IDN);
          Real p  = interp_d(idx, IPR);
          Real Y[MAX_SPECIES] = {0.0};
          Y[0] = interp_d(idx, IYF);
          Real nb = dn / baryon_mass;
          Real t = dev_T(idx);
          // GetEnergy is the total energy density; the flux needs the internal part
          dev_int_ie(idx) = (dn > 0.0 && t > 0.0) ? eos_local.GetEnergy(nb, t, Y) - dn : 0.0;
          dev_int_p(idx) = p;
        });
      Kokkos::deep_copy(host_int_ie, dev_int_ie);
      Kokkos::deep_copy(host_int_p, dev_int_p);
    }

    // compute fluxes
    for (int n=0; n<grids[g]->nangles; ++n) {
      // extract coordinate data at this angle
      Real r = grids[g]->radius;
      Real theta = grids[g]->polar_pos.h_view(n,0);
      Real phi = grids[g]->polar_pos.h_view(n,1);
      Real x1 = grids[g]->interp_coord.h_view(n,0);
      Real x2 = grids[g]->interp_coord.h_view(n,1);
      Real x3 = grids[g]->interp_coord.h_view(n,2);
      Real glower[4][4], gupper[4][4];
      ComputeMetricAndInverse(x1,x2,x3,flat,spin,glower,gupper);

      // extract interpolated primitives
      Real &int_dn = grids[g]->interp_vals.h_view(n,IDN);
      Real &int_vx = grids[g]->interp_vals.h_view(n,IVX);
      Real &int_vy = grids[g]->interp_vals.h_view(n,IVY);
      Real &int_vz = grids[g]->interp_vals.h_view(n,IVZ);
      Real int_ie, int_p;
      if (pmbp->pdyngr != nullptr) {
        if (eos_policy == DynGRMHD_EOS::eos_compose) {
          int_ie = host_int_ie(n);
          int_p = host_int_p(n);
        } else {
          int_p = grids[g]->interp_vals.h_view(n,IPR);
          int_ie = int_p * to_ien;
        }
      } else {
        int_ie = grids[g]->interp_vals.h_view(n,IEN);
        int_p = int_ie / to_ien;
      }

      // extract interpolated field components (iff is_mhd)
      Real int_bx = 0.0, int_by = 0.0, int_bz = 0.0;
      if (is_mhd) {
        int_bx = interpolated_bcc.h_view(n,IBX);
        int_by = interpolated_bcc.h_view(n,IBY);
        int_bz = interpolated_bcc.h_view(n,IBZ);
      }

      // Compute interpolated u^\mu in CKS
      Real q = glower[1][1]*int_vx*int_vx + 2.0*glower[1][2]*int_vx*int_vy +
               2.0*glower[1][3]*int_vx*int_vz + glower[2][2]*int_vy*int_vy +
               2.0*glower[2][3]*int_vy*int_vz + glower[3][3]*int_vz*int_vz;
      Real alpha = sqrt(-1.0/gupper[0][0]);
      Real lor = sqrt(1.0 + q);
      Real u0 = lor/alpha;
      Real u1 = int_vx - alpha * lor * gupper[0][1];
      Real u2 = int_vy - alpha * lor * gupper[0][2];
      Real u3 = int_vz - alpha * lor * gupper[0][3];

      // Lower vector indices
      Real u_0 = glower[0][0]*u0 + glower[0][1]*u1 + glower[0][2]*u2 + glower[0][3]*u3;
      Real u_1 = glower[1][0]*u0 + glower[1][1]*u1 + glower[1][2]*u2 + glower[1][3]*u3;
      Real u_2 = glower[2][0]*u0 + glower[2][1]*u1 + glower[2][2]*u2 + glower[2][3]*u3;
      Real u_3 = glower[3][0]*u0 + glower[3][1]*u1 + glower[3][2]*u2 + glower[3][3]*u3;

      // Calculate 4-magnetic field (returns zero if not MHD)
      Real b0 = u_1*int_bx + u_2*int_by + u_3*int_bz;
      Real b1 = (int_bx + b0 * u1) / u0;
      Real b2 = (int_by + b0 * u2) / u0;
      Real b3 = (int_bz + b0 * u3) / u0;

      // compute b_\mu in CKS and b_sq (returns zero if not MHD)
      Real b_0 = glower[0][0]*b0 + glower[0][1]*b1 + glower[0][2]*b2 + glower[0][3]*b3;
      Real b_1 = glower[1][0]*b0 + glower[1][1]*b1 + glower[1][2]*b2 + glower[1][3]*b3;
      Real b_2 = glower[2][0]*b0 + glower[2][1]*b1 + glower[2][2]*b2 + glower[2][3]*b3;
      Real b_3 = glower[3][0]*b0 + glower[3][1]*b1 + glower[3][2]*b2 + glower[3][3]*b3;
      Real b_sq = b0*b_0 + b1*b_1 + b2*b_2 + b3*b_3;

      // Transform CKS 4-velocity and 4-magnetic field to spherical KS
      Real a2 = SQR(spin);
      Real rad2 = SQR(x1)+SQR(x2)+SQR(x3);
      Real r2 = SQR(r);
      Real sth = sin(theta);
      Real sph = sin(phi);
      Real cph = cos(phi);
      Real drdx = r*x1/(2.0*r2 - rad2 + a2);
      Real drdy = r*x2/(2.0*r2 - rad2 + a2);
      Real drdz = (r*x3 + a2*x3/r)/(2.0*r2-rad2+a2);
      // contravariant r component of 4-velocity
      Real ur  = drdx *u1 + drdy *u2 + drdz *u3;
      // contravariant r component of 4-magnetic field (returns zero if not MHD)
      Real br  = drdx *b1 + drdy *b2 + drdz *b3;
      // covariant phi component of 4-velocity
      Real u_ph = (-r*sph-spin*cph)*sth*u_1 + (r*cph-spin*sph)*sth*u_2;
      // covariant phi component of 4-magnetic field (returns zero if not MHD)
      Real b_ph = (-r*sph-spin*cph)*sth*b_1 + (r*cph-spin*sph)*sth*b_2;

      // integration params
      Real &domega = grids[g]->solid_angles.h_view(n);
      Real sqrtmdet = (r2+SQR(spin*cos(theta)));

      // compute mass flux
      pdata->hdata[nflux*g+0] += -1.0*int_dn*ur*sqrtmdet*domega;

      // compute energy flux
      Real t1_0 = (int_dn + int_ie + int_p + b_sq)*ur*u_0 - br*b_0;
      //Real t1_0 = 0.0;
      pdata->hdata[nflux*g+1] += -1.0*t1_0*sqrtmdet*domega;

      // compute angular momentum flux
      Real t1_3 = (int_dn + int_ie + int_p + b_sq)*ur*u_ph - br*b_ph;
      //Real t1_3 = 0.0;
      pdata->hdata[nflux*g+2] += t1_3*sqrtmdet*domega;

      // compute magnetic flux and Poynting flux (iff MHD)
      if (is_mhd) {
        pdata->hdata[nflux*g+3] += 0.5*fabs(br*u0 - b0*ur)*sqrtmdet*domega;
        Real t1_0_em = b_sq*ur*u_0 - br*b_0;
        pdata->hdata[nflux*g+4] += -1.0*t1_0_em*sqrtmdet*domega;
      }

      // outward rest-mass flux of unbound matter: Bernoulli criterion -h u_t > 1, with
      // the specific enthalpy h = 1 + (e_int + p)/rho of the energy flux above, and
      // geodesic criterion -u_t > 1
      if (int_dn > 0.0 && ur > 0.0) {
        Real h_spec = 1.0 + (int_ie + int_p)/int_dn;
        Real dmdot = int_dn*ur*sqrtmdet*domega;
        if (-h_spec*u_0 > 1.0) pdata->hdata[nflux*g+iunb] += dmdot;
        if (-u_0 > 1.0) pdata->hdata[nflux*g+iunb+1] += dmdot;
      }
    }

    // neutrino energy and number luminosities through this sphere
    if (nu_hist) {
      Real lum[4], ndot[4];
      radiation::NuSphereLuminosities(grids[g].get(), nu_mom, nsp_nu, spin, lum, ndot);
      for (int isp=0; isp<nsp_nu; ++isp) {
        pdata->hdata[nflux*g+inu+isp] = lum[isp];
        pdata->hdata[nflux*g+inu+nsp_nu+isp] = ndot[isp];
      }
    }
  }

  // total rest mass on this rank, int D d^3x with D = sqrt(gamma) rho W = u0(IDN)
  // (densitized conserved density; in Cartesian KS rho u^t sqrt(-g) for GR hydro too)
  {
    auto &u0_ = (is_mhd) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
    auto &size = pmbp->pmb->mb_size;
    auto &indcs = pm->mb_indcs;
    const int is = indcs.is, nx1 = indcs.nx1;
    const int js = indcs.js, nx2 = indcs.nx2;
    const int ks = indcs.ks, nx3 = indcs.nx3;
    const int nkji = nx3*nx2*nx1;
    const int nji = nx2*nx1;
    const int nmkji = pmbp->nmb_thispack*nkji;
    Real m_rest = 0.0;
    Kokkos::parallel_reduce("TorusFluxes_mrest",
        Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &sum) {
      int m = idx/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;
      sum += u0_(m,IDN,k,j,i)*size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    }, Kokkos::Sum<Real>(m_rest));
    pdata->hdata[nradii*nflux] = m_rest;
  }

  // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) {
    pdata->hdata[n] = 0.0;
  }

  return;
}
