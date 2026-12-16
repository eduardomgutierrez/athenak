//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_adm_redshift.cpp
//! \brief Transport checks for <radiation>/geometry = adm, run through the
//!        DynGRMHD task list with a passive fluid at rest.
//!
//! Two uses, both with rad_source = false:
//!  - problem/hubble = H != 0: flat gamma_ij, alpha = 1, beta = 0 and a constant
//!    K_ij = -H gamma_ij.  Every ray is redshifted at d ln(nu)/dt = -H.  The number of
//!    each species must stay constant to round-off (NeutrinoFreqFluxes conserves it
//!    except through the grid edges) and the mean energy E/N must fall as exp(-H t).
//!    Grey runs instead check sqrt(gamma) E ~ exp(-H t) from the per-angle source.
//!  - problem/hubble = 0 with blob_width > 0: an isotropic Gaussian blob in flat space,
//!    to compare geometry = adm with geometry = cks output for output.
//! The seed is isotropic with dN/dln(nu) ~ nu^3 exp(-nu/spec_temp) on the nurates grid,
//! or a single grey value.  The final function prints N, E and E/N per species.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/cell_locations.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "mesh/mesh.hpp"
#include "mhd/mhd.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "radiation/radiation.hpp"
#include "radiation/radiation_multi_freq.hpp"

namespace {
Real hubble_ = 0.0;
Real tol_e_ = 0.0;   // problem/tol_e > 0: fail if |<e>/(<e>_0 e^{-Ht}) - 1| exceeds it
Real tol_n_ = 0.0;   // problem/tol_n > 0: fail if |N/N0 - 1| exceeds it
Real n_init_[4] = {0.0, 0.0, 0.0, 0.0};
Real e_init_[4] = {0.0, 0.0, 0.0, 0.0};

void SetADMConstantK(MeshBlockPack *pmbp) {
  auto &adm = pmbp->padm->adm;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int n1 = indcs.nx1 + 2*indcs.ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  Real h = hubble_;
  par_for("adm_constant_k", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1,
          0, n1-1, KOKKOS_LAMBDA(int m, int k, int j, int i) {
    adm.alpha(m,k,j,i) = 1.0;
    adm.psi4(m,k,j,i) = 1.0;
    for (int a=0; a<3; ++a) {
      adm.beta_u(m,a,k,j,i) = 0.0;
      for (int b=a; b<3; ++b) {
        adm.g_dd(m,a,b,k,j,i) = (a == b) ? 1.0 : 0.0;
        adm.vK_dd(m,a,b,k,j,i) = (a == b) ? -h : 0.0;
      }
    }
  });
}

// N and E summed over active cells, per species.  N counts each bin at its mid energy,
// the same dN = dE/e_mid the source terms and NeutrinoFreqFluxes use.
void RadiationBudget(MeshBlockPack *pmbp, Real ntot[4], Real etot[4]) {
  auto *prad = pmbp->prad;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nang = prad->prgeo->nangles, nfrq = prad->nfreq, nsp = prad->nspecies;
  auto i0 = prad->i0;
  auto domega = prad->prgeo->solid_angles;
  auto fg = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->freq_grid);
  DvceArray1D<Real> emid("emid", nfrq);
  auto emid_h = Kokkos::create_mirror_view(emid);
  for (int f=0; f<nfrq; ++f) {
    Real lo = fg(f);
    Real hi = (f < nfrq-1) ? fg(f+1) : ((nfrq > 1) ? fg(f)*fg(f)/fg(f-1) : 1.0);
    emid_h(f) = (prad->multi_freq) ? sqrt(lo*hi) : 1.0;
  }
  Kokkos::deep_copy(emid, emid_h);
  int nmb = pmbp->nmb_thispack;
  int nkji = (ke-ks+1)*(je-js+1)*(ie-is+1);
  int nji = (je-js+1)*(ie-is+1), ni = ie-is+1;
  for (int isp=0; isp<4; ++isp) { ntot[isp] = 0.0; etot[isp] = 0.0; }
  for (int isp=0; isp<nsp && isp<4; ++isp) {
    Real nsum = 0.0, esum = 0.0;
    Kokkos::parallel_reduce("rad_budget", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                            nmb*nkji), KOKKOS_LAMBDA(const int idx, Real &nn, Real &ee) {
      int m = idx/nkji;
      int k = (idx - m*nkji)/nji + ks;
      int j = (idx - m*nkji - (k-ks)*nji)/ni + js;
      int i = idx - m*nkji - (k-ks)*nji - (j-js)*ni + is;
      for (int f=0; f<nfrq; ++f) {
        for (int n=0; n<nang; ++n) {
          Real w = i0(m, isp*nfrq*nang + f*nang + n, k, j, i)*domega.d_view(n);
          ee += w;
          nn += w/emid(f);
        }
      }
    }, Kokkos::Sum<Real>(nsum), Kokkos::Sum<Real>(esum));
    ntot[isp] = nsum;
    etot[isp] = esum;
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, ntot, 4, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, etot, 4, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
}

void RadADMRedshiftReport(ParameterInput *pin, Mesh *pm) {
  Real n1[4], e1[4];
  RadiationBudget(pm->pmb_pack, n1, e1);
  if (global_variable::my_rank != 0) return;
  int nsp = pm->pmb_pack->prad->nspecies;
  Real t = pm->time;
  int nfail = 0;
  std::cout << std::setprecision(10) << std::scientific
            << "### rad_adm_redshift t = " << t << " H = " << hubble_
            << " expected <e>/<e>_0 = " << exp(-hubble_*t) << std::endl;
  for (int isp=0; isp<nsp && isp<4; ++isp) {
    Real ratio = (n1[isp] > 0.0 && n_init_[isp] > 0.0) ?
                 (e1[isp]/n1[isp])/(e_init_[isp]/n_init_[isp]) : 0.0;
    std::cout << "  species " << isp
              << "  N/N0-1 = " << n1[isp]/n_init_[isp] - 1.0
              << "  E/E0 = " << e1[isp]/e_init_[isp]
              << "  <e>/<e>_0 = " << ratio
              << "  rel.err(<e>) = " << ratio/exp(-hubble_*t) - 1.0 << std::endl;
    if ((tol_e_ > 0.0 && !(fabs(ratio/exp(-hubble_*t) - 1.0) <= tol_e_)) ||
        (tol_n_ > 0.0 && !(fabs(n1[isp]/n_init_[isp] - 1.0) <= tol_n_))) {
      ++nfail;
    }
  }
  if (nfail > 0) {
    std::cout << "### rad_adm_redshift: " << nfail << " species outside tol_e = "
              << tol_e_ << " / tol_n = " << tol_n_ << std::endl;
    std::exit(EXIT_FAILURE);
  }
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::RadiationADMRedshift

void ProblemGenerator::RadiationADMRedshift(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  pgen_final_func = RadADMRedshiftReport;
  if (restart) return;
  if (pmbp->prad == nullptr || pmbp->pdyngr == nullptr || pmbp->padm == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "rad_adm_redshift needs <radiation>, <adm> and a DynGRMHD <mhd>"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto *prad = pmbp->prad;
  hubble_ = pin->GetOrAddReal("problem", "hubble", 0.0);
  tol_e_ = pin->GetOrAddReal("problem", "tol_e", 0.0);
  tol_n_ = pin->GetOrAddReal("problem", "tol_n", 0.0);
  Real rho = pin->GetOrAddReal("problem", "rho", 1.0e-8);
  Real pgas = pin->GetOrAddReal("problem", "pgas", 1.0e-10);
  Real erad = pin->GetOrAddReal("problem", "erad", 1.0);
  Real spec_temp = pin->GetOrAddReal("problem", "spec_temp", 10.0);
  Real blob_width = pin->GetOrAddReal("problem", "blob_width", 0.0);
  if (hubble_ != 0.0) {
    if (!prad->use_adm_geometry) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "problem/hubble != 0 needs radiation/geometry = adm"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    pmbp->padm->SetADMVariables = &SetADMConstantK;
  }
  pmbp->padm->SetADMVariables(pmbp);
  if (prad->use_adm_geometry) prad->PrepareADMGeometry();

  auto &indcs = pmy_mesh_->mb_indcs;
  int n1 = indcs.nx1 + 2*indcs.ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  int nmb = pmbp->nmb_thispack;

  // passive fluid at rest
  auto &w0 = pmbp->pmhd->w0;
  int nscal = pmbp->pmhd->nscalars;
  par_for("adm_redshift_fluid", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
          KOKKOS_LAMBDA(int m, int k, int j, int i) {
    w0(m,IDN,k,j,i) = rho;
    w0(m,IVX,k,j,i) = 0.0;
    w0(m,IVY,k,j,i) = 0.0;
    w0(m,IVZ,k,j,i) = 0.0;
    w0(m,IEN,k,j,i) = pgas;
    for (int s=0; s<nscal; ++s) w0(m,IYF+s,k,j,i) = 0.1;
  });
  pmbp->pdyngr->PrimToConInit(0, n1-1, 0, n2-1, 0, n3-1);

  // isotropic seed, i0 = norm * I with norm = sqrt(gamma) (adm) or n^0 n_0 (cks)
  int nang = prad->prgeo->nangles, nfrq = prad->nfreq, nsp = prad->nspecies;
  bool mf = prad->multi_freq;
  auto fg = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->freq_grid);
  DvceArray1D<Real> wbin("wbin", nfrq);
  auto wbin_h = Kokkos::create_mirror_view(wbin);
  Real wsum = 0.0;
  for (int f=0; f<nfrq; ++f) {
    if (!mf) { wbin_h(f) = 1.0; wsum += 1.0; continue; }
    Real lo = fg(f), hi = (f < nfrq-1) ? fg(f+1) : fg(f)*fg(f)/fg(f-1);
    Real e = sqrt(lo*hi);
    // energy in the bin for dN/dln(nu) ~ nu^3 exp(-nu/T)
    wbin_h(f) = e*e*e*e*exp(-e/spec_temp)*log(hi/lo);
    wsum += wbin_h(f);
  }
  for (int f=0; f<nfrq; ++f) wbin_h(f) *= erad/(4.0*M_PI*wsum);
  Kokkos::deep_copy(wbin, wbin_h);
  auto &i0 = prad->i0;
  auto &nh_c = prad->nh_c;
  auto &tet_c = prad->tet_c;
  auto &tetcov_c = prad->tetcov_c;
  auto &sqg = prad->sqrt_detg_c;
  bool adm_geom = prad->use_adm_geometry;
  auto &size = pmbp->pmb->mb_size;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  par_for("adm_redshift_rad", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
          KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real shape = 1.0;
    if (blob_width > 0.0) {
      Real x = CellCenterX(i-is, indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real y = CellCenterX(j-js, indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
      Real z = CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
      shape = exp(-(x*x + y*y + z*z)/SQR(blob_width));
    }
    for (int n=0; n<nang; ++n) {
      Real norm = 1.0;
      if (adm_geom) {
        norm = sqg(m,k,j,i);
      } else {
        Real n_0 = 0.0;
        for (int d=0; d<4; ++d) n_0 += tetcov_c(m,d,0,k,j,i)*nh_c.d_view(n,d);
        norm = tet_c(m,0,0,k,j,i)*n_0;
      }
      for (int isp=0; isp<nsp; ++isp) {
        for (int f=0; f<nfrq; ++f) {
          i0(m, isp*nfrq*nang + f*nang + n, k, j, i) = norm*shape*wbin(f);
        }
      }
    }
  });
  RadiationBudget(pmbp, n_init_, e_init_);
}
