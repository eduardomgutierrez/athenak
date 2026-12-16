//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_chiral.cpp
//! \brief chirality-flip sink and E.B anomaly source for the chiral imbalance Y5
//!
//! This is the multi-frequency solver's counterpart to the chiral_gamma_m kernel
//! in radiation_m1/radiation_m1_update.cpp.  Both call the same functions in
//! mhd/chiral_dynamo.hpp, so the two solvers apply identical chiral physics and
//! any difference between them is attributable to the transport.
//!
//! The URCA source for Y5 is not here -- it rides along with the Ye update in
//! radiation_source_nurates.cpp, so that it inherits the same limiter.

#include <iostream>

#include "athena.hpp"
#include "coordinates/adm.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "mesh/mesh.hpp"
#include "mhd/chiral_dynamo.hpp"
#include "mhd/mhd.hpp"
#include "radiation.hpp"

namespace radiation {

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::ChiralSources
//! \brief Entry point; dispatches on the EOS type like CalcOpacityNurates does.

TaskStatus Radiation::ChiralSources(Driver *pdriver, int stage) {
  if (!backreact_chiral) {
    return TaskStatus::complete;
  }

  auto *ptest_nqt =
      dynamic_cast<dyngr::DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NQTLogs>,
                                     Primitive::ResetFloor> *>(pmy_pack->pdyngr);
  if (ptest_nqt != nullptr) {
    return ChiralSources_<Primitive::EOSCompOSE<Primitive::NQTLogs>,
                          Primitive::ResetFloor>(pdriver, stage);
  }

  auto *ptest_nlog = dynamic_cast<dyngr::DynGRMHDPS<
      Primitive::EOSCompOSE<Primitive::NormalLogs>,
      Primitive::ResetFloor> *>(pmy_pack->pdyngr);
  if (ptest_nlog != nullptr) {
    return ChiralSources_<Primitive::EOSCompOSE<Primitive::NormalLogs>,
                          Primitive::ResetFloor>(pdriver, stage);
  }

  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "backreact_chiral=true but no supported EOSCompOSE found. "
            << "Check that DynGRMHD is using EOSCompOSE<NQTLogs> or "
            << "EOSCompOSE<NormalLogs>." << std::endl;
  std::exit(EXIT_FAILURE);
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::ChiralSources_<EOSPolicy, ErrorPolicy>
//! \brief Apply the E.B anomaly source and the Gamma_m sink to u0_(IYF+1).
//!
//! Both are taken implicitly in one backward-Euler step, see
//! chiral::ImplicitY5Update.  Applied every RK stage with the stage-weighted timestep, as
//! Rad_Coupl is; like Rad_Coupl it is first order in the source whatever
//! <time>/integrator is set to.

template <class EOSPolicy, class ErrorPolicy>
TaskStatus Radiation::ChiralSources_(Driver *pdriver, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &ie = indcs.ie;
  int &js = indcs.js, &je = indcs.je;
  int &ks = indcs.ks, &ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;

  // Capture the EOS by function-scope reference, not a raw host pointer: the
  // pattern radiation_nurates.cpp uses, which avoids a CUDA illegal-memory access.
  Primitive::EOS<EOSPolicy, ErrorPolicy> &eos =
      static_cast<dyngr::DynGRMHDPS<EOSPolicy, ErrorPolicy> *>(pmy_pack->pdyngr)
          ->eos.ps.GetEOSMutable();
  const Real mb_ = eos.GetBaryonMass();
  const Primitive::UnitSystem code_units_ = eos.GetCodeUnitSystem();
  const Real hbar_ = chiral::HbarCode(code_units_.energy, code_units_.time);
  // AnomalySource is per code volume; mb_ expects EOS number density
  const Real n_eos_per_code_ =
      code_units_.volume * eos.GetEOSUnitSystem().numberDensity;

  auto &adm = pmy_pack->padm->adm;
  auto &w0_ = pmy_pack->pmhd->w0;
  auto &u0_ = pmy_pack->pmhd->u0;
  auto &bcc0_ = pmy_pack->pmhd->bcc0;

  // stage-weighted timestep, as in radiation_source_nurates.cpp
  const Real dt_ = StageBeta(pdriver, stage)*(pmy_pack->pmesh->dt);
  const bool gamma_m_on_ = chiral_gamma_m;

  par_for("rad_chiral_sources", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // Non-degenerate proton limit (T > T_P ~ 13 MeV at n0, Ye=0.1);
    // revisit for the degenerate regime if needed.
    const Real nb    = w0_(m, IDN, k, j, i) / mb_;
    const Real p     = w0_(m, IPR, k, j, i);
    Real Y           = w0_(m, IYF, k, j, i);
    const Real T     = eos.GetTemperatureFromP(nb, p, &Y);
    const Real mu_q  = eos.GetChargeChemicalPotential(nb, T, &Y);
    const Real mu_le = eos.GetElectronLeptonChemicalPotential(nb, T, &Y);
    const Real mu_e  = mu_le - mu_q;  // MeV

    const Real Gamma_m = gamma_m_on_ ?
        chiral::GammaM(mu_e, code_units_.time, chiral::kAlphaEM) : 0.0;

#ifdef CHIRAL_DEBUG
    if (m == 0 && k == ks && j == js && i == is) {
      Kokkos::printf("[chiral] T=%.9e mu_e=%.9e code_time=%.9e Gamma_m=%.9e "
                     "dt=%.9e dt*Gamma_m=%.9e\n",
                     T, mu_e, code_units_.time, Gamma_m, dt_, dt_*Gamma_m);
    }
#endif

    const Real g11 = adm.g_dd(m,0,0,k,j,i), g12 = adm.g_dd(m,0,1,k,j,i);
    const Real g13 = adm.g_dd(m,0,2,k,j,i), g22 = adm.g_dd(m,1,1,k,j,i);
    const Real g23 = adm.g_dd(m,1,2,k,j,i), g33 = adm.g_dd(m,2,2,k,j,i);
    const Real detg    = adm::SpatialDet(g11,g12,g13,g22,g23,g33);
    const Real sqrtgam = Kokkos::sqrt(detg);
    const Real ivol    = 1.0/sqrtgam;
    const Real alpha   = adm.alpha(m, k, j, i);

    const Real ux = w0_(m,IVX,k,j,i);
    const Real uy = w0_(m,IVY,k,j,i);
    const Real uz = w0_(m,IVZ,k,j,i);
    const Real iW2 = 1.0/(1.0 + g11*ux*ux + 2.0*g12*ux*uy
                          + 2.0*g13*ux*uz + g22*uy*uy
                          + 2.0*g23*uy*uz + g33*uz*uz);

    // densitized B: cB^i = sqrt(gamma)*B^i (stored in bcc0_)
    const Real Bx = bcc0_(m,IBX,k,j,i);
    const Real By = bcc0_(m,IBY,k,j,i);
    const Real Bz = bcc0_(m,IBZ,k,j,i);

    // physical covariant B: Bd_i = g_ij B^j
    const Real Bd1 = (g11*Bx + g12*By + g13*Bz)*ivol;
    const Real Bd2 = (g12*Bx + g22*By + g23*Bz)*ivol;
    const Real Bd3 = (g13*Bx + g23*By + g33*Bz)*ivol;

    const Real Bsq = (Bx*Bd1 + By*Bd2 + Bz*Bd3)*ivol;  // g_ij B^i B^j
    const Real Bv  = Bd1*ux + Bd2*uy + Bd3*uz;         // W g_ij B^i v^j
    const Real bsq = (Bsq + Bv*Bv)*iW2;                // fluid-frame b^2

    // E.B source as -B_eb*cbrt(U)/dt, U = D*Y5, from xi = XiCoeff*cbrt(U/(D*Ye))
    const Real DYe = u0_(m, IDN, k, j, i) * w0_(m, IYF, k, j, i);
    const Real B_eb = (DYe > 0.0) ?
        - dt_ * alpha * sqrtgam * mb_ * n_eos_per_code_
        * chiral::AnomalySource(chiral::XiCoeff(chiral::kAlphaEM)/Kokkos::cbrt(DYe),
                                bsq, chiral::kAlphaEM, hbar_) : 0.0;

#ifdef CHIRAL_DEBUG
    if (m == 0 && k == ks && j == js && i == is) {
      Kokkos::printf("[chiralEB] Y5=%.17e Ye=%.17e bsq=%.17e mb=%.17e sqrtgam=%.17e "
                     "alpha=%.17e B_eb=%.17e U_before=%.17e\n",
                     w0_(m,IYF+1,k,j,i), w0_(m,IYF,k,j,i), bsq, mb_,
                     sqrtgam, alpha, B_eb, u0_(m,IYF+1,k,j,i));
    }
#endif
    u0_(m, IYF + 1, k, j, i) = chiral::ImplicitY5Update(
        u0_(m, IYF + 1, k, j, i),
        1.0 + dt_ * alpha * Gamma_m * Kokkos::sqrt(iW2), B_eb);
  });

  return TaskStatus::complete;
}

}  // namespace radiation
