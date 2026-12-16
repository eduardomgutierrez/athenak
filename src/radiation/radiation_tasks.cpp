//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_tasks.cpp
//! \brief functions that control Radiation tasks stored in tasklists in MeshBlockPack

#include <map>
#include <memory>
#include <string>
#include <iostream>

#include "athena.hpp"
#include "globals.hpp"
#include "config.hpp"
#include "parameter_input.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "tasklist/task_list.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "srcterms/srcterms.hpp"
#include "bvals/bvals.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "radiation/radiation.hpp"
#include "driver/driver.hpp"

namespace radiation {
//----------------------------------------------------------------------------------------
//! \fn  void Radiation::AssembleRadiationTasks
//! \brief Adds radiation tasks to appropriate task lists used by time integrators.
//! Called by MeshBlockPack::AddPhysics() function directly after Radiation constructor

void Radiation::AssembleRadTasks(std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);
  hydro::Hydro *phyd = pmy_pack->phydro;
  mhd::MHD *pmhd = pmy_pack->pmhd;

  // construct task list depending on enabled physics modules and radiation parameters
  if (pmhd != nullptr && !(fixed_fluid) && pmy_pack->pdyngr == nullptr) {  // radiation magnetohydrodynamics
    // assemble "before_stagen" task list
    id.rad_irecv = tl["before_stagen"]->AddTask(&Radiation::InitRecv, this, none);
    id.mhd_irecv = tl["before_stagen"]->AddTask(&mhd::MHD::InitRecv, pmhd, none);

    // assemble "stagen" task list
    id.copyu     = tl["stagen"]->AddTask(&Radiation::CopyCons, this, none);
    id.rad_flux  = tl["stagen"]->AddTask(&Radiation::CalculateFluxes, this, id.copyu);
    id.rad_sendf = tl["stagen"]->AddTask(&Radiation::SendFlux, this, id.rad_flux);
    id.rad_recvf = tl["stagen"]->AddTask(&Radiation::RecvFlux, this, id.rad_sendf);
    id.rad_rkupdt= tl["stagen"]->AddTask(&Radiation::RKUpdate, this, id.rad_recvf);
    id.rad_src   = tl["stagen"]->AddTask(&Radiation::RadSrcTerms, this, id.rad_rkupdt);
    id.mhd_flux  = tl["stagen"]->AddTask(&mhd::MHD::Fluxes, pmhd, id.rad_src);
    id.mhd_sendf = tl["stagen"]->AddTask(&mhd::MHD::SendFlux, pmhd, id.mhd_flux);
    id.mhd_recvf = tl["stagen"]->AddTask(&mhd::MHD::RecvFlux, pmhd, id.mhd_sendf);
    id.mhd_rkupdt= tl["stagen"]->AddTask(&mhd::MHD::RKUpdate, pmhd, id.mhd_recvf);
    id.mhd_src   = tl["stagen"]->AddTask(&mhd::MHD::MHDSrcTerms, pmhd, id.mhd_rkupdt);
    id.mhd_efld  = tl["stagen"]->AddTask(&mhd::MHD::CornerE, pmhd, id.mhd_src);
    id.mhd_sende = tl["stagen"]->AddTask(&mhd::MHD::SendE, pmhd, id.mhd_efld);
    id.mhd_recve = tl["stagen"]->AddTask(&mhd::MHD::RecvE, pmhd, id.mhd_sende);
    id.mhd_ct    = tl["stagen"]->AddTask(&mhd::MHD::CT, pmhd, id.mhd_recve);
#if ENABLE_NURATES
    if (use_nurates) {
      id.rad_calcop = tl["stagen"]->AddTask(&Radiation::CalcOpacityNurates, this, id.mhd_ct);
      if (!multi_freq) {
        id.rad_coupl = tl["stagen"]->AddTask(&Radiation::RadFluidCoupling,this,id.rad_calcop);
      } else {
        id.rad_coupl = tl["stagen"]->AddTask(&Radiation::MultiFreqRadFluidCoupling,
                                             this,id.rad_calcop);
      }
    } else
#endif
    {
    if (!multi_freq) {
      id.rad_coupl = tl["stagen"]->AddTask(&Radiation::RadFluidCoupling,this,id.mhd_ct);
    } else {
      id.rad_coupl = tl["stagen"]->AddTask(&Radiation::MultiFreqRadFluidCoupling,this,id.mhd_ct);
    }
    }
    id.rad_chiral = tl["stagen"]->AddTask(&Radiation::ChiralSources, this, id.rad_coupl);
    id.rad_resti = tl["stagen"]->AddTask(&Radiation::RestrictI, this, id.rad_chiral);
    id.rad_sendi = tl["stagen"]->AddTask(&Radiation::SendI, this, id.rad_resti);
    id.rad_recvi = tl["stagen"]->AddTask(&Radiation::RecvI, this, id.rad_sendi);
    id.mhd_restu = tl["stagen"]->AddTask(&mhd::MHD::RestrictU, pmhd, id.rad_recvi);
    id.mhd_sendu = tl["stagen"]->AddTask(&mhd::MHD::SendU, pmhd, id.mhd_restu);
    id.mhd_recvu = tl["stagen"]->AddTask(&mhd::MHD::RecvU, pmhd, id.mhd_sendu);
    id.mhd_restb = tl["stagen"]->AddTask(&mhd::MHD::RestrictB, pmhd, id.mhd_recvu);
    id.mhd_sendb = tl["stagen"]->AddTask(&mhd::MHD::SendB, pmhd, id.mhd_restb);
    id.mhd_recvb = tl["stagen"]->AddTask(&mhd::MHD::RecvB, pmhd, id.mhd_sendb);
    id.rad_prol  = tl["stagen"]->AddTask(&Radiation::Prolongate, this, id.mhd_recvb);
    id.mhd_prol  = tl["stagen"]->AddTask(&mhd::MHD::Prolongate, pmhd, id.rad_prol);
    id.bcs       = tl["stagen"]->AddTask(&Radiation::ApplyPhysicalBCs,this,id.mhd_prol);
    id.mhd_c2p   = tl["stagen"]->AddTask(&mhd::MHD::ConToPrim, pmhd, id.bcs);

    // assemble "after_stagen" task list
    id.rad_csend = tl["after_stagen"]->AddTask(&Radiation::ClearSend, this, none);
    id.mhd_csend = tl["after_stagen"]->AddTask(&mhd::MHD::ClearSend, pmhd, none);
    // although RecvFlux/U/E/B functions check that all recvs complete, add ClearRecv to
    // task list anyways to catch potential bugs in MPI communication logic
    id.rad_crecv = tl["after_stagen"]->AddTask(&Radiation::ClearRecv, this, id.rad_csend);
    id.mhd_crecv = tl["after_stagen"]->AddTask(
                                          &mhd::MHD::ClearRecv, pmhd, id.mhd_csend);

  } else if (phyd != nullptr && !(fixed_fluid) && pmy_pack->pdyngr == nullptr) {  // radiation hydrodynamics
    // assemble "before_stagen" task list
    id.rad_irecv = tl["before_stagen"]->AddTask(&Radiation::InitRecv, this, none);
    id.hyd_irecv = tl["before_stagen"]->AddTask(&hydro::Hydro::InitRecv, phyd, none);

    // assemble "stagen" task list
    id.copyu     = tl["stagen"]->AddTask(&Radiation::CopyCons, this, none);
    id.rad_flux  = tl["stagen"]->AddTask(&Radiation::CalculateFluxes, this, id.copyu);
    id.rad_sendf = tl["stagen"]->AddTask(&Radiation::SendFlux, this, id.rad_flux);
    id.rad_recvf = tl["stagen"]->AddTask(&Radiation::RecvFlux, this, id.rad_sendf);
    id.rad_rkupdt= tl["stagen"]->AddTask(&Radiation::RKUpdate, this, id.rad_recvf);
    id.hyd_flux  = tl["stagen"]->AddTask(&hydro::Hydro::Fluxes, phyd, id.rad_rkupdt);
    id.hyd_sendf = tl["stagen"]->AddTask(&hydro::Hydro::SendFlux, phyd, id.hyd_flux);
    id.hyd_recvf = tl["stagen"]->AddTask(&hydro::Hydro::RecvFlux, phyd, id.hyd_sendf);
    id.hyd_rkupdt= tl["stagen"]->AddTask(&hydro::Hydro::RKUpdate,phyd,id.hyd_recvf);
    id.hyd_src   = tl["stagen"]->AddTask(&hydro::Hydro::HydroSrcTerms,phyd,id.hyd_rkupdt);
#if ENABLE_NURATES
    if (use_nurates) {
      id.rad_calcop = tl["stagen"]->AddTask(&Radiation::CalcOpacityNurates, this, id.hyd_src);
      if (!multi_freq) {
        id.rad_coupl = tl["stagen"]->AddTask(&Radiation::RadFluidCoupling,this,id.rad_calcop);
      } else {
        id.rad_coupl = tl["stagen"]->AddTask(&Radiation::MultiFreqRadFluidCoupling,
                                             this,id.rad_calcop);
      }
    } else
#endif
    {
    if (!multi_freq) {
      id.rad_coupl = tl["stagen"]->AddTask(&Radiation::RadFluidCoupling,this,id.hyd_src);
    } else {
      id.rad_coupl = tl["stagen"]->AddTask(&Radiation::MultiFreqRadFluidCoupling,this,id.hyd_src);
    }
    }
    id.rad_chiral = tl["stagen"]->AddTask(&Radiation::ChiralSources, this, id.rad_coupl);
    id.rad_resti = tl["stagen"]->AddTask(&Radiation::RestrictI, this, id.rad_chiral);
    id.rad_sendi = tl["stagen"]->AddTask(&Radiation::SendI, this, id.rad_resti);
    id.rad_recvi = tl["stagen"]->AddTask(&Radiation::RecvI, this, id.rad_sendi);
    id.hyd_restu = tl["stagen"]->AddTask(&hydro::Hydro::RestrictU, phyd, id.rad_recvi);
    id.hyd_sendu = tl["stagen"]->AddTask(&hydro::Hydro::SendU, phyd, id.hyd_restu);
    id.hyd_recvu = tl["stagen"]->AddTask(&hydro::Hydro::RecvU, phyd, id.hyd_sendu);
    id.rad_prol  = tl["stagen"]->AddTask(&Radiation::Prolongate, this, id.hyd_recvu);
    id.hyd_prol  = tl["stagen"]->AddTask(&hydro::Hydro::Prolongate, phyd, id.rad_prol);
    id.bcs       = tl["stagen"]->AddTask(&Radiation::ApplyPhysicalBCs,this,id.hyd_prol);
    id.hyd_c2p   = tl["stagen"]->AddTask(&hydro::Hydro::ConToPrim, phyd, id.bcs);

    // assemble "after_stagen" task list
    // assemble end task list
    id.rad_csend = tl["after_stagen"]->AddTask(&Radiation::ClearSend, this, none);
    id.hyd_csend = tl["after_stagen"]->AddTask(&hydro::Hydro::ClearSend, phyd, none);
    // although RecvFlux/U/E/B functions check that all recvs complete, add ClearRecv to
    // task list anyways to catch potential bugs in MPI communication logic
    id.rad_crecv = tl["after_stagen"]->AddTask(&Radiation::ClearRecv, this, id.rad_csend);
    id.hyd_crecv = tl["after_stagen"]->AddTask(
                                       &hydro::Hydro::ClearRecv, phyd, id.hyd_csend);

  } else {  // radiation transport
    // assemble "before_stagen" task list
    id.rad_irecv = tl["before_stagen"]->AddTask(&Radiation::InitRecv, this, none);

    // assemble "stagen" task list
    id.copyu     = tl["stagen"]->AddTask(&Radiation::CopyCons, this, none);
    id.rad_flux  = tl["stagen"]->AddTask(&Radiation::CalculateFluxes, this, id.copyu);
    id.rad_sendf = tl["stagen"]->AddTask(&Radiation::SendFlux, this, id.rad_flux);
    id.rad_recvf = tl["stagen"]->AddTask(&Radiation::RecvFlux, this, id.rad_sendf);
    id.rad_rkupdt= tl["stagen"]->AddTask(&Radiation::RKUpdate, this, id.rad_recvf);
    id.rad_src   = tl["stagen"]->AddTask(&Radiation::RadSrcTerms, this, id.rad_rkupdt);
#if ENABLE_NURATES
    if (use_nurates) {
      id.rad_calcop = tl["stagen"]->AddTask(&Radiation::CalcOpacityNurates, this, id.rad_src);
      if (!multi_freq) {
        id.rad_coupl = tl["stagen"]->AddTask(&Radiation::RadFluidCoupling,this,id.rad_calcop);
      } else {
        id.rad_coupl = tl["stagen"]->AddTask(&Radiation::MultiFreqRadFluidCoupling,
                                             this,id.rad_calcop);
      }
    } else
#endif
    {
    if (!multi_freq) {
      id.rad_coupl = tl["stagen"]->AddTask(&Radiation::RadFluidCoupling,this,id.rad_src);
    } else {
      id.rad_coupl = tl["stagen"]->AddTask(&Radiation::MultiFreqRadFluidCoupling,this,id.rad_src);
    }
    }
    id.rad_chiral = tl["stagen"]->AddTask(&Radiation::ChiralSources, this, id.rad_coupl);
    id.rad_resti = tl["stagen"]->AddTask(&Radiation::RestrictI, this, id.rad_chiral);
    id.rad_sendi = tl["stagen"]->AddTask(&Radiation::SendI, this, id.rad_resti);
    id.rad_recvi = tl["stagen"]->AddTask(&Radiation::RecvI, this, id.rad_sendi);
    id.rad_prol  = tl["stagen"]->AddTask(&Radiation::Prolongate, this, id.rad_recvi);
    id.bcs       = tl["stagen"]->AddTask(
                                    &Radiation::ApplyPhysicalBCs, this, id.rad_prol);

    // assemble "after_stagen" task list
    id.rad_csend = tl["after_stagen"]->AddTask(&Radiation::ClearSend, this, none);
    // although RecvFlux/U/E/B functions check that all recvs complete, add ClearRecv to
    // task list anyways to catch potential bugs in MPI communication logic
    id.rad_crecv = tl["after_stagen"]->AddTask(&Radiation::ClearRecv, this, id.rad_csend);
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn  void Radiation::InitRecv
//  \brief function to post non-blocking receives (with MPI), and initialize all boundary
//  receive status flags to waiting (with or without MPI) for Radiation variables.

TaskStatus Radiation::InitRecv(Driver *pdrive, int stage) {
  int &nfreq_ = nfreq;
  // post receives for I
  TaskStatus tstat = pbval_i->InitRecv(nspecies*nfreq_*prgeo->nangles);
  if (tstat != TaskStatus::complete) return tstat;

  // do not post receives for fluxes when stage < 0 (i.e. ICs)
  if (stage >= 0) {
    // with SMR/AMR, post receives for fluxes of I
    if (pmy_pack->pmesh->multilevel) {
      tstat = pbval_i->InitFluxRecv(nspecies*nfreq_*prgeo->nangles);
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Radiation::CopyCons
//  \brief  copy u0 --> u1 in first stage

TaskStatus Radiation::CopyCons(Driver *pdrive, int stage) {
  if (stage == 1) {
    // radiation
    Kokkos::deep_copy(DevExeSpace(), i1, i0);

    // hydro and MHD (if enabled)
    hydro::Hydro *phyd = pmy_pack->phydro;
    mhd::MHD *pmhd = pmy_pack->pmhd;
    if (pmhd != nullptr && pmy_pack->pdyngr == nullptr) {
      Kokkos::deep_copy(DevExeSpace(), pmhd->u1, pmhd->u0);
      Kokkos::deep_copy(DevExeSpace(), pmhd->b1.x1f, pmhd->b0.x1f);
      Kokkos::deep_copy(DevExeSpace(), pmhd->b1.x2f, pmhd->b0.x2f);
      Kokkos::deep_copy(DevExeSpace(), pmhd->b1.x3f, pmhd->b0.x3f);
    } else if (phyd != nullptr && pmy_pack->pdyngr == nullptr) {
      Kokkos::deep_copy(DevExeSpace(), phyd->u1, phyd->u0);
    }
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::SendFlux
//! \brief Wrapper task list function to pack/send restricted values of fluxes of
//! conserved variables at fine/coarse boundaries

TaskStatus Radiation::SendFlux(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  // Only execute BoundaryValues function with SMR/SMR
  if (pmy_pack->pmesh->multilevel)  {
    tstat = pbval_i->PackAndSendFluxCC(iflx);
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::RecvFlux
//! \brief Wrapper task list function to recv/unpack restricted values of fluxes of
//! conserved variables at fine/coarse boundaries

TaskStatus Radiation::RecvFlux(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  // Only execute BoundaryValues function with SMR/SMR
  if (pmy_pack->pmesh->multilevel) {
    tstat = pbval_i->RecvAndUnpackFluxCC(iflx);
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Radiation::RadSrcTerms
//! \brief Wrapper task list function to apply source terms to radiation field

TaskStatus Radiation::RadSrcTerms(Driver *pdrive, int stage) {
  Real beta_dt = StageBeta(pdrive, stage)*(pmy_pack->pmesh->dt);

  // Add physics source terms (must be computed from primitives)
  if (psrc != nullptr) psrc->ApplySrcTerms(i0, beta_dt);

  // Add user source terms
  if (pmy_pack->pmesh->pgen->user_srcs) {
    (pmy_pack->pmesh->pgen->user_srcs_func)(pmy_pack->pmesh, beta_dt);
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------

//! \fn TaskStatus Radiation::RestrictI
//! \brief Wrapper task list function to restrict conserved vars

TaskStatus Radiation::RestrictI(Driver *pdrive, int stage) {
  // Only execute Mesh function with SMR/AMR
  if (pmy_pack->pmesh->multilevel) {
    pmy_pack->pmesh->pmr->RestrictCC(i0, coarse_i0);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::SendI
//! \brief Wrapper task list function to pack/send cell-centered conserved variables

TaskStatus Radiation::SendI(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_i->PackAndSendCC(i0, coarse_i0);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::RecvI
//! \brief Wrapper task list function to receive/unpack cell-centered conserved variables

TaskStatus Radiation::RecvI(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_i->RecvAndUnpackCC(i0, coarse_i0);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::ApplyPhysicalBCs
//! \brief Wrapper task list function to call functions that set physical and user BCs

TaskStatus Radiation::ApplyPhysicalBCs(Driver *pdrive, int stage) {
  // do not apply BCs if domain is strictly periodic
  if (pmy_pack->pmesh->strictly_periodic) return TaskStatus::complete;

  // physical BCs on radiation
  pbval_i->RadiationBCs((pmy_pack), (pbval_i->i_in), i0);

  // physical BCs on (M)HD
  hydro::Hydro *phyd = pmy_pack->phydro;
  mhd::MHD *pmhd = pmy_pack->pmhd;
  if (pmhd != nullptr && pmy_pack->pdyngr == nullptr) {
    pmhd->pbval_u->HydroBCs((pmy_pack), (pmhd->pbval_u->u_in), pmhd->u0);
    pmhd->pbval_b->BFieldBCs((pmy_pack), (pmhd->pbval_b->b_in), pmhd->b0);
  } else if (phyd != nullptr && pmy_pack->pdyngr == nullptr) {
    phyd->pbval_u->HydroBCs((pmy_pack), (phyd->pbval_u->u_in), phyd->u0);
  }

  // user BCs
  if (pmy_pack->pmesh->pgen->user_bcs) {
    (pmy_pack->pmesh->pgen->user_bcs_func)(pmy_pack->pmesh);
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Radiation::Prolongate
//! \brief Wrapper task list function to prolongate conserved (or primitive) variables
//! at fine/coarse bundaries with SMR/AMR

TaskStatus Radiation::Prolongate(Driver *pdrive, int stage) {
  if (pmy_pack->pmesh->multilevel) {  // only prolongate with SMR/AMR
    // prolongate specific intensity
    pbval_i->FillCoarseInBndryCC(i0, coarse_i0);

    // Step 1: apply physical BCs to the coarse array, so the prolongation stencil
    //         reads valid data in coarse ghost zones that sit at a physical boundary.
    if (!(pmy_pack->pmesh->strictly_periodic)) {
      pbval_i->RadiationBCsCoarse(pmy_pack, pbval_i->i_in, coarse_i0);
    }

    // Step 2: prolongate fine ghost zones from the coarse array.
    pbval_i->ProlongateCC(i0, coarse_i0);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::ClearSend
//! \brief Wrapper task list function that checks all MPI sends have completed.

TaskStatus Radiation::ClearSend(Driver *pdrive, int stage) {
  // check sends of I complete
  TaskStatus tstat = pbval_i->ClearSend();
  if (tstat != TaskStatus::complete) return tstat;

  // do not check flux send for ICs (stage < 0)
  if (stage >= 0) {
    // with SMR/AMR check sends of restricted fluxes of U complete
    if (pmy_pack->pmesh->multilevel) {
      tstat = pbval_i->ClearFluxSend();
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::ClearRecv
//! \brief Wrapper task list function that checks all MPI receives have completed.
//! Needed in Driver::Initialize to set ghost zones in ICs.

TaskStatus Radiation::ClearRecv(Driver *pdrive, int stage) {
  // check receives of U complete
  TaskStatus tstat = pbval_i->ClearRecv();
  if (tstat != TaskStatus::complete) return tstat;

  // do not check flux receives when stage < 0 (i.e. ICs)
  if (stage >= 0) {
    // with SMR/AMR check receives of restricted fluxes of U complete
    if (pmy_pack->pmesh->multilevel) {
      tstat = pbval_i->ClearFluxRecv();
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  return TaskStatus::complete;
}


//----------------------------------------------------------------------------------------
//! \fn Radiation::StageBeta/StageGam0/StageGam1/FluidStage
//! \brief Stage weights.  Unsplit: those of the main integrator.  Operator split: the
//! 2-stage IMEX scheme of RadiationM1 (radiation_m1_update.cpp), with i1 = I^n
//! (CopyCons at stage 1), so stage s is I = I^n + beta_s*dt*[A + S], beta = {1/2, 1}.

Real Radiation::StageBeta(Driver *d, int stage) const {
  if (opsplit) return (stage == 1) ? 0.5 : 1.0;
  return d->beta[stage-1];
}
Real Radiation::StageGam0(Driver *d, int stage) const {
  if (opsplit) return 0.0;
  return d->gam0[stage-1];
}
Real Radiation::StageGam1(Driver *d, int stage) const {
  if (opsplit) return 1.0;
  return d->gam1[stage-1];
}
// Split: the fluid is held fixed in both stages and only the final (full-dt) stage's
// source is fed back, as RadiationM1 does (backreact && stage == 2).
bool Radiation::FluidStage(Driver *d, int stage) const {
  if (!opsplit) return true;
  return stage == d->nopsplit_stages;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::PrepareGeometryOpsplit
//! \brief The spacetime is frozen at t^{n+1} during the split update, so the ADM tetrad
//! is built once, at the first split stage.

TaskStatus Radiation::PrepareGeometryOpsplit(Driver *d, int stage) {
  if (stage != 1) return TaskStatus::complete;
  return PrepareGeometryTask(d, stage);
}

//----------------------------------------------------------------------------------------
//! \fn void Radiation::AssembleRadOpsplitTasks
//! \brief Operator-split radiation: the same task sequence as the NumericalRelativity
//! (dyngr) queue, placed in the driver's opsplit task lists, which run after the main
//! integrator has finished (cf. RadiationM1::AssembleRadiationM1Tasks).  The fluid
//! conserved variables the coupling modifies are refreshed (comm, BCs, con2prim) in
//! opsplit_after_timeintegrator by DynGRMHD.

void Radiation::AssembleRadOpsplitTasks(
    std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);
  auto &tb = tl["opsplit_before_stagen"];
  auto &ts = tl["opsplit_stagen"];
  auto &ta = tl["opsplit_after_stagen"];
  tb->AddTask(&Radiation::InitRecv, this, none);

  TaskID geom  = ts->AddTask(&Radiation::PrepareGeometryOpsplit, this, none);
  TaskID copyi = ts->AddTask(&Radiation::CopyCons, this, geom);
  TaskID flux  = ts->AddTask(&Radiation::CalculateFluxes, this, copyi);
  TaskID sendf = ts->AddTask(&Radiation::SendFlux, this, flux);
  TaskID recvf = ts->AddTask(&Radiation::RecvFlux, this, sendf);
  TaskID rkupd = ts->AddTask(&Radiation::RKUpdate, this, recvf);
  TaskID src   = ts->AddTask(&Radiation::RadSrcTerms, this, rkupd);
  TaskID coupl;
#if ENABLE_NURATES
  if (use_nurates) {
    TaskID opac = ts->AddTask(&Radiation::CalcOpacityNurates, this, src);
    coupl = multi_freq ? ts->AddTask(&Radiation::MultiFreqRadFluidCoupling, this, opac)
                       : ts->AddTask(&Radiation::RadFluidCoupling, this, opac);
  } else
#endif
  {
    coupl = multi_freq ? ts->AddTask(&Radiation::MultiFreqRadFluidCoupling, this, src)
                       : ts->AddTask(&Radiation::RadFluidCoupling, this, src);
  }
  TaskID resti = ts->AddTask(&Radiation::RestrictI, this, coupl);
  TaskID sendi = ts->AddTask(&Radiation::SendI, this, resti);
  TaskID recvi = ts->AddTask(&Radiation::RecvI, this, sendi);
  TaskID bcs   = ts->AddTask(&Radiation::ApplyPhysicalBCs, this, recvi);
  TaskID prol  = ts->AddTask(&Radiation::Prolongate, this, bcs);
  if (use_adm_geometry) {
    ts->AddTask(&Radiation::NewTimeStep, this, prol);
  }

  TaskID csend = ta->AddTask(&Radiation::ClearSend, this, none);
  ta->AddTask(&Radiation::ClearRecv, this, csend);
}

} // namespace radiation
