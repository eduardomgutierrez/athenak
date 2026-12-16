//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation.cpp
//! \brief implementation of Radiation class constructor and assorted other functions

#include <float.h>

#include <iostream>
#include <type_traits>
#include <algorithm> // max
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "srcterms/srcterms.hpp"
#include "bvals/bvals.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "units/units.hpp"
#include "radiation/radiation.hpp"
#include "config.hpp"
#if ENABLE_NURATES
#include "geodesic-grid/gauss_legendre.hpp"
#include "radiation/radiation_nurates_remap.hpp"
#endif

namespace radiation {
//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

Radiation::Radiation(MeshBlockPack *ppack, ParameterInput *pin) :
    freq_grid("freq_grid",1),
    nnu_coeff("nnu_coeff",1,1,1,1,1),
    nh_c("nh_c",1,1),
    nh_f("nh_f",1,1,1),
    tet_c("tet_c",1,1,1,1,1,1),
    tetcov_c("tetcov_c",1,1,1,1,1,1),
    tet_d1_x1f("tet_d1_x1f",1,1,1,1,1),
    tet_d2_x2f("tet_d2_x2f",1,1,1,1,1),
    tet_d3_x3f("tet_d3_x3f",1,1,1,1,1),
    na("na",1,1,1,1,1,1),
    norm_to_tet("norm_to_tet",1,1,1,1,1,1),
    i0("i0",1,1,1,1,1),
    i1("i1",1,1,1,1,1),
    iflx("iflx",1,1,1,1,1),
    divfa("divfa",1,1,1,1,1),
    beam_mask("beam_mask",1,1,1,1,1),
    pmy_pack(ppack) {
  // Check for general relativity
  if (!(pmy_pack->pcoord->is_general_relativistic) &&
      !(pmy_pack->pcoord->is_dynamical_relativistic)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
      << std::endl << "Radiation requires general relativity" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // Check for hydrodynamics, mhd, and units
  is_hydro_enabled = pin->DoesBlockExist("hydro");
  is_mhd_enabled = pin->DoesBlockExist("mhd");
  if (is_hydro_enabled && is_mhd_enabled) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
      << std::endl << "Radiation does not support two fluid calculations, yet "
      << "both <hydro> and <mhd> blocks exist in input file" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  are_units_enabled = pin->DoesBlockExist("units");

#if ENABLE_NURATES
  use_nurates = pin->GetOrAddBoolean("radiation", "use_nurates", false);
  // Read here rather than with the other nurates keys: SetFrequencyGrid() runs
  // before those and needs to know whether to look for EOS units.
  nurates_toy_scattering =
      pin->GetOrAddReal("radiation", "nurates_toy_scattering", -1.0);
  nurates_toy_scat_p = pin->GetOrAddReal("radiation", "nurates_toy_scat_p", 0.0);
  nurates_toy_scat_eref =
      pin->GetOrAddReal("radiation", "nurates_toy_scat_eref", 1.0);
#endif

  // Check flags and parameters for ad hoc fixes
  correct_radsrc_velocity = pin->GetOrAddBoolean("radiation","correct_radsrc_velocity",false);
  correct_radsrc_opacity  = pin->GetOrAddBoolean("radiation","correct_radsrc_opacity",false);
  dfloor_opacity = pin->GetOrAddReal("radiation","dfloor_opacity",1e-100);
  dens_trunc_max = pin->GetOrAddReal("radiation","dens_trunc_max",1e100);
  tau_truncation = pin->GetOrAddReal("radiation","tau_truncation",1e-100);
  sigmoid_residual = pin->GetOrAddReal("radiation","sigmoid_residual",1e-2);
  sigmoid_residual = fmin(sigmoid_residual, 1./3); // sigmoid residual must be less than 1./3
  // Print solver information
  if (pmy_pack->pdyngr != nullptr) {
    std::cout << "### Radiation: coupled to Valencia (DynGRMHD) solver" << std::endl;
  } else if (is_mhd_enabled) {
    std::cout << "### Radiation: coupled to HARM (MHD) solver" << std::endl;
  } else if (is_hydro_enabled) {
    std::cout << "### Radiation: coupled to HARM (Hydro) solver" << std::endl;
  } else {
    std::cout << "### Radiation: no fluid coupling (transport only)" << std::endl;
  }

  // Check for radiation particle type (photon or neutrino)
  std::string rad_type = pin->GetOrAddString("radiation","radiation_type","photon");
  if (rad_type.compare("neutrino") == 0) {
    is_neutrino = true;
    nspecies = pin->GetOrAddInteger("radiation","nspecies",3);
    if (nspecies < 1 || nspecies > 4) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
        << std::endl << "nspecies must be between 1 and 4 for neutrino transport"
        << std::endl;
      std::exit(EXIT_FAILURE);
    }
    std::cout << "### Radiation: neutrino transport with " << nspecies
              << " species"
              << ((nspecies == 3) ? " (heavy flavours merged)" : "") << std::endl;
  } else {
    is_neutrino = false;
    nspecies = 1;
  }
#if ENABLE_NURATES
  if (use_nurates && !is_neutrino) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "use_nurates=true requires <radiation>/radiation_type = neutrino"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // nurates_toy_scattering >= 0 prescribes the opacity and never reaches the library,
  // so it carries no species structure and any count is meaningful there.
  if (use_nurates && !(nurates_toy_scattering >= 0.0) &&
      (nspecies != 3 && nspecies != 4)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "use_nurates=true with the bns_nurates library requires "
              << "<radiation>/nspecies = 3 (nu_e, nubar_e, and all four heavy states "
              << "in one slot) or 4 (nu_e, nubar_e, nu_x, nubar_x).  Other counts are "
              << "supported only alongside <radiation>/nurates_toy_scattering >= 0."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
#endif

  // Check for multi-frequency radiation
  nfreq = 1;
  freq_fluxes = false;
  multi_freq = pin->GetOrAddBoolean("radiation","multi_freq",false);
  if (multi_freq) {
    // number of frequency groups
    nfreq = pin->GetOrAddInteger("radiation","nfreq",3);

    if (nfreq < 3) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
        << std::endl << "Number of frequency groups must be >= 3 for multi-frequency radiation" << std::endl;
      std::exit(EXIT_FAILURE);
    }

    // frequency grid
    nu_min = pin->GetReal("radiation", "nu_min");
    nu_max = pin->GetReal("radiation", "nu_max");
    std::string freq_scale = pin->GetOrAddString("radiation", "freq_scale", "log");
    if (freq_scale.compare("linear") == 0)
      flag_fscale = 0;
    else if (freq_scale.compare("customize") == 0)
      flag_fscale = 2;
    else // log frequency grid
      flag_fscale = 1;

    if (nu_max <= nu_min) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
        << std::endl << "Frequency maximum must be larger than frequency minumum for multi-frequency radiation" << std::endl;
      std::exit(EXIT_FAILURE);
    }

#if ENABLE_NURATES
    // The nurates source term solves on the fixed comoving grid, and it gets there by
    // rebinning each ray by the rigid displacement ln(n0_cm)/dlnnu.  That displacement is
    // one number per ray only on a log grid; on a linear grid it grows with the bin
    // energy -- 9.5 bins for the top group of a [10, 2000] MeV, nfreq = 24 grid at
    // v = 0.5 -- so the rebin is no longer a translation and the round trip stops
    // closing.  Refuse it rather than return silent garbage.
    if (use_nurates && flag_fscale != 1) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "use_nurates with multi_freq requires <radiation>/freq_scale = log"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // Every bin is in the geometric family on the neutrino grid, so the rebin acts on
    // bins 0 .. nfreq-1.  The four-point stencil of RemapBinValue needs four of them.
    if (use_nurates && nfreq < 4) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "use_nurates with multi_freq requires <radiation>/nfreq >= 4"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // A neutrino grid is geometric over the whole of [nu_min, nu_max], so nu_min is a
    // real bin edge rather than the top of a [0, nu_min] catch-all.  It must be positive:
    // ln(nu_min) sets the grid spacing and the rigid Doppler displacement derived from
    // it, and at nu_min = 0 both are -inf.
    if (use_nurates && nu_min <= 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "use_nurates with multi_freq requires <radiation>/nu_min > 0"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
#endif

    // auxiliary quantities
    Kokkos::realloc(freq_grid,nfreq);
    SetFrequencyGrid();

    // flag for frequency fluxes
    freq_fluxes = pin->GetOrAddBoolean("radiation","freq_fluxes",true);
    freq_flux_order = pin->GetOrAddInteger("radiation", "freq_flux_order", 1);
    if (freq_flux_order != 1 && freq_flux_order != 2) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<radiation>/freq_flux_order must be 1 or 2" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // The photon frequency flux closes the bottom of the grid by assuming no flux
    // through freq_grid(0) = 0.  The neutrino grid starts at nu_min > 0 and is closed at
    // the top, so nurates uses its own kernel with open edges (NeutrinoFreqFluxes).
  } // endif (multi_freq)

  // Enable radiation source term (radiation+(M)HD) by default if hydro or mhd enabled
  // Otherwise, disable radiation source term.  The former can be overriden by
  // specification in the input file.
  if (is_hydro_enabled || is_mhd_enabled) {
    rad_source = pin->GetOrAddBoolean("radiation","rad_source",true);
  } else {
    rad_source = false;
  }

  // Set radiation coupling parameters including scattering and absorption opacities,
  // radiation constant, and source term behavior.
  if (rad_source) {
    // kappa_s/kappa_a/kappa_p are unused when use_nurates=true; default to 0.
    kappa_s = pin->GetOrAddReal("radiation","kappa_s",0.0);
    power_opacity = pin->GetOrAddBoolean("radiation","power_opacity",false);
    if (!(power_opacity)) {
      kappa_a = pin->GetOrAddReal("radiation","kappa_a",0.0);
      kappa_p = pin->GetOrAddReal("radiation","kappa_p",0.0);
    }
    is_compton_enabled = pin->GetOrAddBoolean("radiation","compton",false);
    // if (is_compton_enabled && !(are_units_enabled)) {
    //   std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
    //     << std::endl << "Compton requires enabling units" << std::endl;
    //   std::exit(EXIT_FAILURE);
    // }
    if (are_units_enabled) {
      arad = (pmy_pack->punit->rad_constant_cgs*
              SQR(SQR(pmy_pack->punit->temperature_cgs()))/
              pmy_pack->punit->pressure_cgs());
    } else {
      arad = pin->GetOrAddReal("radiation","arad",1.0);
    }
    affect_fluid = pin->GetOrAddBoolean("radiation","affect_fluid",true);
    evolve_ye = pin->GetOrAddBoolean("radiation","evolve_ye",true);
#if ENABLE_NURATES
    // The nurates source terms couple to Valencia (DynGRMHD) only.  Real opacities need
    // the tabulated CompOSE EOS that only DynGRMHDPS carries, and the fluid coupling is
    // written for Valencia's sqrt(gamma)*(E-D) and sqrt(gamma)*S_k, which differ from
    // HARM's T^t_t + D and T^t_k by a sign and a densitisation.  Prescribed-opacity
    // transport that never touches the fluid needs neither, and is the only exception:
    // that is what the diffusion tests run, on ideal-gas hydro.
    if (use_nurates && pmy_pack->pdyngr == nullptr) {
      bool transport_only = (nurates_toy_scattering >= 0.0) && !affect_fluid;
      if (!transport_only) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl
                  << "use_nurates=true requires DynGRMHD (set <mhd>/dyn_eos), unless "
                  << "the run is prescribed-opacity transport "
                  << "(nurates_toy_scattering >= 0 and affect_fluid = false)."
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
#endif
    // The multifrequency path forms the number density change bin by bin from the
    // radiation field itself, so the mean-energy approximation that separates the two
    // grey routes does not arise there and there is nothing for 'opacity' to select.
    // Default to 'moment' and refuse 'opacity' there, rather than accepting a key the
    // path silently ignores.
    bool multifreq_number_moment = multi_freq && use_nurates;
    std::string ye_source_model_str =
        pin->GetOrAddString("radiation", "ye_source_model",
                            multifreq_number_moment ? "moment" : "opacity");
    if (ye_source_model_str == "opacity" ||
        ye_source_model_str == "number_opacity") {
      ye_source_model = 0;
    } else if (ye_source_model_str == "moment" ||
               ye_source_model_str == "number_moment") {
      ye_source_model = 1;
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "Unknown radiation/ye_source_model='" << ye_source_model_str
                << "'. Use 'opacity' or 'moment'." << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (multifreq_number_moment && ye_source_model != 1) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "radiation/ye_source_model='" << ye_source_model_str
                << "' is not implemented on the multifrequency nurates path, which "
                << "always takes the per-bin number moment. Use 'moment'."
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // Chiral magnetic effect.  Names deliberately match <radiation_m1> so that
    // the same physics reads the same way in both solvers' input files.
    backreact_chiral = pin->GetOrAddBoolean("radiation", "backreact_chiral", false);
    chiral_gamma_m = pin->GetOrAddBoolean("radiation", "chiral_gamma_m", true);

    if (backreact_chiral) {
      // Y5 lives in the second passive scalar slot, IYF+1, and the Gamma_m /
      // E.B kernel needs the ADM metric and a magnetic field.
      // MHD is constructed before Radiation in MeshBlockPack::AddPhysics, so
      // pmhd is already available here.
      if (pmy_pack->pmhd == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl
                  << "radiation/backreact_chiral requires MHD." << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (pmy_pack->pmhd->nscalars < 2) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl
                  << "radiation/backreact_chiral requires mhd/nscalars >= 2 "
                  << "(slot 0 is Ye, slot 1 is Y5)." << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (!pin->DoesBlockExist("adm") && !pin->DoesBlockExist("z4c")) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl
                  << "radiation/backreact_chiral requires dynamical GRMHD "
                  << "(<adm> or <z4c> block)." << std::endl;
        std::exit(EXIT_FAILURE);
      }
      // evolve_ye is NOT required: the URCA source for Y5 rides along with the
      // Ye update and so is inactive without it, but the Gamma_m sink and the
      // E.B anomaly source are independent.  Running with evolve_ye = false
      // isolates them, which is how the chiral unit tests in
      // runs/chiral_check*.athinput work.
    }

  // multi-frequency radiation
    if (multi_freq) {
      // flags for fluid update
      if (affect_fluid) {
        update_fluid_energy = pin->GetOrAddBoolean("radiation","update_fluid_energy",true);
        update_fluid_moment = pin->GetOrAddBoolean("radiation","update_fluid_moment",true);
      } else {
        update_fluid_energy = false;
        update_fluid_moment = false;
      }

      // parameters for intensity mapping
      order_multifreq = pin->GetOrAddInteger("radiation","order_multifreq",2);
      limiter_multifreq = pin->GetOrAddInteger("radiation","limiter_multifreq",2);

      // flags and parameters used in compton
      if (is_compton_enabled) {
        num_iter_compton     = pin->GetOrAddInteger("radiation","num_iter_compton",5);
        tol_rel_tgas_compton = pin->GetOrAddReal("radiation","tol_rel_tgas_compton",1e-6);
        est_tgas_4th_compton = pin->GetOrAddBoolean("radiation","est_tgas_4th_compton",true);
        est_tgas_5th_compton = pin->GetOrAddBoolean("radiation","est_tgas_5th_compton",false);
        test_only_compton_therm = pin->GetOrAddBoolean("radiation","test_only_compton_therm",false);
      } // endif is_compton_enabled
    } // endif (multi_freq)

    // if (multi_freq && !are_units_enabled) {
    //   std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
    //     << std::endl << "Units must be specified for multi-frequency radiation" << std::endl;
    //   std::exit(EXIT_FAILURE);
    // }

  } // endif rad_source

  // Check for fluid evolution
  fixed_fluid = pin->GetOrAddBoolean("radiation","fixed_fluid",false);

  // Source terms (if needed)
  beam_source = pin->GetOrAddBoolean("radiation","beam_source",false);
  if (pin->DoesBlockExist("rad_srcterms")) {
    psrc = new SourceTerms("rad_srcterms", ppack, pin);
  }

  // Setup angular mesh and radiation geometry data
  int nlevel = pin->GetInteger("radiation", "nlevel");
  rotate_geo = pin->GetOrAddBoolean("radiation","rotate_geo",true);
  angular_fluxes = pin->GetOrAddBoolean("radiation","angular_fluxes",true);
  n_0_floor = pin->GetOrAddReal("radiation","n_0_floor",0.1);
  prgeo = new GeodesicGrid(nlevel, rotate_geo, angular_fluxes);

  // Geometry: 'cks' is the analytic Cartesian Kerr-Schild background (the metric of
  // <coord>), 'adm' builds the Eulerian tetrad from the ADM fields every stage and is
  // the only consistent choice on a Z4c spacetime.
  {
  std::string geometry = pin->GetOrAddString("radiation", "geometry",
                                             (pmy_pack->pz4c != nullptr) ? "adm" : "cks");
  if (geometry.compare("adm") == 0) {
    use_adm_geometry = true;
  } else if (geometry.compare("cks") != 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/geometry = '" << geometry
              << "' not implemented; use 'adm' or 'cks'." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // Radiation BCs implement outflow, diode, vacuum, inflow, periodic and user; a
  // reflecting face would need the rays mirrored and is not supported.
  for (int f=0; f<6; ++f) {
    if (pmy_pack->pmesh->mesh_bcs[f] == BoundaryFlag::reflect) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<radiation> does not support reflecting boundaries; "
                << "use the full domain" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  // With <adm> the radiation tasks are queued only by DynGRMHD (QueueDynGRMHDTasks);
  // without it MeshBlockPack assembles none and the field would silently never evolve.
  if (pin->DoesBlockExist("adm") && pmy_pack->pdyngr == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation> with <adm> requires DynGRMHD (<mhd> with "
              << "dyn_eos); add a passive fluid for transport-only runs" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (use_adm_geometry && pmy_pack->padm == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/geometry = adm requires an <adm> or <z4c> "
              << "block" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // Only the multi-frequency nurates coupling has been carried over to the ADM variable
  // sqrt(gamma) I; the grey and photon couplings still assume n^0 n_0 I on the analytic
  // metric.  Transport alone (rad_source = false) works for either.
  bool adm_coupling_ok = (use_nurates && multi_freq) || !rad_source;
  if (use_adm_geometry && !adm_coupling_ok) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/geometry = adm supports matter coupling only "
              << "for multi_freq nurates; set rad_source = false for transport only."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (use_adm_geometry && multi_freq && !use_nurates && freq_fluxes) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/geometry = adm frequency fluxes are "
              << "implemented for the closed log grid of nurates only." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // NeutrinoFreqFluxes conserves number per ray.  That is right for geometry = adm,
  // where i0 = sqrt(gamma) I has an explicit geometric source, but on the stationary
  // cks background i0 = n^0 n_0 I already carries the Killing energy, so a number-
  // conserving shift would redshift the spectrum a second time.
  if (!use_adm_geometry && multi_freq && use_nurates && freq_fluxes) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "use_nurates with multi_freq on geometry = cks requires "
              << "<radiation>/freq_fluxes = false" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!use_adm_geometry && pmy_pack->pz4c != nullptr) {
    std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<radiation>/geometry = cks with <z4c>: transport ignores the evolved "
              << "spacetime" << std::endl;
  }
  adm_metric_source = pin->GetOrAddBoolean("radiation", "adm_metric_source",
                                           use_adm_geometry);
  // As <radiation_m1>/backreact_tmunu; only meaningful with geometry = adm and Z4c
  backreact_tmunu = pin->GetOrAddBoolean("radiation", "backreact_tmunu",
                                         use_adm_geometry && pmy_pack->pz4c != nullptr);
  if (backreact_tmunu && !(use_adm_geometry && pmy_pack->pz4c != nullptr)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/backreact_tmunu requires geometry = adm and "
              << "<z4c>" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  }

  // Total number of MeshBlocks on this rank to be used in array dimensioning
  int nmb = std::max((ppack->nmb_thispack), (ppack->pmesh->nmb_maxperrank));
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  {
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
  Kokkos::realloc(nh_c,prgeo->nangles,4);
  Kokkos::realloc(nh_f,prgeo->nangles,6,4);
  Kokkos::realloc(tet_c,nmb,4,4,ncells3,ncells2,ncells1);
  Kokkos::realloc(tetcov_c,nmb,4,4,ncells3,ncells2,ncells1);
  Kokkos::realloc(tet_d1_x1f,nmb,4,ncells3,ncells2,ncells1+1);
  Kokkos::realloc(tet_d2_x2f,nmb,4,ncells3,ncells2+1,ncells1);
  Kokkos::realloc(tet_d3_x3f,nmb,4,ncells3+1,ncells2,ncells1);
  if (angular_fluxes) {Kokkos::realloc(na,nmb,prgeo->nangles,ncells3,ncells2,ncells1,6);}
  if (freq_fluxes) {Kokkos::realloc(nnu_coeff,nmb,prgeo->nangles,ncells3,ncells2,ncells1);}
  if (is_hydro_enabled || is_mhd_enabled) {
    Kokkos::realloc(norm_to_tet,nmb,4,4,ncells3,ncells2,ncells1);
  }
  if (use_adm_geometry) {
    Kokkos::realloc(sqrt_detg_c,nmb,ncells3,ncells2,ncells1);
    Kokkos::realloc(sqrt_detg_x1f,nmb,ncells3,ncells2,ncells1+1);
    Kokkos::realloc(sqrt_detg_x2f,nmb,ncells3,ncells2+1,ncells1);
    Kokkos::realloc(sqrt_detg_x3f,nmb,ncells3+1,ncells2,ncells1);
    Kokkos::realloc(adm_alpha_c,nmb,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_beta_u_c,nmb,3,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_g_dd_c,nmb,3,3,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_g_uu_c,nmb,3,3,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_K_dd_c,nmb,3,3,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_cotriad_c,nmb,3,3,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_grad_alpha_c,nmb,3,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_grad_beta_u_c,nmb,9,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_grad_g_dd_c,nmb,18,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_grad_g_uu_c,nmb,18,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_grad_cotriad_c,nmb,27,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_dt_cotriad_c,nmb,9,ncells3,ncells2,ncells1);
    Kokkos::realloc(adm_geom_rate,nmb,prgeo->nangles,ncells3,ncells2,ncells1);
  }
  }
  // With Z4c the ADM fields are not set yet; Driver::InitBoundaryValuesAndPrimitives
  // rebuilds the geometry once they are.  An analytic background is evaluated now (its
  // default callback, before any problem generator replaces it), so a problem generator
  // that reads the tetrad sees a valid one.
  if (use_adm_geometry) {
    if (pmy_pack->pz4c == nullptr) pmy_pack->padm->SetADMVariables(pmy_pack);
    PrepareADMGeometry();
  } else {
    SetOrthonormalTetrad();
  }

  // (3) read time-evolution option [already error checked in driver constructor]
  // Then initialize memory and algorithms for reconstruction and Riemann solvers
  std::string evolution_t = pin->GetString("time","evolution");

  // allocate memory for intensities
  {
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
  Kokkos::realloc(i0,nmb,nspecies*nfreq*prgeo->nangles,ncells3,ncells2,ncells1);
  }

  // allocate memory for conserved variables on coarse mesh
  if (ppack->pmesh->multilevel) {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int nccells1 = indcs.cnx1 + 2*(indcs.ng);
    int nccells2 = (indcs.cnx2 > 1)? (indcs.cnx2 + 2*(indcs.ng)) : 1;
    int nccells3 = (indcs.cnx3 > 1)? (indcs.cnx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(coarse_i0,nmb,nspecies*nfreq*prgeo->nangles,nccells3,nccells2,nccells1);
  }

  opsplit = pin->GetOrAddBoolean("radiation", "opsplit", false);
  if (opsplit && (!pin->DoesBlockExist("adm") || (rad_source && backreact_chiral))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/opsplit requires dynamical GR (<adm>) and "
              << "backreact_chiral = false" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (opsplit && global_variable::my_rank == 0) {
    std::cout << "Radiation: operator split (2-stage IMEX after the main integrator, "
              << "as RadiationM1)" << std::endl;
  }

  // allocate boundary buffers for conserved (cell-centered) variables
  pbval_i = new MeshBoundaryValuesCC(ppack, pin, false);
  // with RAD_FP32_ENABLED the intensities are float: pack and send them as floats
  pbval_i->fp32_bufs = !std::is_same<RadReal, Real>::value;
  // ghost layers exchanged for the intensities.  Z4c needs <mesh>/nghost=4, but the
  // radiation stencil only reads 2 (PLM) or 3 (PPM/WENO), so exchanging fewer layers cuts
  // the communication volume.  Layers beyond nghost_comm are never read.
  {auto &indcs = pmy_pack->pmesh->mb_indcs;
  std::string xr = pin->GetOrAddString("radiation","reconstruct","plm");
  int ng_need = (xr == "dc" || xr == "plm") ? 2 : 3;
  if (ppack->pmesh->multilevel) ng_need += (ng_need % 2);  // SMR/AMR: even depth
  int ngc = pin->GetOrAddInteger("radiation","nghost_comm",indcs.ng);
  if (ngc < ng_need || ngc > indcs.ng || (ppack->pmesh->multilevel && ngc % 2 != 0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/nghost_comm=" << ngc << " must be in ["
              << ng_need << "," << indcs.ng << "] (and even with SMR/AMR) for "
              << "reconstruct=" << xr << std::endl;
    std::exit(EXIT_FAILURE);
  }
  pbval_i->ng_comm = ngc;
  if (global_variable::my_rank == 0 && ngc != indcs.ng) {
    std::cout << "Radiation: exchanging " << ngc << " of " << indcs.ng
              << " ghost layers for the intensities" << std::endl;
  }}
  pbval_i->InitializeBuffers(nspecies*nfreq*prgeo->nangles);
  // on by default with fp32 storage, where it is lossless; refused with fp64 storage
  restart_compact = pin->GetOrAddBoolean("radiation", "restart_compact",
                                         !std::is_same<RadReal, Real>::value);
  if (restart_compact && std::is_same<RadReal, Real>::value) {
    // with fp64 intensities the compact (fp32) restart would round them, so a restarted
    // run would not reproduce the uninterrupted one
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<radiation>/restart_compact=true needs fp32 intensity "
              << "storage (-DAthena_RAD_FP32=ON); it would round fp64 intensities"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (global_variable::my_rank == 0 && restart_compact) {
    std::cout << "Radiation: restart files hold fp32 intensities, interior cells only"
              << std::endl;
  }
  if (global_variable::my_rank == 0 && pbval_i->fp32_bufs) {
    std::cout << "Radiation: intensities stored and communicated in fp32 "
              << "(RAD_FP32_ENABLED)" << std::endl;
  }

  // for time-evolving problems, continue to construct methods, allocate arrays
  if (evolution_t.compare("stationary") != 0) {
    // select reconstruction method (default PLM)
    {std::string xorder = pin->GetOrAddString("radiation","reconstruct","plm");
    if (xorder.compare("dc") == 0) {
      recon_method = ReconstructionMethod::dc;
    } else if (xorder.compare("plm") == 0) {
      recon_method = ReconstructionMethod::plm;
    } else if (xorder.compare("ppm4") == 0 ||
               xorder.compare("ppmx") == 0 ||
               xorder.compare("teno") == 0 ||
               xorder.compare("wenoz") == 0) {
      // check that nghost > 2
      if (indcs.ng < 3) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << xorder << " reconstruction requires at least 3 ghost zones, "
          << "but <mesh>/nghost=" << indcs.ng << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (xorder.compare("ppm4") == 0) {
        recon_method = ReconstructionMethod::ppm4;
      } else if (xorder.compare("ppmx") == 0) {
        recon_method = ReconstructionMethod::ppmx;
      } else if (xorder.compare("wenoz") == 0) {
        recon_method = ReconstructionMethod::wenoz;
      } else if (xorder.compare("teno") == 0) {
        recon_method = ReconstructionMethod::teno;
      }
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<radiation> recon = '" << xorder << "' not implemented"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    }

    // allocate second registers, fluxes, masks
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(i1,      nmb,nspecies*nfreq*prgeo->nangles,ncells3,ncells2,ncells1);
    Kokkos::realloc(iflx.x1f,nmb,nspecies*nfreq*prgeo->nangles,ncells3,ncells2,ncells1);
    Kokkos::realloc(iflx.x2f,nmb,nspecies*nfreq*prgeo->nangles,ncells3,ncells2,ncells1);
    Kokkos::realloc(iflx.x3f,nmb,nspecies*nfreq*prgeo->nangles,ncells3,ncells2,ncells1);
    if (angular_fluxes || freq_fluxes) {
      Kokkos::realloc(divfa,nmb,nspecies*nfreq*prgeo->nangles,ncells3,ncells2,ncells1);
    }
  }

#if ENABLE_NURATES
  // Initialize bns_nurates library (optional)
  if (use_nurates) {
    nurates_debug_opacity =
        pin->GetOrAddBoolean("bns_nurates","debug_opacity",false);

    // reaction flags
    nurates_params.use_abs_em          = pin->GetOrAddBoolean("bns_nurates","use_abs_em",true);
    nurates_params.use_pair            = pin->GetOrAddBoolean("bns_nurates","use_pair",true);
    nurates_params.use_brem            = pin->GetOrAddBoolean("bns_nurates","use_brem",true);
    nurates_params.use_iso             = pin->GetOrAddBoolean("bns_nurates","use_iso",true);
    // Every default below is identical to the M1 parser in radiation_m1.cpp, and has
    // to stay that way: an input naming only some of these keys must not give the two
    // solvers different microphysics, because nothing in the output would say so.  Any
    // change here must be mirrored there.  Keys only one solver reads are the exception
    // and are parsed outside this block.
    nurates_params.use_inelastic_scatt = pin->GetOrAddBoolean("bns_nurates","use_inelastic_scatt",true);
    // correction flags
    nurates_params.use_WM_ab           = pin->GetOrAddBoolean("bns_nurates","use_WM_ab",true);
    nurates_params.use_WM_sc           = pin->GetOrAddBoolean("bns_nurates","use_WM_sc",true);
    nurates_params.use_dU              = pin->GetOrAddBoolean("bns_nurates","use_dU",true);
    nurates_params.use_dm_eff          = pin->GetOrAddBoolean("bns_nurates","use_dm_eff",false);
    nurates_params.use_NN_medium_corr  = pin->GetOrAddBoolean("bns_nurates","use_NN_medium_corr",true);
    nurates_params.neglect_blocking    = pin->GetOrAddBoolean("bns_nurates","neglect_blocking",false);
    nurates_params.use_decay           = pin->GetOrAddBoolean("bns_nurates","use_decay",true);
    nurates_params.use_BRT_brem        = pin->GetOrAddBoolean("bns_nurates","use_BRT_brem",false);
    nurates_params.use_equilibrium_distribution =
        pin->GetOrAddBoolean("bns_nurates","use_equilibrium_distribution",true);
    // Partially-equilibrated (T*, Ye*) emissivity predictor, and the only equilibrium
    // closure this module has.  On by default: it is the scheme, not an option on top of
    // one.  Off, the emissivity is bns_nurates' own, from its per-bin quadrature at the
    // start of the step, which runs the emission at the start-of-step rate for the whole
    // step and so puts a ceiling on dt that has nothing to do with transport.
    // <bns_nurates>/use_kirchhoff_law is deliberately not read here, though the input
    // files carry it: M1 reads it from its own parser, and this solver has no
    // frequency-integrated Kirchhoff step for it to gate.
    nurates_params.use_partial_equilibrium =
        pin->GetOrAddBoolean("bns_nurates", "use_partial_equilibrium", true);
    nurates_params.peq_heavy =
        pin->GetOrAddBoolean("bns_nurates", "partial_equilibrium_heavy", true);
    {
      const std::string heavy_eps =
          pin->GetOrAddString("bns_nurates", "heavy_emissivity", "quadrature");
      if (heavy_eps != "quadrature" && heavy_eps != "midpoint") {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl
                  << "<bns_nurates>/heavy_emissivity must be quadrature or midpoint"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      nurates_params.heavy_eps_midpoint = (heavy_eps == "midpoint");
    }
    nurates_params.peq_w_floor =
        pin->GetOrAddReal("bns_nurates", "peq_w_floor", 1e-3);
    nurates_params.peq_dlnT_tol =
        pin->GetOrAddReal("bns_nurates", "peq_dlnT_tol", 1e-4);
    nurates_params.peq_dYe_tol =
        pin->GetOrAddReal("bns_nurates", "peq_dYe_tol", 1e-4);
    nurates_params.peq_D_max =
        pin->GetOrAddReal("bns_nurates", "peq_D_max", 1e3);
    nurates_params.peq_pair_lag =
        pin->GetOrAddBoolean("bns_nurates", "peq_pair_lag", true);
    nurates_params.peq_D_resolve_steps =
        pin->GetOrAddReal("bns_nurates", "peq_D_resolve_steps", 3.0);
    if (!(nurates_params.peq_D_resolve_steps > 0.0)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<bns_nurates>/peq_D_resolve_steps must be > 0" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (!(nurates_params.peq_D_max >= 1.0)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<bns_nurates>/peq_D_max must be >= 1" << std::endl;
      std::exit(EXIT_FAILURE);
    }

    if (!nurates_params.peq_heavy &&
        (!nurates_params.use_partial_equilibrium || nurates_toy_scattering >= 0.0)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<bns_nurates>/partial_equilibrium_heavy = false selects which "
                << "species the partial-equilibrium predictor sets the emissivity of, "
                << "and needs use_partial_equilibrium = true with the bns_nurates "
                << "library (no nurates_toy_scattering)." << std::endl;
      std::exit(EXIT_FAILURE);
    }

    if (nurates_params.heavy_eps_midpoint && nurates_params.peq_heavy) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<bns_nurates>/heavy_emissivity = midpoint replaces the emissivity "
                << "quadrature of the species the predictor does not cover, and needs "
                << "partial_equilibrium_heavy = false." << std::endl;
      std::exit(EXIT_FAILURE);
    }

    if (!multi_freq && !nurates_params.use_equilibrium_distribution) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "Gray Boltzmann nurates requires "
                << "<bns_nurates>/use_equilibrium_distribution = true. "
                << "The gray Boltzmann variables do not carry an independent "
                << "neutrino number density needed to reconstruct a non-equilibrium "
                << "distribution." << std::endl;
      std::exit(EXIT_FAILURE);
    }

    // NES/NPS is non-thermal emission and this module has no thermal/non-thermal
    // split, so Kirchhoff and the partial-equilibrium predictor cannot represent it.
    if (nurates_params.use_inelastic_scatt) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<bns_nurates>/use_inelastic_scatt = true is not supported by the "
                   "<radiation> solver. Inelastic scattering on electrons is "
                   "non-thermal emission, and this module has no thermal/non-thermal "
                   "separation, so Kirchhoff's law and the partial-equilibrium "
                   "predictor would thermalize it and pair the equilibrium spectrum "
                   "with an absorption coefficient that still carries the NES "
                   "out-scattering. Set use_inelastic_scatt = false. (<radiation_m1> "
                   "does separate the two and is unaffected.)" << std::endl;
      std::exit(EXIT_FAILURE);
    }

    nurates_params.nspecies    = nspecies;

    // floors -- key names and defaults match radiation_m1.cpp.  nb_min is in
    // fm^-3, i.e. the EOS number-density unit, and must be compared against nb
    // BEFORE the conversion to bns_nurates units, or the same number means two
    // things 1e18 apart in the two solvers.
    nurates_params.nb_min      = pin->GetOrAddReal("bns_nurates","nb_min_fm-3",0.0);
    nurates_params.temp_min_mev = pin->GetOrAddReal("bns_nurates","temp_min_mev",0.0);

    // 1d Gauss-Legendre quadrature
    nurates_params.quad_nx = pin->GetOrAddInteger("bns_nurates","nurates_quad_nx",6);
    nurates_params.quadrature.nx   = nurates_params.quad_nx;
    nurates_params.quadrature.dim  = 1;
    nurates_params.quadrature.type = bns_nurates::kGauleg;
    nurates_params.quadrature.x1   = 0.;
    nurates_params.quadrature.x2   = 1.;
    GaussLegendre(&nurates_params.quadrature);

    // 2d quadrature (same number of points as 1d unless overridden)
    nurates_params.quad_nx_2 = pin->GetOrAddInteger("bns_nurates","nurates_quad_nx_2",-1);
    if (nurates_params.quad_nx_2 < 0) {
      nurates_params.quad_nx_2 = nurates_params.quad_nx;
    }
    nurates_params.quadrature_2.nx   = nurates_params.quad_nx_2;
    nurates_params.quadrature_2.dim  = 1;
    nurates_params.quadrature_2.type = bns_nurates::kGauleg;
    nurates_params.quadrature_2.x1   = 0.;
    nurates_params.quadrature_2.x2   = 1.;
    GaussLegendre(&nurates_params.quadrature_2);

    // allocate per-species opacity arrays [nmb, nspecies, nk, nj, ni]
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(nurates_eta_0,  nmb, nspecies, ncells3, ncells2, ncells1);
    Kokkos::realloc(nurates_eta_1,  nmb, nspecies, ncells3, ncells2, ncells1);
    Kokkos::realloc(nurates_abs_0,  nmb, nspecies, ncells3, ncells2, ncells1);
    Kokkos::realloc(nurates_abs_1,  nmb, nspecies, ncells3, ncells2, ncells1);
    Kokkos::realloc(nurates_scat_1, nmb, nspecies, ncells3, ncells2, ncells1);
    if (multi_freq) {
      Kokkos::realloc(nurates_eta_0_freq,  nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      Kokkos::realloc(nurates_eta_1_freq,  nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      Kokkos::realloc(nurates_abs_0_freq,  nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      Kokkos::realloc(nurates_abs_1_freq,  nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      Kokkos::realloc(nurates_scat_1_freq, nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      Kokkos::realloc(nurates_jf_freq,     nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      Kokkos::realloc(nurates_nf_freq,     nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      Kokkos::realloc(nurates_f_freq,      nmb, nspecies, nfreq, ncells3, ncells2, ncells1);
      if (nurates_params.use_partial_equilibrium) {
        Kokkos::realloc(nurates_kpb_1, nmb, nspecies, ncells3, ncells2, ncells1);
        Kokkos::deep_copy(nurates_kpb_1, -1.0);
      }
      int nwork = NURATES_MF_WORK_SIZE(nfreq, prgeo->nangles);
      Kokkos::realloc(nurates_mf_work, nmb, nwork, ncells3, ncells2, ncells1);
    }
  }
#endif
  if (beam_source) {
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(beam_mask,nmb,nspecies*nfreq*prgeo->nangles,ncells3,ncells2,ncells1);
  }
}

//----------------------------------------------------------------------------------------
// destructor

Radiation::~Radiation() {
  delete pbval_i;
  delete prgeo;
  if (psrc != nullptr) {delete psrc;}
}

} // namespace radiation
