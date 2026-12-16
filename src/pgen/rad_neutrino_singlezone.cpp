//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_neutrino_singlezone.cpp
//! \brief Kept so that builds with -D PROBLEM=rad_neutrino_singlezone still work.  The
//! test is now the built-in problem generator in pgen/tests/rad_neutrino_singlezone.cpp,
//! selected with <problem>/pgen_name = rad_neutrino_singlezone and no -D PROBLEM.

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  RadNeutrinoSingleZone(pin, restart);
}
