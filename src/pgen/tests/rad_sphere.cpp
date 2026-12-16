//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_sphere.cpp
//! \brief Homogeneous radiating sphere (Smit, Cernohorsky & Dullemond 1997) for the grey
//! discrete-ordinates solver, set up to match rad_m1_spheretest: a sphere of radius R
//! with absorption opacity kappa_a*frac and emissivity kappa_a*frac*E_eq, frac being the
//! cell's volume fraction inside the sphere (nsub^3 sub-samples), E_eq = arad T^4 = 1,
//! vacuum outside.  The fluid is fixed; its density is scaled up by rho_scale (and
//! kappa_a down by the same factor) so the matter heat capacity pins T = 1.
//! Steady state: I(r,mu) = B (1 - exp(-kappa s)), s the chord length inside the sphere.

#include <cmath>
#include <iostream>

#include "athena.hpp"
#include "coordinates/cell_locations.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "hydro/hydro.hpp"
#include "eos/eos.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "radiation/radiation.hpp"

void ProblemGenerator::RadiationSphere(ParameterInput *pin, const bool restart) {
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->prad == nullptr || pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "rad_sphere needs <radiation> and <hydro>" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Real radius = pin->GetOrAddReal("problem", "radius", 1.0);
  Real rho_scale = pin->GetOrAddReal("problem", "rho_scale", 1.0e8);
  Real rho_out = pin->GetOrAddReal("problem", "rho_out", 1.0e-4);
  int nsub = pin->GetOrAddInteger("problem", "nsub", 10);

  auto &indcs = pmy_mesh_->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nmb1 = pmbp->nmb_thispack - 1;
  auto &size = pmbp->pmb->mb_size;

  // fixed fluid: rho = rho_scale*frac (floored), T = p/rho = 1 everywhere; the IEN
  // primitive is the internal energy density, e = p/(gamma-1)
  auto &w0 = pmbp->phydro->w0;
  Real gm1 = pmbp->phydro->peos->eos_data.gamma - 1.0;
  par_for("rad_sphere_fluid", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real dx = size.d_view(m).dx1, dy = size.d_view(m).dx2, dz = size.d_view(m).dx3;
    Real x = CellCenterX(i-is, indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real y = CellCenterX(j-js, indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real z = CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    int inside = 0, count = 0;
    for (int a=0; a<nsub; ++a) {
      Real xs = (x - 0.5*dx) + (a + 0.5)*dx/nsub;
      for (int b=0; b<nsub; ++b) {
        Real ys = (y - 0.5*dy) + (b + 0.5)*dy/nsub;
        for (int c=0; c<nsub; ++c) {
          Real zs = (z - 0.5*dz) + (c + 0.5)*dz/nsub;
          ++count;
          if (xs*xs + ys*ys + zs*zs <= radius*radius) ++inside;
        }
      }
    }
    Real frac = static_cast<Real>(inside)/static_cast<Real>(count);
    Real rho = fmax(rho_scale*frac, rho_out);
    w0(m,IDN,k,j,i) = rho;
    w0(m,IVX,k,j,i) = 0.0;
    w0(m,IVY,k,j,i) = 0.0;
    w0(m,IVZ,k,j,i) = 0.0;
    w0(m,IEN,k,j,i) = rho/gm1;   // T = p/rho = 1
  });
  auto &u0 = pmbp->phydro->u0;
  pmbp->phydro->peos->PrimToCons(w0, u0, 0, n1-1, 0, n2-1, 0, n3-1);

  // start empty
  auto &i0 = pmbp->prad->i0;
  int nvar = i0.extent_int(1);
  par_for("rad_sphere_i0", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    i0(m,n,k,j,i) = 0.0;
  });
  return;
}
