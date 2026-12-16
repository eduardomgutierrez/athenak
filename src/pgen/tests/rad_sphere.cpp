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
//! That holds ray by ray for the discrete ordinates too, so with problem/tol_l1 > 0 the
//! run ends by comparing E = sum_n w_n I_n / (4 pi) with the exact discrete-ordinates
//! value at the cells with r_lo < r < r_hi (outside the sphere, inside the region that
//! is steady by tlim): no angular error enters, only the spatial one.  The pgen exits
//! non-zero if the mean relative error there exceeds tol_l1.

#include <cmath>
#include <cstdlib>
#include <iostream>

#include "athena.hpp"
#include "coordinates/cell_locations.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "globals.hpp"
#include "hydro/hydro.hpp"
#include "eos/eos.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "radiation/radiation.hpp"

namespace {
Real sph_radius_ = 1.0, sph_kappa_ = 0.0, sph_tol_ = 0.0, sph_rlo_ = 1.25, sph_rhi_ = 2.5;

// length of the backward ray x - s n, s > 0, inside the unit-radius sphere
Real Chord(const Real x[3], const Real n[3], Real radius) {
  Real b = x[0]*n[0] + x[1]*n[1] + x[2]*n[2];
  Real c = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] - radius*radius;
  Real disc = b*b - c;
  if (disc <= 0.0) return 0.0;
  Real lo = fmax(b - sqrt(disc), 0.0), hi = b + sqrt(disc);
  return fmax(hi - lo, 0.0);
}

void RadiationSphereCheck(ParameterInput *pin, Mesh *pm) {
  if (sph_tol_ <= 0.0) return;
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *prad = pmbp->prad;
  auto i0 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->i0);
  auto tet = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->tet_c);
  auto tcov = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prad->tetcov_c);
  auto nh = prad->nh_c.h_view;
  auto w = prad->prgeo->solid_angles.h_view;
  auto size = pmbp->pmb->mb_size.h_view;
  auto &indcs = pm->mb_indcs;
  int nang = prad->prgeo->nangles;
  Real err = 0.0, ref = 0.0;
  int ncell = 0;
  for (int m=0; m<pmbp->nmb_thispack; ++m) {
    for (int k=indcs.ks; k<=indcs.ke; ++k) for (int j=indcs.js; j<=indcs.je; ++j)
    for (int i=indcs.is; i<=indcs.ie; ++i) {
      Real x[3] = {CellCenterX(i-indcs.is, indcs.nx1, size(m).x1min, size(m).x1max),
                   CellCenterX(j-indcs.js, indcs.nx2, size(m).x2min, size(m).x2max),
                   CellCenterX(k-indcs.ks, indcs.nx3, size(m).x3min, size(m).x3max)};
      Real r = sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
      if (r < sph_rlo_ || r > sph_rhi_) continue;
      Real e_sim = 0.0, e_ex = 0.0;
      for (int n=0; n<nang; ++n) {
        Real n_0 = 0.0;
        for (int d=0; d<4; ++d) n_0 += tcov(m,d,0,k,j,i)*nh(n,d);
        Real dir[3] = {nh(n,1), nh(n,2), nh(n,3)};
        e_sim += w(n)*i0(m,n,k,j,i)/(tet(m,0,0,k,j,i)*n_0);
        e_ex += w(n)*(1.0 - exp(-sph_kappa_*Chord(x, dir, sph_radius_)));
      }
      // E = sum_n w_n I_n with B = E_eq/(4 pi) = 1/(4 pi)
      e_ex /= 4.0*M_PI;
      err += fabs(e_sim - e_ex);
      ref += e_ex;
      ++ncell;
    }
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &err, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &ref, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &ncell, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  Real l1 = (ref > 0.0) ? err/ref : 1.0;
  if (global_variable::my_rank == 0) {
    std::cout << "### rad_sphere: " << ncell << " cells in " << sph_rlo_ << " < r < "
              << sph_rhi_ << ", L1(E - E_exact S_N)/L1(E_exact) = " << l1
              << "  tol " << sph_tol_ << std::endl;
  }
  if (!(l1 <= sph_tol_)) std::exit(EXIT_FAILURE);
}
}  // namespace

void ProblemGenerator::RadiationSphere(ParameterInput *pin, const bool restart) {
  sph_tol_ = pin->GetOrAddReal("problem", "tol_l1", 0.0);
  sph_rlo_ = pin->GetOrAddReal("problem", "check_rmin", 1.25);
  sph_rhi_ = pin->GetOrAddReal("problem", "check_rmax", 2.5);
  sph_radius_ = pin->GetOrAddReal("problem", "radius", 1.0);
  sph_kappa_ = pin->GetOrAddReal("problem", "rho_scale", 1.0e8)*
               pin->GetReal("radiation", "kappa_a");
  pgen_final_func = RadiationSphereCheck;
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->prad == nullptr || pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "rad_sphere needs <radiation> and <hydro>" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Real radius = sph_radius_;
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
