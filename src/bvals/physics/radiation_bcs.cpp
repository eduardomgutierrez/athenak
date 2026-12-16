//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file radiation_bcs.cpp
//  \brief

#include <cstdlib>
#include <iostream>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "radiation/radiation.hpp"

void BCHelperRadiation(MeshBlockPack *ppack, DualArray2D<Real> i_in,
                       DvceArray5D<RadReal> i0,
              int is, int ie, int js, int je, int ks, int ke, int n1, int n2, int n3,
              bool coarse);

//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::RadiationBCs()
//! \brief Apply physical boundary conditions for all Radiation variables on the fine
//         array at faces of the MB which are at the edge of the computational domain.
//         This is applied *after* prolongation (see Radiation::Prolongate /
//         Radiation::ApplyPhysicalBCs), so that the corner ghost zones between a
//         coarse neighbor and a physical boundary -- which are filled by extrapolation
//         from the coarse/fine interface ghosts -- read valid data.
void MeshBoundaryValues::RadiationBCs(MeshBlockPack *ppack, DualArray2D<Real> i_in,
                                      DvceArray5D<RadReal> i0) {
  auto &indcs = ppack->pmesh->mb_indcs;
  int &ng = indcs.ng;

  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int is = indcs.is;
  int ie = indcs.ie;
  int js = indcs.js;
  int je = indcs.je;
  int ks = indcs.ks;
  int ke = indcs.ke;

  BCHelperRadiation(ppack, i_in, i0, is, ie, js, je, ks, ke, n1, n2, n3, false);
}

//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::RadiationBCsCoarse()
//! \brief Apply physical boundary conditions for all Radiation variables on the
//  coarse array.
//  This must be done *before* prolongation so that the prolongation stencil has valid
//  data in the coarse ghost zones that sit at a physical boundary.
void MeshBoundaryValues::RadiationBCsCoarse(MeshBlockPack *ppack, DualArray2D<Real> i_in,
                                            DvceArray5D<RadReal> coarse_i0) {
  auto &indcs = ppack->pmesh->mb_indcs;
  int &ng = indcs.ng;

  int cn1 = indcs.cnx1 + 2*ng;
  int cn2 = (indcs.cnx2 > 1)? (indcs.cnx2 + 2*ng) : 1;
  int cn3 = (indcs.cnx3 > 1)? (indcs.cnx3 + 2*ng) : 1;
  int cis = indcs.cis;
  int cie = indcs.cie;
  int cjs = indcs.cjs;
  int cje = indcs.cje;
  int cks = indcs.cks;
  int cke = indcs.cke;

  BCHelperRadiation(ppack, i_in, coarse_i0, cis, cie, cjs, cje, cks, cke, cn1, cn2, cn3,
                    true);
}

//----------------------------------------------------------------------------------------
//! \fn void BCHelperRadiation
//! \brief Physical boundaries for the intensities.
//!
//! Same meaning as the M1 boundaries (bvals/physics/radiation_m1_bcs.cpp):
//!  - outflow: zero gradient for every ray (M1: zero gradient of E, F, N).
//!  - diode:   zero gradient for rays leaving through the face, I = 0 for rays entering
//!             it (M1: zero gradient with the inward normal flux clipped to zero).
//!  - vacuum:  nothing outside, I = 0 for every ray (M1: E = N = floor, F = 0).
//! A zero-gradient ghost for an entering ray feeds the boundary cell its own value, so
//! whatever travels inward at the edge never decays and the box fills with radiation;
//! that is why neither diode nor vacuum may copy entering rays.
//! Direction is the sign of the face transport speed the flux kernel upwinds on,
//! sum_d tet_d?_x?f(d) nh_c(n,d), read at the boundary face of the fine tetrad (for the
//! coarse array, at the fine face covering the same transverse position).  The
//! transverse position is clamped to the interior: geometry = adm fills the face
//! tetrads on interior faces only, so edge/corner ghost rows would otherwise read
//! unset values (and diode would silently degrade to a copy there).

void BCHelperRadiation(MeshBlockPack *ppack, DualArray2D<Real> i_in,
                       DvceArray5D<RadReal> i0,
              int is, int ie, int js, int je, int ks, int ke, int n1, int n2, int n3,
              bool coarse) {
  // loop over all MeshBlocks in this MeshBlockPack
  auto &pm = ppack->pmesh;
  int &ng = ppack->pmesh->mb_indcs.ng;
  auto &mb_bcs = ppack->pmb->mb_bcs;

  int nvar = i0.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR
  int nmb = ppack->nmb_thispack;

  // ray directions at the boundary faces, from the fine tetrad
  auto *prad = ppack->prad;
  int nang = prad->prgeo->nangles;
  auto nh_c_ = prad->nh_c;
  auto t1d1 = prad->tet_d1_x1f;
  auto t2d2 = prad->tet_d2_x2f;
  auto t3d3 = prad->tet_d3_x3f;
  auto &fi = pm->mb_indcs;
  int fis = fi.is, fie = fi.ie, fjs = fi.js, fje = fi.je, fks = fi.ks, fke = fi.ke;
  bool crs = coarse;
  // interior fine index at the same transverse position as array index c
  auto fine_idx = [=] KOKKOS_FUNCTION (int c, int cs, int fs, int fe) {
    int f = crs ? (fs + 2*(c - cs)) : c;
    return (f < fs) ? fs : ((f > fe) ? fe : f);
  };

  // only apply BCs if not periodic
  if (pm->mesh_bcs[BoundaryFace::inner_x1] != BoundaryFlag::periodic) {
    par_for("radiationbc_x1", DevExeSpace(), 0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int n, int k, int j) {
      int iang = n % nang;
      int jf = fine_idx(j, js, fjs, fje), kf = fine_idx(k, ks, fks, fke);
      // apply physical boundaries to inner_x1
      switch (mb_bcs.d_view(m,BoundaryFace::inner_x1)) {
        case BoundaryFlag::vacuum:
          for (int g=0; g<ng; ++g) {
            i0(m,n,k,j,is-g-1) = 0.0;
          }
          break;
        case BoundaryFlag::diode: {
          Real v = 0.0;
          for (int d=0; d<4; ++d) v += t1d1(m,d,kf,jf,fis)*nh_c_.d_view(iang,d);
          for (int i=0; i<ng; ++i) {
            i0(m,n,k,j,is-i-1) = (v > 0.0) ? 0.0 : i0(m,n,k,j,is);
          }
          break;
        }
        case BoundaryFlag::outflow:
          for (int i=0; i<ng; ++i) {
            i0(m,n,k,j,is-i-1) = i0(m,n,k,j,is);
          }
          break;
        case BoundaryFlag::inflow:
          for (int i=0; i<ng; ++i) {
            i0(m,n,k,j,is-i-1) = i_in.d_view(n,BoundaryFace::inner_x1);
          }
          break;
        default:
          break;
      }

      // apply physical boundaries to outer_x1
      switch (mb_bcs.d_view(m,BoundaryFace::outer_x1)) {
        case BoundaryFlag::vacuum:
          for (int g=0; g<ng; ++g) {
            i0(m,n,k,j,ie+g+1) = 0.0;
          }
          break;
        case BoundaryFlag::diode: {
          Real v = 0.0;
          for (int d=0; d<4; ++d) v += t1d1(m,d,kf,jf,fie+1)*nh_c_.d_view(iang,d);
          for (int i=0; i<ng; ++i) {
            i0(m,n,k,j,ie+i+1) = (v < 0.0) ? 0.0 : i0(m,n,k,j,ie);
          }
          break;
        }
        case BoundaryFlag::outflow:
          for (int i=0; i<ng; ++i) {
            i0(m,n,k,j,ie+i+1) = i0(m,n,k,j,ie);
          }
          break;
        case BoundaryFlag::inflow:
          for (int i=0; i<ng; ++i) {
            i0(m,n,k,j,ie+i+1) = i_in.d_view(n,BoundaryFace::outer_x1);
          }
          break;
        default:
          break;
      }
    });
  }
  if (pm->one_d) return;

  // only apply BCs if not periodic
  if (pm->mesh_bcs[BoundaryFace::inner_x2] != BoundaryFlag::periodic) {
    par_for("radiationbc_x2", DevExeSpace(), 0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int k, int i) {
      int iang = n % nang;
      int i_f = fine_idx(i, is, fis, fie), kf = fine_idx(k, ks, fks, fke);
      // apply physical boundaries to inner_x2
      switch (mb_bcs.d_view(m,BoundaryFace::inner_x2)) {
        case BoundaryFlag::vacuum:
          for (int g=0; g<ng; ++g) {
            i0(m,n,k,js-g-1,i) = 0.0;
          }
          break;
        case BoundaryFlag::diode: {
          Real v = 0.0;
          for (int d=0; d<4; ++d) v += t2d2(m,d,kf,fjs,i_f)*nh_c_.d_view(iang,d);
          for (int j=0; j<ng; ++j) {
            i0(m,n,k,js-j-1,i) = (v > 0.0) ? 0.0 : i0(m,n,k,js,i);
          }
          break;
        }
        case BoundaryFlag::outflow:
          for (int j=0; j<ng; ++j) {
            i0(m,n,k,js-j-1,i) = i0(m,n,k,js,i);
          }
          break;
        case BoundaryFlag::inflow:
          for (int j=0; j<ng; ++j) {
            i0(m,n,k,js-j-1,i) = i_in.d_view(n,BoundaryFace::inner_x2);
          }
          break;
        default:
          break;
      }

      // apply physical boundaries to outer_x2
      switch (mb_bcs.d_view(m,BoundaryFace::outer_x2)) {
        case BoundaryFlag::vacuum:
          for (int g=0; g<ng; ++g) {
            i0(m,n,k,je+g+1,i) = 0.0;
          }
          break;
        case BoundaryFlag::diode: {
          Real v = 0.0;
          for (int d=0; d<4; ++d) v += t2d2(m,d,kf,fje+1,i_f)*nh_c_.d_view(iang,d);
          for (int j=0; j<ng; ++j) {
            i0(m,n,k,je+j+1,i) = (v < 0.0) ? 0.0 : i0(m,n,k,je,i);
          }
          break;
        }
        case BoundaryFlag::outflow:
          for (int j=0; j<ng; ++j) {
            i0(m,n,k,je+j+1,i) = i0(m,n,k,je,i);
          }
          break;
        case BoundaryFlag::inflow:
          for (int j=0; j<ng; ++j) {
            i0(m,n,k,je+j+1,i) = i_in.d_view(n,BoundaryFace::outer_x2);
          }
          break;
        default:
          break;
      }
    });
  }
  if (pm->two_d) return;

  // only apply BCs if not periodic
  if (pm->mesh_bcs[BoundaryFace::inner_x3] == BoundaryFlag::periodic) return;
  par_for("radiationbc_x3", DevExeSpace(), 0,(nmb-1),0,(nvar-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int n, int j, int i) {
    int iang = n % nang;
    int i_f = fine_idx(i, is, fis, fie), jf = fine_idx(j, js, fjs, fje);
    // apply physical boundaries to inner_x3
    switch (mb_bcs.d_view(m,BoundaryFace::inner_x3)) {
      case BoundaryFlag::vacuum:
        for (int g=0; g<ng; ++g) {
          i0(m,n,ks-g-1,j,i) = 0.0;
        }
        break;
      case BoundaryFlag::diode: {
        Real v = 0.0;
        for (int d=0; d<4; ++d) v += t3d3(m,d,fks,jf,i_f)*nh_c_.d_view(iang,d);
        for (int k=0; k<ng; ++k) {
          i0(m,n,ks-k-1,j,i) = (v > 0.0) ? 0.0 : i0(m,n,ks,j,i);
        }
        break;
      }
      case BoundaryFlag::outflow:
        for (int k=0; k<ng; ++k) {
          i0(m,n,ks-k-1,j,i) = i0(m,n,ks,j,i);
        }
        break;
      case BoundaryFlag::inflow:
        for (int k=0; k<ng; ++k) {
          i0(m,n,ks-k-1,j,i) = i_in.d_view(n,BoundaryFace::inner_x3);
        }
        break;
      default:
        break;
    }

    // apply physical boundaries to outer_x3
    switch (mb_bcs.d_view(m,BoundaryFace::outer_x3)) {
      case BoundaryFlag::vacuum:
        for (int g=0; g<ng; ++g) {
          i0(m,n,ke+g+1,j,i) = 0.0;
        }
        break;
      case BoundaryFlag::diode: {
        Real v = 0.0;
        for (int d=0; d<4; ++d) v += t3d3(m,d,fke+1,jf,i_f)*nh_c_.d_view(iang,d);
        for (int k=0; k<ng; ++k) {
          i0(m,n,ke+k+1,j,i) = (v < 0.0) ? 0.0 : i0(m,n,ke,j,i);
        }
        break;
      }
      case BoundaryFlag::outflow:
        for (int k=0; k<ng; ++k) {
          i0(m,n,ke+k+1,j,i) = i0(m,n,ke,j,i);
        }
        break;
      case BoundaryFlag::inflow:
        for (int k=0; k<ng; ++k) {
          i0(m,n,ke+k+1,j,i) = i_in.d_view(n,BoundaryFace::outer_x3);
        }
        break;
      default:
        break;
    }
  });

  return;
}
