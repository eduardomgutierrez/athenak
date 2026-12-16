//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_fluxes.cpp
//  \brief Calculate 3D fluxes for radiation

#include <float.h>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "radiation.hpp"
#include "radiation_multi_freq.hpp"
#include "radiation_adm_geometry.hpp"
#include "reconstruct/plm.hpp"
#include "reconstruct/ppm.hpp"
#include "reconstruct/wenoz.hpp"
#include "reconstruct/teno.hpp"

namespace radiation {
//----------------------------------------------------------------------------------------
//! \fn  void Radiation::CalculateFluxes
//! \brief Compute radiation fluxes

TaskStatus Radiation::CalculateFluxes(Driver *pdriver, int stage) {
  RegionIndcs &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &ie = indcs.ie;
  int &js = indcs.js, &je = indcs.je;
  int &ks = indcs.ks, &ke = indcs.ke;
  int &nfrq = nfreq;
  int &nang  = prgeo->nangles;
  int &nsp   = nspecies;
  int nang1 = nang - 1;
  int nfreq1 = nfrq - 1;
  int nfr_ang1 = nsp*nfrq*nang - 1;
  int nmb1 = pmy_pack->nmb_thispack - 1;

  const auto &recon_method_ = recon_method;

  auto &i0_ = i0;
  auto &nh_c_ = nh_c;
  auto &tet_c_ = tet_c;
  bool adm_ = use_adm_geometry;
  auto &sqg_ = sqrt_detg_c;

  //--------------------------------------------------------------------------------------
  // i-direction

  auto &t1d1 = tet_d1_x1f;
  auto &flx1 = iflx.x1f;
  auto &sqrt_detg_x1f_ = sqrt_detg_x1f;
  par_for("rflux_x1",DevExeSpace(),0,nmb1,0,nfr_ang1,ks,ke,js,je,is,ie+1,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    // compute species, frequency, and angle indices
    int isp, ifr, iang;
    getSpecFreqAngIndices(n, nfrq, nang, isp, ifr, iang);

    // calculate n^1 (hence determining upwinding direction)
    Real n1 = t1d1(m,0,k,j,i)*nh_c_.d_view(iang,0) + t1d1(m,1,k,j,i)*nh_c_.d_view(iang,1)
            + t1d1(m,2,k,j,i)*nh_c_.d_view(iang,2) + t1d1(m,3,k,j,i)*nh_c_.d_view(iang,3);

    // convert to primitive n_0 I
    Real iim1, iicc, iim2, iip1, iim3, iip2;
    iim1 = i0_(m,n,k,j,i-1)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j,i-1);
    iicc = i0_(m,n,k,j,i  )/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j,i  );
    if (recon_method_ > 0) {
      iim2 = i0_(m,n,k,j,i-2)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j,i-2);
      iip1 = i0_(m,n,k,j,i+1)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j,i+1);
    }
    if (recon_method_ > 1) {
      iim3 = i0_(m,n,k,j,i-3)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j,i-3);
      iip2 = i0_(m,n,k,j,i+2)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j,i+2);
    }

    // reconstruct primitive intensity
    Real iiu, scr;
    switch (recon_method_) {
      case ReconstructionMethod::dc:
        if (n1 > 0.0) iiu = iim1;
        else          iiu = iicc;
        break;
      case ReconstructionMethod::plm:
        if (n1 > 0.0) PLM(iim2, iim1, iicc, iiu, scr);
        else          PLM(iim1, iicc, iip1, scr, iiu);
        break;
      case ReconstructionMethod::ppm4:
        if (n1 > 0.0) PPM4(iim3, iim2, iim1, iicc, iip1, iiu, scr);
        else          PPM4(iim2, iim1, iicc, iip1, iip2, scr, iiu);
        break;
      case ReconstructionMethod::ppmx:
        if (n1 > 0.0) PPMX(iim3, iim2, iim1, iicc, iip1, iiu, scr);
        else          PPMX(iim2, iim1, iicc, iip1, iip2, scr, iiu);
        break;
      case ReconstructionMethod::wenoz:
        if (n1 > 0.0) WENOZ(iim3, iim2, iim1, iicc, iip1, iiu, scr);
        else          WENOZ(iim2, iim1, iicc, iip1, iip2, scr, iiu);
        break;
      case ReconstructionMethod::teno:
        if (n1 > 0.0) TENO(iim3, iim2, iim1, iicc, iip1, iiu, scr);
        else          TENO(iim2, iim1, iicc, iip1, iip2, scr, iiu);
        break;
      default:
        break;
    }

    // compute x1flux
    flx1(m,n,k,j,i) = (adm_ ? sqrt_detg_x1f_(m,k,j,i) : 1.0)*n1*iiu;
  });

  //--------------------------------------------------------------------------------------
  // j-direction

  if (pmy_pack->pmesh->multi_d) {
    auto &t2d2 = tet_d2_x2f;
    auto &flx2 = iflx.x2f;
    auto &sqrt_detg_x2f_ = sqrt_detg_x2f;
    par_for("rflux_x2",DevExeSpace(),0,nmb1,0,nfr_ang1,ks,ke,js,je+1,is,ie,
    KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
      // compute species, frequency, and angle indices
      int isp, ifr, iang;
      getSpecFreqAngIndices(n, nfrq, nang, isp, ifr, iang);

      // calculate n^2 (hence determining upwinding direction)
      Real n2 = t2d2(m,0,k,j,i)*nh_c_.d_view(iang,0) + t2d2(m,1,k,j,i)*nh_c_.d_view(iang,1)
              + t2d2(m,2,k,j,i)*nh_c_.d_view(iang,2) + t2d2(m,3,k,j,i)*nh_c_.d_view(iang,3);

      // convert to primitive n_0 I
      Real iim1, iicc, iim2, iip1, iim3, iip2;
      iim1 = i0_(m,n,k,j-1,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j-1,i);
      iicc = i0_(m,n,k,j  ,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j  ,i);
      if (recon_method_ > 0) {
        iim2 = i0_(m,n,k,j-2,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j-2,i);
        iip1 = i0_(m,n,k,j+1,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j+1,i);
      }
      if (recon_method_ > 1) {
        iim3 = i0_(m,n,k,j-3,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j-3,i);
        iip2 = i0_(m,n,k,j+2,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k,j+2,i);
      }

      // reconstruct primitive intensity
      Real iiu, scr;
      switch (recon_method_) {
        case ReconstructionMethod::dc:
          if (n2 > 0.0) iiu = iim1;
          else          iiu = iicc;
          break;
        case ReconstructionMethod::plm:
          if (n2 > 0.0) PLM(iim2, iim1, iicc, iiu, scr);
          else          PLM(iim1, iicc, iip1, scr, iiu);
          break;
        case ReconstructionMethod::ppm4:
          if (n2 > 0.0) PPM4(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          PPM4(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        case ReconstructionMethod::ppmx:
          if (n2 > 0.0) PPMX(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          PPMX(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        case ReconstructionMethod::wenoz:
          if (n2 > 0.0) WENOZ(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          WENOZ(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        case ReconstructionMethod::teno:
          if (n2 > 0.0) TENO(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          TENO(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        default:
          break;
      }

      // compute x2flux
      flx2(m,n,k,j,i) = (adm_ ? sqrt_detg_x2f_(m,k,j,i) : 1.0)*n2*iiu;
    });
  }

  //--------------------------------------------------------------------------------------
  // k-direction. Note order of k,j loops switched

  if (pmy_pack->pmesh->three_d) {
    auto &t3d3 = tet_d3_x3f;
    auto &flx3 = iflx.x3f;
    auto &sqrt_detg_x3f_ = sqrt_detg_x3f;
    par_for("rflux_x3",DevExeSpace(),0,nmb1,0,nfr_ang1,ks,ke+1,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
      // compute species, frequency, and angle indices
      int isp, ifr, iang;
      getSpecFreqAngIndices(n, nfrq, nang, isp, ifr, iang);

      // calculate n^3 (hence determining upwinding direction)
      Real n3 = t3d3(m,0,k,j,i)*nh_c_.d_view(iang,0) + t3d3(m,1,k,j,i)*nh_c_.d_view(iang,1)
              + t3d3(m,2,k,j,i)*nh_c_.d_view(iang,2) + t3d3(m,3,k,j,i)*nh_c_.d_view(iang,3);

      // convert to primitive n_0 I
      Real iim1, iicc, iim2, iip1, iim3, iip2;
      iim1 = i0_(m,n,k-1,j,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k-1,j,i);
      iicc = i0_(m,n,k  ,j,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k  ,j,i);
      if (recon_method_ > 0) {
        iim2 = i0_(m,n,k-2,j,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k-2,j,i);
        iip1 = i0_(m,n,k+1,j,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k+1,j,i);
      }
      if (recon_method_ > 1) {
        iim3 = i0_(m,n,k-3,j,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k-3,j,i);
        iip2 = i0_(m,n,k+2,j,i)/PrimitiveNorm(adm_,sqg_,tet_c_,m,k+2,j,i);
      }

      // reconstruct primitive intensity
      Real iiu, scr;
      switch (recon_method_) {
        case ReconstructionMethod::dc:
          if (n3 > 0.0) iiu = iim1;
          else          iiu = iicc;
          break;
        case ReconstructionMethod::plm:
          if (n3 > 0.0) PLM(iim2, iim1, iicc, iiu, scr);
          else          PLM(iim1, iicc, iip1, scr, iiu);
          break;
        case ReconstructionMethod::ppm4:
          if (n3 > 0.0) PPM4(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          PPM4(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        case ReconstructionMethod::ppmx:
          if (n3 > 0.0) PPMX(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          PPMX(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        case ReconstructionMethod::wenoz:
          if (n3 > 0.0) WENOZ(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          WENOZ(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        case ReconstructionMethod::teno:
          if (n3 > 0.0) TENO(iim3, iim2, iim1, iicc, iip1, iiu, scr);
          else          TENO(iim2, iim1, iicc, iip1, iip2, scr, iiu);
          break;
        default:
          break;
      }

      // compute x3flux
      flx3(m,n,k,j,i) = (adm_ ? sqrt_detg_x3f_(m,k,j,i) : 1.0)*n3*iiu;
    });
  }

  //--------------------------------------------------------------------------------------
  // Angular Fluxes

  if (angular_fluxes) {
    auto &numn = prgeo->num_neighbors;
    auto &indn = prgeo->ind_neighbors;
    auto &arcl = prgeo->arc_lengths;
    auto &solid_angles_ = prgeo->solid_angles;

    auto &na_ = na;
    auto &divfa_ = divfa;

    par_for("rflux_angular",DevExeSpace(),0,nmb1,0,nfr_ang1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
      // compute species, frequency, and angle indices
      int isp, ifr, iang;
      getSpecFreqAngIndices(n, nfrq, nang, isp, ifr, iang);
      // compute angular fluxes
      Real divfa_tmp = 0.0;
      Real tet_c_tmp = tet_c_(m,0,0,k,j,i);
      Real solid_angles_tmp = solid_angles_.d_view(iang);
      Real i0_n = i0_(m,n,k,j,i);
      for (int nb=0; nb<numn.d_view(iang); ++nb) {
        Real na_tmp = na_(m,iang,k,j,i,nb);
        // ADM drift is a coordinate-time angular velocity, so it advects U=sqrt(gamma) I
      // itself; CKS advects the invariant primitive U/k^0.
      Real flx_edge = adm_ ? na_tmp : na_tmp/tet_c_tmp;
        if (na_tmp < 0.0) {
          int n_neighbor =
              getSpecFreqAngIndex(isp, ifr, indn.d_view(iang,nb), nfrq, nang);
          flx_edge *= i0_(m,n_neighbor,k,j,i);
        } else {
          flx_edge *= i0_n;
        }
        divfa_tmp += (arcl.d_view(iang,nb)*flx_edge/solid_angles_tmp);
      }
      divfa_(m,n,k,j,i) = divfa_tmp;
    });
  }

  // Frequency Fluxes
  if (freq_fluxes && use_nurates) {
    NeutrinoFreqFluxes();
  } else if (freq_fluxes) {
    auto &size  = pmy_pack->pmb->mb_size;
    auto &coord = pmy_pack->pcoord->coord_data;
    bool &flat = coord.is_minkowski;
    Real &spin = coord.bh_spin;
    auto &tetcov_c_ = tetcov_c;
    auto &norm_to_tet_ = norm_to_tet;

    bool &is_hydro_enabled_ = is_hydro_enabled;
    bool &is_mhd_enabled_ = is_mhd_enabled;

    Real &arad_ = arad;
    auto &divfa_ = divfa;
    auto &nu_tet = freq_grid;
    auto &nnu_coeff_ = nnu_coeff;
    // The upwind frequency flux is invariant under a rescaling of nu (nnu_f ~ nu
    // and inu ~ 1/nu), but the blackbody tail below is not: it needs a code-unit
    // energy to pair with arad.  nu_grid_to_code is 1 except for nurates
    // neutrinos, whose grid is in MeV.
    Real nu_to_code_ = nu_grid_to_code;

    int order_freq_fluxes = 0;
    int nsp_ang1 = nsp*nang - 1;
    if (!angular_fluxes) Kokkos::deep_copy(divfa_, 0);

    par_for("rflux_freq",DevExeSpace(),0,nmb1,0,nsp_ang1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int sa, int k, int j, int i) {
      int isp  = sa / nang;
      int iang = sa - isp*nang;

      // extract spatial position
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

      // compute metric and inverse
      Real glower[4][4], gupper[4][4];
      ComputeMetricAndInverse(x1v,x2v,x3v,flat,spin,glower,gupper);
      Real alpha = sqrt(-1.0/gupper[0][0]);

      // normal velocities
      Real wvx=0, wvy=0, wvz=0;
      if (is_hydro_enabled_) {
        wvx = pmy_pack->phydro->w0(m,IVX,k,j,i);
        wvy = pmy_pack->phydro->w0(m,IVY,k,j,i);
        wvz = pmy_pack->phydro->w0(m,IVZ,k,j,i);
      } else if (is_mhd_enabled_) {
        wvx = pmy_pack->pmhd->w0(m,IVX,k,j,i);
        wvy = pmy_pack->pmhd->w0(m,IVY,k,j,i);
        wvz = pmy_pack->pmhd->w0(m,IVZ,k,j,i);
      }

      // Lorentz factor
      Real q = glower[1][1]*wvx*wvx + 2.0*glower[1][2]*wvx*wvy + 2.0*glower[1][3]*wvx*wvz
             + glower[2][2]*wvy*wvy + 2.0*glower[2][3]*wvy*wvz
             + glower[3][3]*wvz*wvz;
      Real gamma = sqrt(1.0 + q);
      Real u0 = gamma/alpha;

      // compute fluid velocity in tetrad frame
      Real u_tet[4];
      u_tet[0] = (norm_to_tet_(m,0,0,k,j,i)*gamma + norm_to_tet_(m,0,1,k,j,i)*wvx +
                  norm_to_tet_(m,0,2,k,j,i)*wvy   + norm_to_tet_(m,0,3,k,j,i)*wvz);
      u_tet[1] = (norm_to_tet_(m,1,0,k,j,i)*gamma + norm_to_tet_(m,1,1,k,j,i)*wvx +
                  norm_to_tet_(m,1,2,k,j,i)*wvy   + norm_to_tet_(m,1,3,k,j,i)*wvz);
      u_tet[2] = (norm_to_tet_(m,2,0,k,j,i)*gamma + norm_to_tet_(m,2,1,k,j,i)*wvx +
                  norm_to_tet_(m,2,2,k,j,i)*wvy   + norm_to_tet_(m,2,3,k,j,i)*wvz);
      u_tet[3] = (norm_to_tet_(m,3,0,k,j,i)*gamma + norm_to_tet_(m,3,1,k,j,i)*wvx +
                  norm_to_tet_(m,3,2,k,j,i)*wvy   + norm_to_tet_(m,3,3,k,j,i)*wvz);

      Real n0_cm = (u_tet[0]*nh_c_.d_view(iang,0) - u_tet[1]*nh_c_.d_view(iang,1)
                  - u_tet[2]*nh_c_.d_view(iang,2) - u_tet[3]*nh_c_.d_view(iang,3));

      // coordinate component n^0
      Real n0 = tet_c_(m,0,0,k,j,i);

      // coordinate-frame normal components
      Real n_0 = tetcov_c_(m,0,0,k,j,i)*nh_c_.d_view(iang,0) + tetcov_c_(m,1,0,k,j,i)*nh_c_.d_view(iang,1)
               + tetcov_c_(m,2,0,k,j,i)*nh_c_.d_view(iang,2) + tetcov_c_(m,3,0,k,j,i)*nh_c_.d_view(iang,3);

      // estimate inu at nu_tet[nfreq-1] assuming blackbody tail
      int sp_off = isp*nfrq*nang;  // species offset into combined index
      Real &nu_e = nu_tet(nfreq1);
      Real nu_e_code = nu_e*nu_to_code_;
      int ne = sp_off + getFreqAngIndex(nfreq1, iang, nang);
      Real ir_cm_star_e = SQR(SQR(n0_cm))*i0_(m,ne,k,j,i)/(n0*n_0);
      Real teff = GetEffTemperature(ir_cm_star_e, n0_cm*nu_e_code, arad_);
      // BBSpectrum is per unit code frequency; the extra factor puts inu_e on the
      // same per-unit-nu_tet footing as the inu_* built from i0_/(nu_f-nu_fm1)
      Real inu_e = fmax(BBSpectrum(n0_cm*nu_e_code, teff, arad_)/(4*M_PI)
                        /SQR(SQR(n0_cm)), 0.0)*nu_to_code_;

      // note: flux through nu_tet[0] is simply 0
      // compute flux at frequency faces from ifr=1 to ifr=nfreq-1
      // each bin is stored once, (d_b + F_{b-1/2}) - F_{b+1/2} held in Real between
      // the two faces: the same operations as two += in fp64, one rounding in fp32
      Real carry = divfa_(m,sp_off + getFreqAngIndex(0, iang, nang),k,j,i);
      for (int ifr=1; ifr <= nfreq1; ++ifr) {
        Real &nu_fm1 = nu_tet(ifr-1);
        Real &nu_f   = nu_tet(ifr);
        int nf = sp_off + getFreqAngIndex(ifr, iang, nang);
        int nfm1 = sp_off + getFreqAngIndex(ifr-1, iang, nang);
        Real inu_fm1h = i0_(m,nfm1,k,j,i)/(n0*n_0)/(nu_f-nu_fm1);
        Real nu_fm1h = (nu_f + nu_fm1) / 2;

        // zeroth-order upwind (default)
        // left state
        Real inu_l = inu_fm1h; // default: order=0
        // right state
        Real inu_r = inu_e; // right boundary
        if (ifr < nfreq1) {
          // ifr <= nfreq - 2
          Real &nu_fp1 = nu_tet(ifr+1);
          Real inu_fp1h = i0_(m,nf,k,j,i)/(n0*n_0)/(nu_fp1-nu_f);
          inu_r = inu_fp1h; // defaul: order=0
        } // endif (ifr < nfreq1)

        // second-order upwind (PLM, optional)
        if ((order_freq_fluxes == 2) && (ifr < nfreq1)) { // 1 <= ifr <= nfreq-2
          Real &nu_fp1 = nu_tet(ifr+1);
          Real inu_fp1h = i0_(m,nf,k,j,i)/(n0*n_0)/(nu_fp1-nu_f);
          Real nu_fp1h = (nu_fp1 + nu_f) / 2;

          // boundaries
          int boundary = 0;
          if (ifr == 1) boundary = 1; // left boundary
          if (ifr == nfreq1-1) boundary = 2; // right boundary

          // left extension
          Real nu_fm3h = -1, inu_fm3h = -1;
          if (ifr > 1) {
            Real &nu_fm2 = nu_tet(ifr-2);
            Real nu_fm3h = (nu_fm1 + nu_fm2) / 2;
            int nfm2 = sp_off + getFreqAngIndex(ifr-2, iang, nang);
            inu_fm3h = i0_(m,nfm2,k,j,i)/(n0*n_0)/(nu_fm1-nu_fm2);
            nu_fm3h = (nu_fm1 + nu_fm2) / 2;
          } // endif (ifr > 1)

          // right extension
          Real nu_fp3h = -1, inu_fp3h = -1;
          if (ifr < nfreq1-1) {
            Real &nu_fp2 = nu_tet(ifr+2);
            Real nu_fp3h = (nu_fp2 + nu_fp1) / 2;
            int nfp1 = sp_off + getFreqAngIndex(ifr+1, iang, nang);
            inu_fp3h = i0_(m,nfp1,k,j,i)/(n0*n_0)/(nu_fp2-nu_fp1);
            nu_fp3h = (nu_fp2 + nu_fp1) / 2;
          } // endif (ifr < nfreq1-1)

          // compute slopes for left and right states
          Real kl = GetMultiFreqRadSlope(nu_fm3h, nu_fm1, nu_fm1h, nu_f, nu_fp1h,
                                         inu_fm3h, 0, inu_fm1h, inu_e, inu_fp1h,
                                         2, 2, boundary); // PLM + van Leer limiter

          Real kr = GetMultiFreqRadSlope(nu_fm1h, nu_f, nu_fp1h, nu_fp1, nu_fp3h,
                                         inu_fm1h, 0, inu_fp1h, inu_e, inu_fp3h,
                                         2, 2, boundary); // PLM + van Leer limiter

          // compute left and right states
          Real inu_l_plm = inu_fm1h + kl*(nu_f-nu_fm1h);
          Real inu_r_plm = inu_fp1h + kr*(nu_f-nu_fp1h);
          if (inu_l_plm > 0) inu_l = inu_l_plm;
          if (inu_r_plm > 0) inu_r = inu_r_plm;
        } // endif ((order_freq_fluxes == 2) && (ifr < nfreq1))

        // direction
        Real nnu_f = -nu_f * nnu_coeff_(m,iang,k,j,i);

        // upwind flux
        Real flx_f = (nnu_f > 0) ? inu_l : inu_r;
        flx_f *= nnu_f*n_0; // n^nu n_t I

        // divergence
        divfa_(m,nfm1,k,j,i) = carry - flx_f;
        carry = divfa_(m,nf,k,j,i) + flx_f;

      } // endfor 1 <= ifr <= nfreq-1
      divfa_(m,sp_off + getFreqAngIndex(nfreq1, iang, nang),k,j,i) = carry;

    }); // end par_for

  } // endif freq_fluxes

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  void Radiation::NeutrinoFreqFluxes
//! \brief Redshift of the neutrino spectrum between frequency bins, number conserving.
//!
//! Along a ray d ln(nu)/dt = R: R = alpha K_ij s^i s^j - s^i d_i alpha for geometry = adm
//! (adm_geom_rate), and -nnu_coeff/n^0 on the stationary CKS background, the rate the
//! photon kernel above uses.  The number per bin, N_b = i0_b/e_b with e_b the bin's mid
//! energy (the same dN = dE/e_mid the source terms use), is advected in x = ln(nu) at
//! speed R:
//!   dN_b/dt = -(Phi_{b+1/2} - Phi_{b-1/2}),   Phi = R n_face,
//! with n = N/dx the density per unit ln(nu) on the (uniform in x) log grid and n_face
//! the upwind bin's n (freq_flux_order = 1) or its van Leer-limited linear
//! reconstruction (freq_flux_order = 2), and i0_b changes by e_b dN_b.  First order
//! moves <ln nu> at the right speed but widens the spectrum by sigma^2 ~ R dx t,
//! raising <nu> by exp(sigma^2/2): ~20% for sixteen bins over 1-300 MeV after one
//! e-fold, ~6% at second order.  The limiter keeps n_face between neighbouring bins,
//! so the update stays positive under the same CFL; the edge bins are first order.
//! The sum over bins of N changes only through the two grid edges, and in the
//! continuum this is d_t I_nu = -d_nu(nu' I_nu) + (nu'/nu) I_nu: the energy
//! source alpha K_ss - s.da of the grey ADM equation is contained in it, so RKUpdate
//! does not add that source when this runs.
//!
//! The grid ends at nu_min and at the top bin's upper edge, and neutrinos cross both:
//! outflow takes the edge
//! bin's density; inflow extrapolates it: dN/dln(nu) ~ nu^3 below nu_min (the
//! Fermi-Dirac low-energy limit), log-linear from the top two bins above.

void Radiation::NeutrinoFreqFluxes() {
  RegionIndcs &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &ie = indcs.ie;
  int &js = indcs.js, &je = indcs.je;
  int &ks = indcs.ks, &ke = indcs.ke;
  int nfrq = nfreq;
  int nang = prgeo->nangles;
  int nsp_ang1 = nspecies*nang - 1;
  int nmb1 = pmy_pack->nmb_thispack - 1;

  auto &i0_ = i0;
  auto &divfa_ = divfa;
  auto &nu_tet = freq_grid;
  auto &tet_c_ = tet_c;
  auto &nnu_coeff_ = nnu_coeff;
  auto &adm_geom_rate_ = adm_geom_rate;
  bool adm_ = use_adm_geometry;
  bool plm_ = (freq_flux_order == 2);
  if (!angular_fluxes) Kokkos::deep_copy(divfa_, 0);

  par_for("rflux_freq_nu",DevExeSpace(),0,nmb1,0,nsp_ang1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int sa, int k, int j, int i) {
    int isp  = sa / nang;
    int iang = sa - isp*nang;
    int sp_off = isp*nfrq*nang;
    Real rate = adm_ ? adm_geom_rate_(m,iang,k,j,i)
                     : -nnu_coeff_(m,iang,k,j,i)/tet_c_(m,0,0,k,j,i);
    if (rate == 0.0) return;

    // bin b spans [nu_tet(b), nu_tet(b+1)]; the top bin continues the log spacing
    const int nf1 = nfrq - 1;
    const Real nu_top = nu_tet(nf1)*nu_tet(nf1)/nu_tet(nf1-1);
    auto edge = [&](int f) { return (f < nfrq) ? nu_tet(f) : nu_top; };
    // number per unit ln(nu), N_b/dx_b, in i0 units over energy
    auto ndens = [&](int b) {
      Real lo = edge(b), hi = edge(b+1);
      return i0_(m, sp_off + getFreqAngIndex(b, iang, nang), k, j, i)/
             (sqrt(lo*hi)*log(hi/lo));
    };

    // van Leer-limited increment of n across bin b (zero in the edge bins)
    auto slope = [&](int b) {
      if (!plm_ || b <= 0 || b >= nf1) return 0.0;
      Real dm = ndens(b) - ndens(b-1);
      Real dp = ndens(b+1) - ndens(b);
      return (dm*dp > 0.0) ? 2.0*dm*dp/(dm + dp) : 0.0;
    };

    Real flx_lo = 0.0;   // number flux through the lower face of the current bin
    for (int f=0; f<=nfrq; ++f) {
      Real nu_f = edge(f);
      Real vnu = rate;
      Real n_up;
      if (f == 0) {
        Real n0d = ndens(0);
        Real mid0 = sqrt(edge(0)*edge(1));
        n_up = (vnu > 0.0) ? n0d*SQR(nu_f/mid0)*(nu_f/mid0) : n0d;
      } else if (f == nfrq) {
        Real nl = ndens(nf1);
        n_up = nl;
        if (vnu < 0.0) {
          Real nl1 = ndens(nf1-1);
          Real ratio = (nl1 != 0.0) ? nl/nl1 : 0.0;
          Real ml = sqrt(edge(nf1)*edge(nfrq));
          Real ml1 = sqrt(edge(nf1-1)*edge(nf1));
          n_up = (ratio > 0.0 && ratio < 1.0) ?
                 nl*pow(ratio, log(nu_f/ml)/log(ml/ml1)) : ((ratio >= 1.0) ? nl : 0.0);
        }
      } else {
        n_up = (vnu > 0.0) ? ndens(f-1) + 0.5*slope(f-1) : ndens(f) - 0.5*slope(f);
      }
      Real flx = vnu*n_up;
      if (f > 0) {
        int b = f - 1;
        Real e_b = sqrt(edge(b)*edge(b+1));
        divfa_(m, sp_off + getFreqAngIndex(b, iang, nang), k, j, i) += e_b*(flx - flx_lo);
      }
      flx_lo = flx;
    }
  });
  return;
}

} // namespace radiation
