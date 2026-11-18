//! \file bns_nurates_pair_fast.hpp
//  \brief The cached pair kernel of bns_nurates 8cbdce9 (opt_kernels.hpp) and the
//         batched Fermi integrals it needs (functions.hpp), copied verbatim (unused
//         functions left out) because the pinned bns_nurates predates them. Included inside namespace bns_nurates by
//         bns_nurates_ns.hpp.
#ifndef BNS_NURATES_PAIR_FAST_HPP_
#define BNS_NURATES_PAIR_FAST_HPP_
KOKKOS_INLINE_FUNCTION
BS_REAL FDI_p1_ex(const BS_REAL y, const BS_REAL ex_in)
{
    BS_REAL x, ex, t, s;
    BS_REAL fd = 0.;

    x = -Kokkos::fabs(y);

    constexpr BS_REAL A[10] = {1,
                               22189.1070807945062,
                               4915.92700908746777,
                               322.901386168881348,
                               5.9897442965804548,
                               0.00397641173774375092,
                               88756.428323178025,
                               25002.3197546553836,
                               2389.06277237306633,
                               88.376214553692756};
    constexpr BS_REAL B[17] = {
        145.488167182330098,  251.392824471576922,   56.6537141912783024,
        17.9918985363509694,  20.1369115558099802,   7.09659390228556164,
        0.199701180197912643, -0.403173132925886253, 0.0792966701498222697,
        606.0757707716040,    374.1806357435014,     252.1367051536344,
        27.2746245830016,     -61.57766112137513,    -53.72117554363975,
        -25.678454878692950,  -7.1995819520154718};
    constexpr BS_REAL C[2] = {1.64493406684822644, 0.5};
    constexpr BS_REAL half = 0.5;

    if (x < -two)
    {
        ex = ex_in;
        t  = ex * fdi_litconst;

        fd = ex *
             (A[0] -
              ex * (A[1] + t * (A[2] + t * (A[3] + t * (A[4] + t * A[5])))) /
                  (A[6] + t * (A[7] + t * (A[8] + t * (A[9] + t)))));
    }
    else if (x <= zero)
    {
        s = -half * x;
        t = one - s;

        fd =
            (B[0] +
             t * (B[1] +
                  t * (B[2] +
                       t * (B[3] +
                            t * (B[4] +
                                 t * (B[5] +
                                      t * (B[6] + t * (B[7] - t * B[8])))))))) /
            (B[9] +
             s * (B[10] +
                  s * (B[11] +
                       s * (B[12] +
                            s * (B[13] +
                                 s * (B[14] +
                                      s * (B[15] + s * (B[16] - s))))))));
    }
    if (y > zero)
    {
        fd = -fd + C[0] + C[1] * y * y;
    }

    return fd;
}

KOKKOS_INLINE_FUNCTION
BS_REAL FDI_p2_ex(const BS_REAL y, const BS_REAL ex_in)
{
    BS_REAL x, ex, t, s;
    BS_REAL fd = 0.;

    x = -Kokkos::fabs(y);

    constexpr BS_REAL A[8]  = {2,
                               1914.06748184935743,
                               273.085756700981399,
                               8.5861610217850095,
                               0.0161890243763741414,
                               7656.2699273974454,
                               1399.35442210906621,
                               72.929152915475392};
    constexpr BS_REAL B[17] = {
        2711.49678259128843,  1299.85460914884154,  222.606134197895041,
        172.881855215582924,  112.951038040682055,  24.0376482128898634,
        -2.68393549333878715, -2.14077421411719935, 0.326188299771397236,
        2517.1726659917047,   3038.7689794575778,   2541.7823512372631,
        1428.0589853413436,   531.62378035996132,   122.54595216479181,
        8.395768655115050,    -3.9142702096919080};
    constexpr BS_REAL C[2] = {3.28986813369645287, 0.333333333333333333};
    constexpr BS_REAL half = 0.5;

    if (x < -two)
    {
        ex = ex_in;
        t  = ex * fdi_litconst;

        fd = ex * (A[0] - ex * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))) /
                              (A[5] + t * (A[6] + t * (A[7] + t))));
    }
    else if (x <= zero)
    {
        s = -half * x;
        t = one - s;

        fd =
            (B[0] +
             t * (B[1] +
                  t * (B[2] +
                       t * (B[3] +
                            t * (B[4] +
                                 t * (B[5] +
                                      t * (B[6] + t * (B[7] - t * B[8])))))))) /
            (B[9] +
             s * (B[10] +
                  s * (B[11] +
                       s * (B[12] +
                            s * (B[13] +
                                 s * (B[14] +
                                      s * (B[15] + s * (B[16] - s))))))));
    }
    if (y > zero)
    {
        fd = fd + y * (C[0] + C[1] * y * y);
    }

    return fd;
}

KOKKOS_INLINE_FUNCTION
BS_REAL FDI_p3_ex(const BS_REAL y, const BS_REAL ex_in)
{
    BS_REAL x, ex, t, s, y2;
    BS_REAL fd = 0.;

    x = -Kokkos::fabs(y);

    constexpr BS_REAL A[8]  = {6,
                               5121.6401850302408,
                               664.28706260743472,
                               19.0856927562699544,
                               0.0410982603688952131,
                               13657.7071600806539,
                               2136.54222460571183,
                               92.376788603062645};
    constexpr BS_REAL B[15] = {
        7881.24597452900838, 4323.07526636309661, 1260.13125873282465,
        653.359212389160499, 354.630774329461644, 113.373708671587772,
        19.9559488532742796, 1.59407954898394322, 2570.7250703533430,
        2972.7443644211129,  2393.9995533270879,  1259.0724833462608,
        459.86413596901097,  112.60906419590854,  16.468882811659000};
    constexpr BS_REAL C[3] = {11.3643939539669510, 4.93480220054467931, 0.25};
    constexpr BS_REAL half = 0.5;

    if (x < -two)
    {
        ex = ex_in;
        t  = ex * fdi_litconst;

        fd = ex * (A[0] - ex * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))) /
                              (A[5] + t * (A[6] + t * (A[7] + t))));
    }
    else if (x <= zero)
    {
        s = -half * x;
        t = one - s;

        fd = (B[0] +
              t * (B[1] +
                   t * (B[2] +
                        t * (B[3] +
                             t * (B[4] +
                                  t * (B[5] + t * (B[6] + t * B[7]))))))) /
             (B[8] +
              s * (B[9] +
                   s * (B[10] +
                        s * (B[11] +
                             s * (B[12] + s * (B[13] + s * (B[14] + s)))))));
    }
    if (y > zero)
    {
        y2 = y * y;
        fd = -fd + C[0] + y2 * (C[1] + y2 * C[2]);
    }

    return fd;
}

KOKKOS_INLINE_FUNCTION
BS_REAL FDI_p4_ex(const BS_REAL y, const BS_REAL ex_in)
{
    BS_REAL x, ex, t, s, y2;
    BS_REAL fd = 0.;

    x = -Kokkos::fabs(y);

    constexpr BS_REAL A[8]  = {24,
                               18247.2542465629199,
                               2120.56302902849207,
                               54.659507299984584,
                               0.121876197098273914,
                               24329.6723287505678,
                               3261.01909656925521,
                               117.071576489684022};
    constexpr BS_REAL B[15] = {
        33093.9102025608137, 19031.4783357798975, 5431.08357152245897,
        2393.94262931609398, 1268.40017257978070, 418.662172475927160,
        77.4108960876508190, 6.67374311450268357, 2645.4885670047153,
        3236.2237702166948,  2500.5977847175497,  1278.0109577275445,
        448.99020896813485,  105.86020755838874,  15.216887271751039};
    constexpr BS_REAL C[3] = {45.4575758158678040, 6.57973626739290575, 0.2};
    constexpr BS_REAL half = 0.5;

    if (x < -two)
    {
        ex = ex_in;
        t  = ex * fdi_litconst;

        fd = ex * (A[0] - ex * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))) /
                              (A[5] + t * (A[6] + t * (A[7] + t))));
    }
    else if (x <= zero)
    {
        s = -half * x;
        t = one - s;

        fd = (B[0] +
              t * (B[1] +
                   t * (B[2] +
                        t * (B[3] +
                             t * (B[4] +
                                  t * (B[5] + t * (B[6] + t * B[7]))))))) /
             (B[8] +
              s * (B[9] +
                   s * (B[10] +
                        s * (B[11] +
                             s * (B[12] + s * (B[13] + s * (B[14] + s)))))));
    }
    if (y > zero)
    {
        y2 = y * y;
        fd = fd + y * (C[0] + y2 * (C[1] + y2 * C[2]));
    }

    return fd;
}

KOKKOS_INLINE_FUNCTION
BS_REAL FDI_p5_ex(const BS_REAL y, const BS_REAL ex_in)
{
    BS_REAL x, ex, t, s, y2;
    BS_REAL fd = 0.;

    x = -Kokkos::fabs(y);

    constexpr BS_REAL A[8]  = {120,
                               81190.938912603315,
                               8368.4990332049831,
                               190.753830813273698,
                               0.413800735538960261,
                               43301.8340867217726,
                               4977.68099709243407,
                               148.484432990224213};
    constexpr BS_REAL B[15] = {
        159651.547840031111, 96307.2005742063042, 26923.5693307648389,
        9274.54751848368696, 4445.76333033698006, 1461.45267097859337,
        272.164427980501432, 23.6526046298891619, 2522.7839609396783,
        3244.5527999477567,  2403.0532924519756,  1176.7202478443275,
        397.7596246691212,   91.84661231161838,   13.491911254479298};
    constexpr BS_REAL C[4] = {236.532261911384425, 113.643939539669510,
                              8.22467033424113218, 0.166666666666666667};
    constexpr BS_REAL half = 0.5;

    if (x < -two)
    {
        ex = ex_in;
        t  = ex * fdi_litconst;

        fd = ex * (A[0] - ex * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))) /
                              (A[5] + t * (A[6] + t * (A[7] + t))));
    }
    else if (x <= zero)
    {
        s = -half * x;
        t = one - s;

        fd = (B[0] +
              t * (B[1] +
                   t * (B[2] +
                        t * (B[3] +
                             t * (B[4] +
                                  t * (B[5] + t * (B[6] + t * B[7]))))))) /
             (B[8] +
              s * (B[9] +
                   s * (B[10] +
                        s * (B[11] +
                             s * (B[12] + s * (B[13] + s * (B[14] + s)))))));
    }
    if (y > zero)
    {
        y2 = y * y;

        fd = -fd + C[0] + y2 * (C[1] + y2 * (C[2] + y2 * C[3]));
    }

    return fd;
}

/* Fermi-Dirac integrals of several orders at the same argument, sharing exp(-|y|)
 * (bit-identical to the single-order functions) */
KOKKOS_INLINE_FUNCTION
BS_REAL FDIExpArg(const BS_REAL y)
{
    const BS_REAL x = -Kokkos::fabs(y);
    return (x < -two) ? Kokkos::exp(x) : zero;
}

KOKKOS_INLINE_FUNCTION
void FDI_p1to5(const BS_REAL y, BS_REAL* f)
{
    const BS_REAL ex = FDIExpArg(y);
    f[0] = FDI_p1_ex(y, ex); f[1] = FDI_p2_ex(y, ex); f[2] = FDI_p3_ex(y, ex);
    f[3] = FDI_p4_ex(y, ex); f[4] = FDI_p5_ex(y, ex);
}

/* ------------------------------------------------------------------------ */
/* Pair process: FDIs at eta -/+ y depend on one energy only                */
/* ------------------------------------------------------------------------ */

/* Per-node Fermi integrals for the pair kernel. Only F_k(-|a|) is stored
 * (a = eta -/+ y); F_k(a) is rebuilt as in FDI_pk (reflection + polynomial for
 * a > 0), and the reflected value (-1)^k F_k(-a) used when eta > y + z is the
 * stored one. Half the storage of keeping both sets. */
struct PairNodeFDI
{
    BS_REAL am, ap;   // eta - y, eta + y
    BS_REAL nm[5];    // FDI_p{1..5}(-|eta - y|)
    BS_REAL np[5];    // FDI_p{1..5}(-|eta + y|)
};

KOKKOS_INLINE_FUNCTION
void PairNodeFDIFill(const BS_REAL eta, const BS_REAL y, PairNodeFDI* out)
{
    out->am = eta - y;
    out->ap = eta + y;
    BS_REAL f[5];
    FDI_p1to5(-Kokkos::fabs(out->am), f);
    for (int k = 0; k < 5; ++k) out->nm[k] = f[k];
    FDI_p1to5(-Kokkos::fabs(out->ap), f);
    for (int k = 0; k < 5; ++k) out->np[k] = f[k];
}

/* F_k(y) from fd = F_k(-|y|), same arithmetic as the y > 0 branch of FDI_pk */
KOKKOS_INLINE_FUNCTION
BS_REAL FDIFromNegative(const int k, const BS_REAL y, BS_REAL fd)
{
    if (!(y > zero)) return fd;
    const BS_REAL y2 = y * y;
    switch (k)
    {
    case 1: return -fd + 1.64493406684822644 + 0.5 * y * y;
    case 2: return fd + y * (3.28986813369645287 + 0.333333333333333333 * y * y);
    case 3: return -fd + 11.3643939539669510 + y2 * (4.93480220054467931 + y2 * 0.25);
    case 4: return fd + y * (45.4575758158678040 + y2 * (6.57973626739290575 + y2 * 0.2));
    default:
        return -fd + 236.532261911384425 +
               y2 * (113.643939539669510 + y2 * (8.22467033424113218 + y2 * 0.166666666666666667));
    }
}

/* Values used by PairPsiCached: direct F_k(a) or reflected (-1)^k F_k(-a) */
KOKKOS_INLINE_FUNCTION
void PairNodeValues(const PairNodeFDI* N, const bool refl, BS_REAL* m, BS_REAL* p)
{
    for (int k = 0; k < 5; ++k)
    {
        const BS_REAL sg = (k % 2 == 0) ? -1 : 1; // (-1)^(k+1) for order k+1
        m[k] = refl ? sg * N->nm[k] : FDIFromNegative(k + 1, N->am, N->nm[k]);
        p[k] = refl ? sg * N->np[k] : FDIFromNegative(k + 1, N->ap, N->np[k]);
    }
}

/* Low-energy expansion of Psi_0(y, z) to 5th order in (y, z): the O(eta^6)
 * Fermi integrals cancel analytically, leaving derivatives of the logistic
 * function f(eta) = 1/(1+exp(-eta)). */
KOKKOS_INLINE_FUNCTION
BS_REAL PairPsi0Taylor(const BS_REAL y, const BS_REAL z, const BS_REAL p, const BS_REAL q)
{
    const BS_REAL f1 = p, f2 = p * q, f3 = p * (1 - 6 * p), f4 = p * q * (1 - 12 * p);
    const BS_REAL f5 = p * (1 - 30 * p + 120 * p * p);
    const BS_REAL y2 = y * y, z2 = z * z, yz = y * z;
    return 8 * yz * (y + z) *
           (-f1 / 9 + f2 * (y - z) / 36 - f3 * (22 * y2 + 5 * yz + 22 * z2) / 2160 +
            f4 * (y - z) * (8 * y2 + 7 * yz + 8 * z2) / 4320 -
            f5 * (55 * y2 * y2 + 35 * y2 * yz + 77 * yz * yz + 35 * yz * z2 + 55 * z2 * z2) / 151200);
}

/* Same algebra as PairPsi, with per-node FDIs passed in */
KOKKOS_INLINE_FUNCTION
void PairPsiCached(const BS_REAL y, const BS_REAL z, const BS_REAL eta,
                   const BS_REAL FDI_p3_e, const BS_REAL FDI_p4_e,
                   const PairNodeFDI* Yn, const PairNodeFDI* Zn, BS_REAL* psi_out)
{
    constexpr BS_REAL four             = 4;
    constexpr BS_REAL fifteen          = 15;
    constexpr BS_REAL twenty           = 20;
    constexpr BS_REAL forty            = 40;
    constexpr BS_REAL eighty           = 80;
    constexpr BS_REAL onehundredtwenty = 120;
    constexpr BS_REAL twohundred       = 200;

    if (eta - y - z > twohundred)
    {
        psi_out[0] = zero;
        psi_out[1] = zero;
        return;
    }
    constexpr BS_REAL kPairTaylorMax = 0.5;
    if (y + z < kPairTaylorMax)
    {
        const BS_REAL em = Kokkos::exp(-Kokkos::fabs(eta));
        const BS_REAL p  = em / POW2(1 + em);
        const BS_REAL q  = -Kokkos::tanh(eta / 2);
        psi_out[0] = PairPsi0Taylor(y, z, p, q);
        psi_out[1] = PairPsi0Taylor(z, y, p, q);
        return;
    }
    // eta > y + z: all arguments positive, use F_k(a) -> (-1)^k F_k(-a)
    // (the polynomial parts cancel identically)
    const bool refl = (eta > y + z);
    struct { BS_REAL m[5], p[5]; } Yv, Zv;
    PairNodeValues(Yn, refl, Yv.m, Yv.p);
    PairNodeValues(Zn, refl, Zv.m, Zv.p);
    const auto* Y = &Yv;
    const auto* Z = &Zv;
    const BS_REAL FDI_p1_emy = Y->m[0], FDI_p1_epy = Y->p[0];
    const BS_REAL FDI_p1_emz = Z->m[0], FDI_p1_epz = Z->p[0];
    const BS_REAL FDI_p2_emy = Y->m[1], FDI_p2_epy = Y->p[1];
    const BS_REAL FDI_p2_emz = Z->m[1], FDI_p2_epz = Z->p[1];
    const BS_REAL FDI_p3_emy = Y->m[2], FDI_p3_epy = Y->p[2];
    const BS_REAL FDI_p3_emz = Z->m[2], FDI_p3_epz = Z->p[2];
    const BS_REAL FDI_p4_emy = Y->m[3], FDI_p4_epy = Y->p[3];
    const BS_REAL FDI_p4_emz = Z->m[3], FDI_p4_epz = Z->p[3];
    const BS_REAL FDI_p5_emy = Y->m[4], FDI_p5_epy = Y->p[4];
    const BS_REAL FDI_p5_emz = Z->m[4], FDI_p5_epz = Z->p[4];
    const BS_REAL emyz = eta - y - z, epyz = eta + y + z;
    const BS_REAL FDI_p3_emyz = refl ? -FDI_p3(-emyz) : FDI_p3(emyz);
    const BS_REAL FDI_p3_epyz = refl ? -FDI_p3(-epyz) : FDI_p3(epyz);
    const BS_REAL FDI_p4_emyz = refl ?  FDI_p4(-emyz) : FDI_p4(emyz);
    const BS_REAL FDI_p4_epyz = refl ?  FDI_p4(-epyz) : FDI_p4(epyz);
    const BS_REAL FDI_p5_emyz = refl ? -FDI_p5(-emyz) : FDI_p5(emyz);
    const BS_REAL FDI_p5_epyz = refl ? -FDI_p5(-epyz) : FDI_p5(epyz);
    const BS_REAL FDI_p3_e_ = refl ? -FDI_p3(-eta) : FDI_p3_e;
    const BS_REAL FDI_p4_e_ = refl ?  FDI_p4(-eta) : FDI_p4_e;

    const BS_REAL x0 = twenty * FDI_p4_emy;
    const BS_REAL x1 = twenty * FDI_p4_epz;
    const BS_REAL x2 = onehundredtwenty * FDI_p2_emy - onehundredtwenty * FDI_p2_epz;
    const BS_REAL x3  = -forty * FDI_p3_emy + forty * FDI_p3_epz;
    const BS_REAL x4  = forty * FDI_p3_e_;
    const BS_REAL x5  = forty * FDI_p3_emyz - x4;
    const BS_REAL x6  = -twenty * FDI_p4_e_;
    const BS_REAL x7  = twenty * FDI_p4_emyz + x6;
    const BS_REAL x8  = -forty * FDI_p3_epyz + x4;
    const BS_REAL x9  = twenty * FDI_p4_epyz + x6;
    const BS_REAL x10 = -four * FDI_p5_emy + four * FDI_p5_emyz - four * FDI_p5_emz +
                        four * FDI_p5_epy - four * FDI_p5_epyz + four * FDI_p5_epz;
    const BS_REAL x11 = twenty * FDI_p4_epy;
    const BS_REAL x12 = twenty * FDI_p4_emz;
    const BS_REAL x13 = -forty * FDI_p3_emz + forty * FDI_p3_epy;
    const BS_REAL x14 = onehundredtwenty * FDI_p2_emz - onehundredtwenty * FDI_p2_epy;

    const BS_REAL aux = fifteen * POW2(y * z);

    psi_out[0] =
        x10 +
        y * (-x0 + x1 + x7 +
             y * (x3 + x5 +
                  z * (x2 + z * (-onehundredtwenty * FDI_p1_emy +
                                 onehundredtwenty * FDI_p1_epz))) +
             z * (eighty * FDI_p3_emy - eighty * FDI_p3_epz - x2 * z)) +
        z * (x0 - x1 + x9 + z * (x3 + x8));

    psi_out[1] =
        x10 + y * (-x11 + x12 + x9 + y * (x13 + x8)) +
        z * (x11 - x12 + x7 + y * (eighty * FDI_p3_emz - eighty * FDI_p3_epy - x14 * y) +
             z * (x13 + x5 +
                  y * (x14 + y * (-onehundredtwenty * FDI_p1_emz +
                                  onehundredtwenty * FDI_p1_epy))));

    psi_out[0] /= aux;
    psi_out[1] /= aux;
}

/* Same as PairKernels(eos, kp, &out_for, &out_inv) for omega = nu_a,
 * omega_prime = nu_b, with cached FDIs and exponentials computed once. */
KOKKOS_INLINE_FUNCTION
void PairKernelsCached(const BS_REAL nu_a, const BS_REAL nu_b, const BS_REAL T,
                       const BS_REAL eta, const BS_REAL FDI_p3_e, const BS_REAL FDI_p4_e,
                       const PairNodeFDI* A, const PairNodeFDI* B,
                       MyKernelOutput* out_for, MyKernelOutput* out_inv)
{
    constexpr BS_REAL one  = 1;
    constexpr BS_REAL half = 0.5;
    const BS_REAL y = nu_a / T;
    const BS_REAL z = nu_b / T;

    // Detailed balance without forming exp(y+z) * emission (cf. the clamped-SafeExp
    // issue fixed for the beta absorptivity): with u = exp(-(y+z)) <= 1,
    //   1 / (1 - exp(y+z))         = -u / (1 - u)   (emission)
    //   exp(y+z) / (1 - exp(y+z))  = -1 / (1 - u)   (absorption)
    // u only underflows to 0 for large y+z, so no clamp is needed.
    const BS_REAL u       = Kokkos::exp(-(y + z));
    const BS_REAL abs_fac = -one / (one - u);
    const BS_REAL aux     = kBS_Pair_Phi * POW2(T) * u * abs_fac;
    const BS_REAL aux_abs = kBS_Pair_Phi * POW2(T) * abs_fac;

    BS_REAL psi[2];
    PairPsiCached(y, z, eta, FDI_p3_e, FDI_p4_e, A, B, psi);

    const BS_REAL c[total_num_species] = {
        POW2(kBS_Pair_Alpha1_0) * psi[0] + POW2(kBS_Pair_Alpha2_0) * psi[1],
        POW2(kBS_Pair_Alpha1_0) * psi[1] + POW2(kBS_Pair_Alpha2_0) * psi[0],
        POW2(kBS_Pair_Alpha1_1) * psi[0] + POW2(kBS_Pair_Alpha2_1) * psi[1],
        POW2(kBS_Pair_Alpha1_1) * psi[1] + POW2(kBS_Pair_Alpha2_1) * psi[0]};

    for (int idx = 0; idx < total_num_species; ++idx)
    {
        out_for->em[idx]  = half * c[idx] * aux;
        out_for->abs[idx] = half * c[idx] * aux_abs;
    }

    out_inv->em[id_nue]   = out_for->em[id_anue];
    out_inv->em[id_anue]  = out_for->em[id_nue];
    out_inv->em[id_nux]   = out_for->em[id_anux];
    out_inv->em[id_anux]  = out_for->em[id_nux];
    out_inv->abs[id_nue]  = out_for->abs[id_anue];
    out_inv->abs[id_anue] = out_for->abs[id_nue];
    out_inv->abs[id_nux]  = out_for->abs[id_anux];
    out_inv->abs[id_anux] = out_for->abs[id_nux];
}

#endif  // BNS_NURATES_PAIR_FAST_HPP_
