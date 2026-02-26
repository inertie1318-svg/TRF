#include <nag.h>
#include <nag_stdlib.h>
#include <nagf08.h>   // nag_dsyev (f08fac)

#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <limits>

// =============================================================================
// Conceptual difference vs the J-based version
// =============================================================================
//
//  J-based version:         A = J'J  via SVD of J  (m x n)
//    eigenvalues of J'J  =  s_i^2   (squared singular values of J)
//    eigenvectors of J'J =  V       (right singular vectors of J)
//    projected gradient  =  uf = U'f,   then  Qg = V'(J'f) = V'g
//
//  This version:            A and g supplied directly  (n x n system)
//    A = Q * diag(lambda) * Q'   via symmetric eigendecomposition
//    eigenvalues  lambda_i  (ascending, may be negative for ill-posed problems)
//    eigenvectors Q stored column-wise in 'a' after nag_dsyev call
//    projected gradient  Qg[i] = Q[:,i]' * g
//
//  The secular equation and Newton loop are IDENTICAL in both versions.
//  Only the factorization step changes.
//
// =============================================================================

// =============================================================================
// Result struct
// =============================================================================
struct TRStepResult {
    std::vector<double> p;      // solution step, length n
    double              alpha;  // final LM parameter
    int                 n_iter; // secular equation Newton iterations
};

// =============================================================================
// phi(alpha) = ||p(alpha)|| - Delta   and  d(phi)/d(alpha)
//
//  With eigendecomposition  A = Q * diag(lam) * Q':
//    p(alpha) = -Q * diag(Qg / (lam + alpha))
//    ||p||^2  = sum_i  (Qg[i] / (lam[i] + alpha))^2
//
//  phi(alpha)  = ||p(alpha)|| - Delta
//  phi'(alpha) = -sum_i Qg[i]^2 / (lam[i]+alpha)^3  /  ||p(alpha)||
// =============================================================================
static void phi_and_derivative(
        double              alpha,
        const double*       Qg,     // Q'g, length n
        const double*       lam,    // eigenvalues ascending, length n
        int                 n,
        double              Delta,
        double&             phi,
        double&             phi_prime)
{
    double norm_sq   = 0.0;
    double dphi_sum  = 0.0;

    for (int i = 0; i < n; ++i) {
        double denom  = lam[i] + alpha;
        double Qg_d   = Qg[i] / denom;
        norm_sq      += Qg_d * Qg_d;
        dphi_sum     += (Qg[i] * Qg[i]) / (denom * denom * denom);
    }

    double p_norm = std::sqrt(norm_sq);
    phi           = p_norm - Delta;
    phi_prime     = -dphi_sum / p_norm;
}

// =============================================================================
// solve_lsq_trust_region_normal_eq
//
//  Solves  (A + alpha*I) p = -g   subject to  ||p|| <= Delta
//  where   A = J'J  (n x n, symmetric PSD),  g = J'f  (length n).
//
//  Uses eigendecomposition  A = Q * diag(lam) * Q'  via nag_dsyev (f08fac),
//  then finds alpha via Newton iterations on the secular equation
//    phi(alpha) = ||p(alpha)|| - Delta = 0
//  exactly as in scipy common.py, More (1977).
//
//  Inputs
//  ------
//  n          : number of variables
//  A_in       : J'J, n x n symmetric, row-major (upper triangle used)
//  g          : J'f, length n
//  Delta      : trust-region radius  (> 0)
//  rtol       : convergence tol  (|phi| < rtol * Delta)
//  max_iter   : max Newton iterations
//  init_alpha : initial alpha; <= 0 means auto
//
//  Returns TRStepResult { p, alpha, n_iter }
// =============================================================================
TRStepResult solve_lsq_trust_region_normal_eq(
        int                         n,
        const std::vector<double>&  A_in,
        const std::vector<double>&  g,
        double                      Delta,
        double                      rtol       = 0.01,
        int                         max_iter   = 10,
        double                      init_alpha = 0.0)
{
    // ── 1. Eigendecomposition  A = Q * diag(lam) * Q' ─────────────────────────
    //
    //  nag_dsyev (f08fac) — NAG 26.1 C interface:
    //
    //    void nag_dsyev(Nag_OrderType   order,
    //                   Nag_ComputeZType jobz,   // Nag_DoBoth: eigenvalues + vectors
    //                   Nag_UploType    uplo,    // Nag_Upper: upper triangle of A used
    //                   Integer         n,
    //                   double          a[],     // in: symmetric matrix, out: eigenvectors Q
    //                   Integer         pda,
    //                   double          w[],     // out: eigenvalues in ascending order
    //                   double          work[],
    //                   Integer         lwork,
    //                   NagError*       fail)
    //
    //  After the call:
    //    w[i]       = lam_i  (ascending)
    //    a[i*n + j] = Q[i,j] in row-major, i.e. Q[:,j] is eigenvector j
    //                 BUT: nag_dsyev stores eigenvectors as COLUMNS,
    //                 so with row-major layout: Q[row i, col j] = a[i*pda + j]
    //                 => Q[:,j] (j-th eigenvector) is accessed as a[i*n + j]

    std::vector<double> a(A_in);        // copy: nag_dsyev overwrites with eigenvectors
    std::vector<double> lam(n);         // eigenvalues, ascending

    // ── workspace query ────────────────────────────────────────────────────────
    NagError fail;
    INIT_FAIL(fail);

    std::vector<double> work(1);
    nag_dsyev(Nag_RowMajor,
              Nag_DoBoth,               // compute eigenvalues AND eigenvectors
              Nag_Upper,                // upper triangle of A supplied
              static_cast<Integer>(n),
              a.data(),
              static_cast<Integer>(n),  // pda
              lam.data(),
              work.data(),
              static_cast<Integer>(-1), // lwork = -1 → workspace query
              &fail);

    Integer lwork = static_cast<Integer>(work[0]);
    work.resize(lwork);
    INIT_FAIL(fail);

    // ── actual eigendecomposition ──────────────────────────────────────────────
    nag_dsyev(Nag_RowMajor,
              Nag_DoBoth,
              Nag_Upper,
              static_cast<Integer>(n),
              a.data(),                 // overwritten: a[i*n+j] = Q[i,j] (col j = eigenvec j)
              static_cast<Integer>(n),
              lam.data(),               // eigenvalues ascending: lam[0] <= ... <= lam[n-1]
              work.data(),
              lwork,
              &fail);

    if (fail.code != NE_NOERROR)
        throw std::runtime_error(std::string("nag_dsyev failed: ") + fail.message);

    // 'a' now holds Q in row-major: Q[i,j] = a[i*n + j]
    // lam[j] is the eigenvalue corresponding to eigenvector Q[:,j]

    // ── 2. Projected gradient  Qg = Q' * g ───────────────────────────────────
    //
    //  Qg[j] = sum_i  Q[i,j] * g[i]
    //        = sum_i  a[i*n + j] * g[i]

    std::vector<double> Qg(n, 0.0);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            Qg[j] += a[i*n + j] * g[i];

    // ── 3. Helper: reconstruct p from alpha ───────────────────────────────────
    //
    //  p = -Q * diag(Qg / (lam + alpha))
    //  p[i] = -sum_j  Q[i,j] * (Qg[j] / (lam[j] + alpha))
    //       = -sum_j  a[i*n + j] * coeff[j]

    auto make_p = [&](double alpha) -> std::vector<double> {
        std::vector<double> coeff(n);
        for (int j = 0; j < n; ++j)
            coeff[j] = Qg[j] / (lam[j] + alpha);

        std::vector<double> p(n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                p[i] -= a[i*n + j] * coeff[j];
        return p;
    };

    auto vec_norm = [](const std::vector<double>& v) {
        double acc = 0.0;
        for (double x : v) acc += x*x;
        return std::sqrt(acc);
    };

    // ── 4. Try Newton step (alpha = 0) ────────────────────────────────────────
    //
    //  Valid only when A is positive definite, i.e. lam[0] > 0.
    //  If the unconstrained Newton step  p = -A^{-1} g  lies inside the TR,
    //  return it immediately.

    const double EPS       = std::numeric_limits<double>::epsilon();
    const double threshold = EPS * std::abs(lam[n-1]);   // relative to largest eigenvalue
    const bool   pos_def   = (lam[0] > threshold);       // all eigenvalues positive

    if (pos_def) {
        auto p_newton = make_p(0.0);
        if (vec_norm(p_newton) <= Delta)
            return {p_newton, 0.0, 0};
    }

    // ── 5. Bracket alpha ──────────────────────────────────────────────────────
    //
    //  We need  lam[j] + alpha > 0  for all j, so  alpha > -lam[0].
    //  alpha_lower starts at max(0, -lam[0]) to handle indefinite A.
    //
    //  alpha_upper: ||p(alpha)|| <= ||Qg|| / (lam_min + alpha) <= Delta
    //               => alpha_upper = ||Qg|| / Delta - lam_min   (rough upper bound)

    double Qg_norm    = vec_norm(Qg);
    double lam_min    = lam[0];
    double alpha_upper = Qg_norm / Delta + std::max(0.0, -lam_min);
    double alpha_lower = std::max(0.0, -lam_min);   // ensure A + alpha*I is PD

    if (pos_def) {
        // Refine lower bracket with one Newton step from alpha=0
        double phi0, phi0_prime;
        phi_and_derivative(0.0, Qg.data(), lam.data(), n, Delta, phi0, phi0_prime);
        alpha_lower = std::max(alpha_lower, -phi0 / phi0_prime);
    }

    // ── 6. Initial alpha ──────────────────────────────────────────────────────
    double alpha;
    if (init_alpha <= alpha_lower)
        alpha = std::max(0.001 * alpha_upper,
                         std::sqrt(alpha_lower * alpha_upper));
    else
        alpha = init_alpha;

    // ── 7. Newton iterations on  phi(alpha) = ||p(alpha)|| - Delta = 0 ────────
    int it = 0;
    for (; it < max_iter; ++it) {

        // Safeguard: re-centre if alpha drifted out of bracket
        if (alpha < alpha_lower || alpha > alpha_upper)
            alpha = std::max(0.001 * alpha_upper,
                             std::sqrt(alpha_lower * alpha_upper));

        double phi_val, phi_prime;
        phi_and_derivative(alpha, Qg.data(), lam.data(), n, Delta,
                           phi_val, phi_prime);

        if (phi_val < 0.0)
            alpha_upper = alpha;

        double ratio = phi_val / phi_prime;
        alpha_lower  = std::max(alpha_lower, alpha - ratio);
        alpha       -= (phi_val + Delta) * ratio / Delta;   // More (1977) damped Newton

        if (std::abs(phi_val) < rtol * Delta)
            break;
    }

    // ── 8. Reconstruct and rescale onto TR boundary ───────────────────────────
    auto p        = make_p(alpha);
    double p_norm = vec_norm(p);
    for (double& pi : p)
        pi *= Delta / p_norm;

    return {p, alpha, it + 1};
}

// =============================================================================
// Example driver
// =============================================================================
int main()
{
    // Original problem:  J (3x2), f (3x1)
    // J = [[1, 0], [0, 2], [1, 1]],  f = [1, 1, 1]
    //
    // A = J'J = [[2, 1], [1, 5]]
    // g = J'f = [2, 3]
    // Delta = 0.5

    const int n = 2;

    // A = J'J, upper triangle (row-major, nag_dsyev uses Nag_Upper)
    std::vector<double> A = { 2.0, 1.0,
                               1.0, 5.0 };
    std::vector<double> g = { 2.0, 3.0 };
    double Delta = 0.5;

    TRStepResult res = solve_lsq_trust_region_normal_eq(n, A, g, Delta);

    std::cout << "Step p:   ";
    for (double pi : res.p) std::cout << pi << "  ";

    double norm = 0.0;
    for (double pi : res.p) norm += pi*pi;
    norm = std::sqrt(norm);

    std::cout << "\nalpha:    " << res.alpha
              << "\nn_iter:   " << res.n_iter
              << "\n||p||:    " << norm
              << "  (Delta = " << Delta << ")\n";

    // Verify: (A + alpha*I) p ~ -g
    std::cout << "\nResidual (A + alpha*I)p + g:\n";
    for (int i = 0; i < n; ++i) {
        double r = g[i];
        for (int j = 0; j < n; ++j)
            r += (A[i*n+j] + (i==j ? res.alpha : 0.0)) * res.p[j];
        std::cout << "  r[" << i << "] = " << r << "\n";
    }

    return 0;
}
