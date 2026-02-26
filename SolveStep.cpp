#include <nag.h>
#include <nag_stdlib.h>
#include <nagf08.h>   // nag_dgesvd (f08kbc)

#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <limits>

// ─────────────────────────────────────────────────────────────────────────────
// Result struct  (mirrors scipy's return tuple)
// ─────────────────────────────────────────────────────────────────────────────
struct TRStepResult {
    std::vector<double> p;      // solution step
    double              alpha;  // final Levenberg-Marquardt parameter
    int                 n_iter; // secular equation iterations used
};

// ─────────────────────────────────────────────────────────────────────────────
// phi(alpha) = ||p(alpha)|| - Delta   and its derivative
//
//   p(alpha) = -V @ diag(suf / (s^2 + alpha))
//   suf      = s * (U'f)
// ─────────────────────────────────────────────────────────────────────────────
static void phi_and_derivative(
        double              alpha,
        const double*       suf,    // s * U'f, length k
        const double*       s,      // singular values,  length k
        int                 k,
        double              Delta,
        double&             phi,
        double&             phi_prime)
{
    double p_norm_sq  = 0.0;
    double dphi_sum   = 0.0;

    for (int i = 0; i < k; ++i) {
        double denom  = s[i]*s[i] + alpha;
        double suf_d  = suf[i] / denom;
        p_norm_sq    += suf_d * suf_d;
        dphi_sum     += (suf[i] * suf[i]) / (denom * denom * denom);
    }

    double p_norm = std::sqrt(p_norm_sq);
    phi           = p_norm - Delta;
    phi_prime     = -dphi_sum / p_norm;   // d(phi)/d(alpha)
}

// ─────────────────────────────────────────────────────────────────────────────
// solve_lsq_trust_region
//
//  Solves  (J'J + alpha*I) p = -J'f  with  ||p|| <= Delta
//  by finding the alpha that puts p on the TR boundary (secular equation).
//
//  Inputs
//  ------
//  J        : m x n Jacobian, row-major
//  f        : residual vector, length m
//  Delta    : trust-region radius
//  rtol     : convergence tolerance  (|phi| < rtol * Delta)
//  max_iter : max Newton iterations for secular equation
//  init_alpha: starting alpha (pass 0 for auto)
//
//  Returns TRStepResult {p, alpha, n_iter}
// ─────────────────────────────────────────────────────────────────────────────
TRStepResult solve_lsq_trust_region(
        int                         m,
        int                         n,
        const std::vector<double>&  J,      // m*n, row-major
        const std::vector<double>&  f,      // length m
        double                      Delta,
        double                      rtol        = 0.01,
        int                         max_iter    = 10,
        double                      init_alpha  = 0.0)
{
    // ── 1. SVD of J:  J = U * diag(s) * VT ──────────────────────────────────
    //    We need thin SVD: jobu='S', jobvt='S'
    //    NAG f08kbc returns VT (row-major), U (col-major with Nag_RowMajor = row-major)
    //    Singular values in descending order — guaranteed by dgesvd.

    const int k = std::min(m, n);

    std::vector<double> A(J);           // dgesvd overwrites A
    std::vector<double> s_vec(k);
    std::vector<double> U(m * k);       // m x k, row-major
    std::vector<double> VT(k * n);      // k x n, row-major  (VT, not V!)

    NagError fail;
    INIT_FAIL(fail);

    // nag_dgesvd (f08kbc): Nag_RowMajor, jobu/jobvt = Nag_SomeSVs for thin SVD 
    nag_dgesvd(Nag_RowMajor,
               Nag_SomeSVs,    // compute first k cols of U
               Nag_SomeSVs,    // compute first k rows of VT
               static_cast<Integer>(m),
               static_cast<Integer>(n),
               A.data(),
               static_cast<Integer>(n),   // lda
               s_vec.data(),
               U.data(),
               static_cast<Integer>(k),   // ldu
               VT.data(),
               static_cast<Integer>(n),   // ldvt
               &fail);

    if (fail.code != NE_NOERROR)
        throw std::runtime_error(std::string("nag_dgesvd failed: ") + fail.message);

    const double* s   = s_vec.data();

    // ── 2. Precompute  uf = U' * f  and  suf = s * uf  ──────────────────────
    //    U is m x k row-major: U[i,j] = U[i*k + j]
    //    uf[j] = sum_i U[i,j] * f[i]

    std::vector<double> uf(k, 0.0);
    for (int j = 0; j < k; ++j)
        for (int i = 0; i < m; ++i)
            uf[j] += U[i*k + j] * f[i];

    std::vector<double> suf(k);
    for (int j = 0; j < k; ++j)
        suf[j] = s[j] * uf[j];

    // Helper: reconstruct p from current alpha
    //   p = -V @ diag(suf / (s^2 + alpha))
    //   V = VT',  VT is k x n row-major  =>  V[i,j] = VT[j*n + i]  (V is n x k)
    //   p[i] = -sum_j  VT[j, i] * (suf[j] / (s[j]^2 + alpha))
    auto make_p = [&](double alpha) -> std::vector<double> {
        std::vector<double> coeff(k);
        for (int j = 0; j < k; ++j)
            coeff[j] = suf[j] / (s[j]*s[j] + alpha);

        std::vector<double> p(n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j)
                p[i] -= VT[j*n + i] * coeff[j];   // VT[j,i] = V[i,j]
        return p;
    };

    auto vec_norm = [](const std::vector<double>& v) {
        double s = 0; for (double x : v) s += x*x; return std::sqrt(s);
    };

    // ── 3. Try Gauss-Newton step (alpha = 0) ─────────────────────────────────
    const double EPS       = std::numeric_limits<double>::epsilon();
    const double threshold = EPS * m * s[0];
    bool full_rank         = (s[k-1] > threshold);

    if (full_rank) {
        auto p_gn = make_p(0.0);
        if (vec_norm(p_gn) <= Delta)
            return {p_gn, 0.0, 0};
    }

    // ── 4. Bracket alpha ─────────────────────────────────────────────────────
    double suf_norm    = vec_norm(suf);
    double alpha_upper = suf_norm / Delta;
    double alpha_lower = 0.0;

    if (full_rank) {
        double phi0, phi0_prime;
        phi_and_derivative(0.0, suf.data(), s, k, Delta, phi0, phi0_prime);
        alpha_lower = -phi0 / phi0_prime;
    }

    // ── 5. Initial alpha ──────────────────────────────────────────────────────
    double alpha;
    if (init_alpha <= 0.0 || (!full_rank && init_alpha == 0.0))
        alpha = std::max(0.001 * alpha_upper,
                         std::sqrt(alpha_lower * alpha_upper));
    else
        alpha = init_alpha;

    // ── 6. Newton iterations on secular equation  phi(alpha) = 0 ─────────────
    int it = 0;
    for (; it < max_iter; ++it) {

        // Safeguard: keep alpha in bracket
        if (alpha < alpha_lower || alpha > alpha_upper)
            alpha = std::max(0.001 * alpha_upper,
                             std::sqrt(alpha_lower * alpha_upper));

        double phi_val, phi_prime;
        phi_and_derivative(alpha, suf.data(), s, k, Delta,
                           phi_val, phi_prime);

        // Update bracket
        if (phi_val < 0.0)
            alpha_upper = alpha;

        double ratio    = phi_val / phi_prime;
        alpha_lower     = std::max(alpha_lower, alpha - ratio);

        // Safeguarded Newton step  (More 1977)
        alpha -= (phi_val + Delta) * ratio / Delta;

        if (std::abs(phi_val) < rtol * Delta)
            break;
    }

    // ── 7. Reconstruct step and rescale to sit exactly on TR boundary ─────────
    auto p = make_p(alpha);
    double p_norm = vec_norm(p);
    for (double& pi : p)
        pi *= Delta / p_norm;

    return {p, alpha, it + 1};
}

// ─────────────────────────────────────────────────────────────────────────────
// Example driver
// ─────────────────────────────────────────────────────────────────────────────
int main()
{
    // Small 3-residual, 2-variable problem
    // J = [[1, 0], [0, 2], [1, 1]],  f = [1, 1, 1],  Delta = 0.5
    int m = 3, n = 2;
    std::vector<double> J = { 1, 0,
                               0, 2,
                               1, 1 };
    std::vector<double> f = { 1, 1, 1 };
    double Delta = 0.5;

    auto res = solve_lsq_trust_region(m, n, J, f, Delta);

    std::cout << "Step p:     ";
    for (double pi : res.p) std::cout << pi << "  ";
    std::cout << "\nalpha:      " << res.alpha
              << "\nn_iter:     " << res.n_iter
              << "\n||p||:      ";
    double norm = 0; for (double pi : res.p) norm += pi*pi;
    std::cout << std::sqrt(norm) << "  (Delta=" << Delta << ")\n";

    return 0;
}
