#include <nag.h>
#include <nag_stdlib.h>
#include <nage04.h>
#include <nagx04.h>

#include <vector>
#include <stdexcept>
#include <cmath>
#include <iostream>

// ─────────────────────────────────────────────────────────────────────────────
// Data passed through the NAG "comm" handle to the callbacks
// ─────────────────────────────────────────────────────────────────────────────
struct TRSubproblemData {
    // Trust-region subproblem:  min  g'p + 0.5 p'Hp   s.t.  ||p|| <= Delta
    //                                                          lb <= x+p <= ub
    int         n;              // dimension
    const double* g;            // gradient  (length n)
    const double* H;            // Hessian   (lower-triangle, column-major, n*n)
    double      Delta;          // trust-region radius
    const double* x_current;   // current iterate  (for reflective bounds)
    const double* lb;           // variable lower bounds
    const double* ub;           // variable upper bounds
};

// ─────────────────────────────────────────────────────────────────────────────
// Objective callback:  f(p) = g'p + 0.5 p'H p
// ─────────────────────────────────────────────────────────────────────────────
static void NAG_CALL objfun(
        Integer         nvar,
        const double*   p,
        double*         fx,
        Integer*        inform,
        Nag_Comm*       comm)
{
    auto* d = static_cast<TRSubproblemData*>(comm->p);

    double val = 0.0;
    // linear term  g'p
    for (int i = 0; i < d->n; ++i)
        val += d->g[i] * p[i];

    // quadratic term  0.5 p'H p   (H stored as full lower triangle)
    for (int j = 0; j < d->n; ++j) {
        double Hpj = 0.0;
        for (int i = 0; i < d->n; ++i) {
            int idx = (i >= j) ? (i + j * d->n) : (j + i * d->n); // symmetric
            Hpj += d->H[idx] * p[i];
        }
        val += 0.5 * p[j] * Hpj;
    }
    *fx = val;
    *inform = 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Gradient callback:  df/dp = g + H p
// ─────────────────────────────────────────────────────────────────────────────
static void NAG_CALL objgrd(
        Integer         nvar,
        const double*   p,
        double*         fdx,
        Integer*        inform,
        Nag_Comm*       comm)
{
    auto* d = static_cast<TRSubproblemData*>(comm->p);

    for (int i = 0; i < d->n; ++i) {
        fdx[i] = d->g[i];
        for (int j = 0; j < d->n; ++j) {
            int idx = (i >= j) ? (i + j * d->n) : (j + i * d->n);
            fdx[i] += d->H[idx] * p[j];
        }
    }
    *inform = 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Nonlinear constraint callback:  c(p) = ||p||^2 - Delta^2 <= 0
// ─────────────────────────────────────────────────────────────────────────────
static void NAG_CALL confun(
        Integer         nvar,
        Integer         ncnln,
        const double*   p,
        double*         c,
        Integer*        inform,
        Nag_Comm*       comm)
{
    auto* d = static_cast<TRSubproblemData*>(comm->p);

    double norm2 = 0.0;
    for (int i = 0; i < d->n; ++i)
        norm2 += p[i] * p[i];

    c[0] = norm2 - d->Delta * d->Delta;   // <= 0
    *inform = 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Jacobian of nonlinear constraint:  dc/dp = 2p
// ─────────────────────────────────────────────────────────────────────────────
static void NAG_CALL conjac(
        Integer         nvar,
        Integer         ncnln,
        const double*   p,
        double*         cjac,
        Integer*        inform,
        Nag_Comm*       comm)
{
    // cjac is (ncnln x nvar), row-major in NAG convention
    for (int j = 0; j < nvar; ++j)
        cjac[j] = 2.0 * p[j];   // one constraint row
    *inform = 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Main solver:  compute the trust-region step  p*
// Returns true on success; p_out must be pre-allocated (length n).
// ─────────────────────────────────────────────────────────────────────────────
bool solveTrustRegionStep(
        int             n,
        const double*   g,
        const double*   H,
        double          Delta,
        const double*   x_current,
        const double*   lb,
        const double*   ub,
        double*         p_out,
        double&         f_out)
{
    NagError fail;
    INIT_FAIL(fail);

    // ── 1. Create a NAG optimization handle ──────────────────────────────────
    Nag_Handle handle;
    nag_opt_handle_init(&handle, static_cast<Integer>(n), &fail);
    if (fail.code != NE_NOERROR) {
        std::cerr << "nag_opt_handle_init failed: " << fail.message << "\n";
        return false;
    }

    // ── 2. Variable bounds on p:  (lb - x) <= p <= (ub - x) ─────────────────
    std::vector<double> blp(n), bup(n);
    for (int i = 0; i < n; ++i) {
        blp[i] = (lb[i] >  -1e20) ? lb[i] - x_current[i] : -1e20;
        bup[i] = (ub[i] <   1e20) ? ub[i] - x_current[i] :  1e20;
    }
    nag_opt_handle_set_simplebounds(handle,
                                    static_cast<Integer>(n),
                                    blp.data(), bup.data(), &fail);
    if (fail.code != NE_NOERROR) {
        std::cerr << "set_simplebounds failed: " << fail.message << "\n";
        nag_opt_handle_free(&handle, &fail);
        return false;
    }

    // ── 3. Nonlinear constraint:  ||p||^2 <= Delta^2  (i.e. c(p) <= 0) ───────
    //    Lower bound = -infty,  upper bound = 0
    const double cbl = -1e20, cbu = 0.0;
    nag_opt_handle_set_nlnconstr(handle,
                                  static_cast<Integer>(1),   // ncnln
                                  &cbl, &cbu, &fail);
    if (fail.code != NE_NOERROR) {
        std::cerr << "set_nlnconstr failed: " << fail.message << "\n";
        nag_opt_handle_free(&handle, &fail);
        return false;
    }

    // ── 4. Register objective and constraint sparsity (dense here) ───────────
    //    IPOPT needs to know the Jacobian structure up-front.
    //    Dense Jacobian: irowj[j]=1, icolj[j]=j+1  for j=0..n-1
    std::vector<Integer> irowj(n), icolj(n);
    for (int j = 0; j < n; ++j) {
        irowj[j] = 1;
        icolj[j] = j + 1;
    }
    nag_opt_handle_set_nlnconstr_jac(handle,
                                      static_cast<Integer>(n),   // nnzjac
                                      irowj.data(), icolj.data(),
                                      &fail);
    if (fail.code != NE_NOERROR) {
        std::cerr << "set_nlnconstr_jac failed: " << fail.message << "\n";
        nag_opt_handle_free(&handle, &fail);
        return false;
    }

    // ── 5. Tune IPOPT options ────────────────────────────────────────────────
    nag_opt_handle_opt_set(handle, "Print Level = 0",          &fail);
    nag_opt_handle_opt_set(handle, "IPOPT Mu Strategy = adaptive", &fail);
    nag_opt_handle_opt_set(handle, "Derivative Test = none",   &fail);

    // ── 6. Set up Nag_Comm with user data ────────────────────────────────────
    TRSubproblemData data{n, g, H, Delta, x_current, lb, ub};
    Nag_Comm comm;
    comm.p = static_cast<Pointer>(&data);

    // ── 7. Initial point: p = 0 ───────────────────────────────────────────────
    std::vector<double> p_init(n, 0.0);

    // ── 8. Call the solver ────────────────────────────────────────────────────
    double f_val;
    nag_opt_handle_solve_ipopt(handle,
                                static_cast<Integer>(n),
                                p_init.data(),       // x (in/out)
                                &f_val,              // objective value out
                                objfun,
                                objgrd,
                                confun,
                                conjac,
                                nullptr,             // no Hessian callback (IPOPT uses L-BFGS)
                                &comm,
                                &fail);

    bool ok = (fail.code == NE_NOERROR ||
               fail.code == NW_KT_CONDITIONS_NOT_SATISFIED); // soft warning OK

    if (!ok) {
        std::cerr << "nag_opt_handle_solve_ipopt failed: " << fail.message << "\n";
    } else {
        for (int i = 0; i < n; ++i)
            p_out[i] = p_init[i];
        f_out = f_val;
    }

    // ── 9. Release handle ─────────────────────────────────────────────────────
    nag_opt_handle_free(&handle, &fail);
    return ok;
}

// ─────────────────────────────────────────────────────────────────────────────
// Example driver
// ─────────────────────────────────────────────────────────────────────────────
int main()
{
    const int n = 3;

    // Hessian (symmetric, stored full row-major)
    double H[9] = {  4, 1, 0,
                     1, 3, 0,
                     0, 0, 2 };
    double g[3] = { -1.0, -2.0, -1.5 };

    double x0[3]  = {  0.0,  0.0,  0.0 };
    double lb[3]  = { -5.0, -5.0, -5.0 };
    double ub[3]  = {  5.0,  5.0,  5.0 };
    double Delta  = 1.0;

    std::vector<double> p(n);
    double fval;

    if (solveTrustRegionStep(n, g, H, Delta, x0, lb, ub, p.data(), fval)) {
        std::cout << "Trust-region step:\n";
        for (int i = 0; i < n; ++i)
            std::cout << "  p[" << i << "] = " << p[i] << "\n";
        std::cout << "Subproblem objective: " << fval << "\n";

        double norm = 0;
        for (int i = 0; i < n; ++i) norm += p[i]*p[i];
        std::cout << "||p|| = " << std::sqrt(norm)
                  << "  (Delta = " << Delta << ")\n";
    }
    return 0;
}
