/* sim.c -- FCFS single-server simulation of reasoning budgets.

   Service of job i (type k, speed factor x = xi[i], budget cap b tokens):
     pre-reasoning phase   x * (1 - phi) * t_k   (prefill)
     reasoning             x * c_k seconds per token, for b tokens
     post-reasoning phase  x * phi * t_k         (answer generation)
   phi = 0 puts all overhead before reasoning;
   phi = 1 puts it after reasoning, so that a forced answer still takes t_k.

   Committed use (replan = 0): b = B[n at service start, k].
   Re-planning (replan = 1): at each arrival during the reasoning phase the cap is reset to
   R[n now in system, k]; if the request has already reasoned past the new cap, reasoning
   stops at once and the post-reasoning phase follows.  With B = R this implements any
   threshold rule "stop reasoning once progress reaches r(n)".

   Outputs per job: time in system T, expected accuracy at the realized budget Acc,
   realized budget Bused, budget at service start Bstart, number in system at service start Nstart. */
#include <math.h>

void simulate(int n_jobs, const double *arr, const int *typ, const double *xi,
              int K, int N, const double *B, int replan, const double *R, double phi,
              const double *th0, const double *th1, const double *gam, const double *tt, const double *cc,
              double *T, double *Acc, double *Bused, double *Bstart, int *Nstart)
{
    double dep = 0.0; int ptr = 0;
    for (int i = 0; i < n_jobs; i++) {
        double start = arr[i] > dep ? arr[i] : dep;
        while (ptr < n_jobs && arr[ptr] <= start) ptr++;
        int n = ptr - i;                         /* in system at service start, incl. job i */
        int k = typ[i];
        int nn = n > N ? N : n;
        double b = B[(nn - 1) * K + k];
        double b0 = b;
        double x = xi[i];
        double rs = start + x * (1.0 - phi) * tt[k];   /* reasoning starts */
        double tpost = x * phi * tt[k];
        if (replan) {
            int q = ptr;                          /* next arrival index */
            int ncur = n;
            while (q < n_jobs && arr[q] < rs + x * cc[k] * b) {
                ncur++;
                int nc = ncur > N ? N : ncur;
                double cap = R[(nc - 1) * K + k];
                if (cap < b) {
                    double prog = (arr[q] - rs) / (x * cc[k]);
                    if (prog < 0) prog = 0;
                    b = cap > prog ? cap : prog;
                }
                q++;
            }
        }
        double D = rs + x * cc[k] * b + tpost;
        dep = D;
        T[i] = D - arr[i];
        Acc[i] = th0[k] + th1[k] * (1.0 - exp(-gam[k] * b));
        Bused[i] = b; Bstart[i] = b0; Nstart[i] = n;
    }
}

/* Pathwise objective of a static (state-independent) budget vector b[0..K-1] on a fixed path,
   with its gradient.  For fixed arrivals, types and speed factors, departures follow
   d_i = max(d_{i-1}, a_i) + x_i (t_k + c_k b_k), which is convex in b; the accuracy curves are
   concave, so the sample objective EA - h ET is concave in the continuous budgets.
   Averages are over jobs m..n_jobs-1.  out = [EA, ET, dET/db_0..K-1, dEA/db_0..K-1]. */
void static_path(int n_jobs, int m, const double *arr, const int *typ, const double *xi, int K, const double *b,
                 const double *th0, const double *th1, const double *gam, const double *tt, const double *cc,
                 double *out)
{
    double dep = 0.0, g[16], sT = 0.0, sA = 0.0, gT[16], gA[16];
    for (int k = 0; k < K; k++) { g[k] = 0.0; gT[k] = 0.0; gA[k] = 0.0; }
    for (int i = 0; i < n_jobs; i++) {
        int k = typ[i];
        if (arr[i] >= dep) { dep = arr[i]; for (int j = 0; j < K; j++) g[j] = 0.0; }
        dep += xi[i] * (tt[k] + cc[k] * b[k]);
        g[k] += xi[i] * cc[k];
        if (i >= m) {
            sT += dep - arr[i];
            double e = exp(-gam[k] * b[k]);
            sA += th0[k] + th1[k] * (1.0 - e);
            gA[k] += th1[k] * gam[k] * e;
            for (int j = 0; j < K; j++) gT[j] += g[j];
        }
    }
    double c = (double)(n_jobs - m);
    out[0] = sA / c; out[1] = sT / c;
    for (int k = 0; k < K; k++) { out[2 + k] = gT[k] / c; out[2 + K + k] = gA[k] / c; }
}
