#ifndef ORDCOST
#define ORDCOST 10.0   /* unit order cost; set with -DORDCOST=... for the order-cost variants */
#endif
// policy3/plan3.c -- one planner step for a batch of states (kfrac = 0). See planner3.py docstring.
// build: make (in this directory), or
// gcc -O3 -march=native -ffast-math -fno-finite-math-only -shared -fPIC plan3.c -o libplan3.so -lm
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define BIG 1e30
typedef long long i64;

// transport: integer chunks, successive best augmenting paths on the residual graph (undo edges included)
static int transport(int N, int Y, const int *I, int *y, double *X, int *out, const double *K, const double *CT,
                     const int *chunks, int nch, double *wk, int *iw) {
  double *h = wk, *a = wk + N, *gain = wk + 2 * N, *ls = wk + 3 * N;
  int *ph = iw, *pa = iw + N; // ph[i]: -1 source, else j whose inflow from i is cancelled; pa[j]: -1 source, else donor i
  int nit = 0;
  for (int i = 0; i < N; i++) { y[i] = I[i]; out[i] = 0; }
  memset(X, 0, sizeof(double) * N * N);
  for (int c = 0; c < nch; c++) {
    int dl = chunks[c];
    for (int it = 0; it < 5000; it++) {
      for (int i = 0; i < N; i++) {
        const double *k = K + (i64)i * Y; int yi = y[i];
        gain[i] = (yi + dl < Y) ? k[yi + dl] - k[yi] : -BIG;
        ls[i] = (yi >= dl) ? k[yi] - k[yi - dl] : BIG;
        ph[i] = pa[i] = -1;
        h[i] = (I[i] - out[i] >= dl && yi >= dl) ? -ls[i] : -BIG;
        a[i] = -BIG;
      }
      double gmax = -BIG, hmax = -BIG;
      for (int i = 0; i < N; i++) { if (gain[i] > gmax) gmax = gain[i]; if (h[i] > hmax) hmax = h[i]; }
      for (int j = 0; j < N; j++) { // source at a receiver: cut its inflow
        int has = 0; for (int k = 0; k < N; k++) if (X[k * N + j] >= dl) { has = 1; break; }
        if (has) a[j] = -ls[j];
      }
      int ch = 1;
      for (int pass = 0; pass < 8 && ch; pass++) {
        ch = 0;
        for (int i = 0; i < N; i++) { // ship from i
          if (h[i] <= -BIG / 2 || (pass == 0 && h[i] + gmax <= 0 )) continue;
          const double *ct = CT + i * N; double hi = h[i];
          for (int j = 0; j < N; j++) if (j != i) {
            double v = hi - dl * ct[j];
            if (v > a[j] + 1e-9) { a[j] = v; pa[j] = i; ch = 1; }
          }
        }
        for (int j = 0; j < N; j++) { // cancel k -> j
          if (a[j] <= -BIG / 2) continue;
          for (int k = 0; k < N; k++) if (X[k * N + j] >= dl && k != pa[j]) {
            double v = a[j] + dl * CT[k * N + j];
            if (v > h[k] + 1e-9) { h[k] = v; ph[k] = j; ch = 1; }
          }
        }
      }
      double best = 1e-7; int bt = -1, bn = -1;
      for (int j = 0; j < N; j++) {
        if (pa[j] >= 0 && a[j] + gain[j] > best) { best = a[j] + gain[j]; bt = 0; bn = j; }
        if (ph[j] >= 0 && h[j] + gain[j] > best) { best = h[j] + gain[j]; bt = 1; bn = j; }
      }
      if (bt < 0) break;
      nit++;
      // trace: count length first (guard against cycles)
      int n = bn, t = bt, len = 0, ok = 1;
      while (1) {
        if (t == 0) { if (pa[n] < 0) break; n = pa[n]; t = 1; }
        else { if (ph[n] < 0) break; n = ph[n]; t = 0; }
        if (++len > 2 * N + 2) { ok = 0; break; }
      }
      if (!ok || (n == bn)) break;
      y[bn] += dl; y[n] -= dl;
      n = bn; t = bt;
      while (1) {
        if (t == 0) { if (pa[n] < 0) break; int i = pa[n]; X[i * N + n] += dl; out[i] += dl; n = i; t = 1; }
        else { if (ph[n] < 0) break; int j = ph[n]; X[n * N + j] -= dl; out[n] -= dl; n = j; t = 0; }
      }
    }
  }
  return nit;
}

// sl (N,nE,Y) current slopes (only if acc); num, den accumulators (N,nE,Y)
i64 plan(int B, int N, int nE, int Y, int NG, const int *gidx, const int *I, const double *b /*B,NG,nE*/, const double *H,
         const double *Hc, const signed char *zown /*N,nE*/, const double *CT, const int *LS, const int *Yi, const double *Wu /*N,LSm,LSm*/,
         int LSm, const double *phi /*B adder per unit of next stock proxy*/, const int *chunks, int nch, double *q, double *X, double *lamout /*B,N*/,
         int acc, const double *sl, double *num, double *den, const double *hw /*N kernel width*/, double w0, const double *bacc /*B,NG,nE belief used for the fit*/, int *attr /*B,N*/, int *ord /*B,N*/) {
  double *D = malloc(sizeof(double) * Y), *U = malloc(sizeof(double) * Y), *Uc = malloc(sizeof(double) * Y);
  double *Ka = malloc(sizeof(double) * N * Y), *Ub = malloc(sizeof(double) * N * Y), *bv = malloc(sizeof(double) * N * Y);
  int *bi = malloc(sizeof(int) * N * Y), *y = malloc(sizeof(int) * N), *out = malloc(sizeof(int) * N), *iw = malloc(sizeof(int) * 2 * N);
  double *wk = malloc(sizeof(double) * 8 * N); int *act = malloc(sizeof(int) * nE), *Iq = malloc(sizeof(int) * N);
  double *lam = malloc(sizeof(double) * Y);
  i64 tot = 0; double ocv[256];
  for (int s = 0; s < B; s++) {
    for (int i = 0; i < N; i++) {
      const double *be = b + ((i64)s * NG + gidx[i]) * nE; int na = 0;
      for (int e = 0; e < nE; e++) if (be[e] > 1e-6) act[na++] = e;
      int yy = Yi[i]; double pup = 0;
      memset(D, 0, sizeof(double) * yy); memset(U, 0, sizeof(double) * yy); memset(Uc, 0, sizeof(double) * yy);
      for (int k = 0; k < na; k++) {
        int e = act[k]; double p = be[e]; const double *h = H + ((i64)i * nE + e) * Y, *hc = Hc + ((i64)i * nE + e) * Y;
        if (zown[i * nE + e]) { for (int a = 0; a < yy; a++) D[a] += p * h[a]; }
        else { pup += p; for (int a = 0; a < yy; a++) { U[a] += p * h[a]; Uc[a] += p * hc[a]; } }
      }
      double *Ki = Ka + (i64)i * Y, *Ui = Ub + (i64)i * Y, *vi = bv + (i64)i * Y; int *ii = bi + (i64)i * Y;
      
#ifdef POD
      const double oc = ORDCOST * pup;   /* fee waiver: an order to a closed hub is not charged */
#else
      const double oc = ORDCOST;
#endif
      ocv[i] = oc; double cur = -BIG; int ci = yy - 1; int L = LS[i];
      for (int a = yy - 1; a >= 0; a--) { double w = Uc[a] - oc * a; if (w >= cur) { cur = w; ci = a; } vi[a] = cur; ii[a] = ci; }
      for (int a = 0; a < yy; a++) {
        Ui[a] = U[a]; double o = (a + L < yy) ? vi[a + L] + oc * a : -BIG;
        Ki[a] = D[a] + (U[a] > o ? U[a] : o);
      }
      for (int a = yy; a < Y; a++) { Ki[a] = Ki[yy - 1] - 5.0 * (a - yy + 1); Ui[a] = U[yy - 1]; vi[a] = -BIG; ii[a] = yy - 1; }
      Iq[i] = I[s * N + i] < Y ? I[s * N + i] : Y - 1;
    }
    double *Xs = X + (i64)s * N * N;
    tot += transport(N, Y, Iq, y, Xs, out, Ka, CT, chunks, nch, wk, iw);
    for (int i = 0; i < N; i++) {
      int yi = y[i], L = LS[i]; const double *Ui = Ub + (i64)i * Y, *vi = bv + (i64)i * Y; const int *ii = bi + (i64)i * Y;
      double best = Ui[yi]; int bq = 0;
      for (int qq = 1; qq < L; qq++) {
        double v = -ocv[i] * qq; const double *w = Wu + ((i64)i * LSm + qq) * LSm;
        for (int u = 0; u <= qq; u++) v += w[u] * Ui[yi + u < Y ? yi + u : Y - 1];
        if (v > best) { best = v; bq = qq; }
      }
      ord[s * N + i] = 0;
      if (yi + L < Yi[i] && vi[yi + L] + ocv[i] * yi > best) { bq = ii[yi + L] - yi; ord[s * N + i] = 1; }
      q[s * N + i] = bq;
    }
    // prices and marginal values
    for (int i = 0; i < N; i++) {
      double al = -BIG, be = BIG; int ja = i, jb = i;
      for (int j = 0; j < N; j++) if (j != i) {
        const double *k = Ka + (i64)j * Y; int yj = y[j];
        if (yj + 1 < Y) { double v = k[yj + 1] - k[yj] - CT[i * N + j]; if (v > al) { al = v; ja = j; } }
        if (yj >= 1 && I[s * N + j] - out[j] >= 1) { double v = k[yj] - k[yj - 1] + CT[j * N + i]; if (v < be) { be = v; jb = j; } }
      }
      const double *k = Ka + (i64)i * Y; int I0 = Iq[i];
      double dk = I0 >= 1 ? k[I0] - k[I0 - 1] : k[1] - k[0];
      double l0 = dk > be ? be : dk; if (l0 < al) l0 = al; if (al > be) l0 = 0.5 * (al + be) > dk ? (al < dk ? al : dk) : l0;
      attr[s * N + i] = dk > be ? jb : (dk < al ? ja : i);
      lamout[s * N + i] = l0 - 1.0;
      if (acc) {
        const double *bb = bacc + ((i64)s * NG + gidx[i]) * nE; int na = 0;
        for (int e = 0; e < nE; e++) if (bb[e] > 1e-3) act[na++] = e;
        int yy = Yi[i];
        for (int a = 1; a < yy; a += 1) { double d = k[a] - k[a - 1]; d = d > be ? be : d; d = d < al ? al : d; lam[a] = d - 1.0; }
        if (na > 1) for (int kk = 0; kk < na; kk++) { const double *sp = sl + ((i64)i * nE + act[kk]) * Y; double p = bb[act[kk]]; for (int a = 1; a < yy; a++) lam[a] -= p * sp[a]; }
        else { const double *sp = sl + ((i64)i * nE + act[0]) * Y; for (int a = 1; a < yy; a++) lam[a] -= sp[a]; }
        double ih = 1.0 / hw[i];
        for (int a = 1; a < yy; a++) { double dd = (a - I0) * ih; D[a] = w0 + 1.0 / (1.0 + dd * dd * dd * dd); }
        for (int kk = 0; kk < na; kk++) {
          double p = bb[act[kk]]; i64 o = ((i64)i * nE + act[kk]) * Y; double *nu = num + o, *de = den + o;
          for (int a = 1; a < yy; a++) { nu[a] += p * D[a] * lam[a]; de[a] += p * D[a]; }
        }
      }
    }
  }
  free(D); free(U); free(Uc); free(Ka); free(Ub); free(bv); free(bi); free(y); free(out); free(iw); free(wk); free(act); free(Iq); free(lam);
  return tot;
}
