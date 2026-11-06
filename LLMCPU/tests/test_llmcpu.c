/* test_llmcpu.c - conformita' dei kernel LLMCPU.
 *
 * Due livelli, entrambi INDIPENDENTI dal codice di produzione:
 *   1. riferimenti ingenui scritti qui in double dalle formule documentate in llmcpu.h
 *      (non dal codice dei kernel): verificano che i kernel calcolino la cosa giusta;
 *   2. proprieta' di bit-esattezza: bf16 == f32 sulla copia allargata, matmul_mxfp4 ==
 *      dequant+matmul, e `--dump FILE` che scrive i bit di tutte le uscite per confrontare
 *      build diverse (scalare / NEON / AVX2 / OpenMP) con run_bitexact.sh.
 *
 * Ingressi sintetici deterministici (xorshift64*): nessun file esterno, nessun peso di
 * terzi nel repo.
 */
#include "llmcpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_s = 0x9E3779B97F4A7C15ull;
static uint64_t rnd64(void) { g_s ^= g_s >> 12; g_s ^= g_s << 25; g_s ^= g_s >> 27; return g_s * 2685821657736338717ull; }
static float rndf(float lo, float hi) { return lo + (hi - lo) * (float)((rnd64() >> 40) / 16777216.0); }
static void fill(float *p, size_t n, float lo, float hi) { for (size_t i = 0; i < n; i++) p[i] = rndf(lo, hi); }

static int g_pass = 0, g_fail = 0;
static FILE *g_dump = NULL;

static void check(const char *name, int ok, double worst)
{
    printf("  %s  %-34s worst=%.3g\n", ok ? "PASS" : "FAIL", name, worst);
    if (ok) g_pass++; else g_fail++;
}

/* errore relativo con pavimento assoluto */
static double relerr(double got, double want) { return fabs(got - want) / (fabs(want) + 1e-6); }

static void dump(const char *tag, const float *p, size_t n)
{
    if (!g_dump) return;
    fprintf(g_dump, "%s %zu", tag, n);
    for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, p + i, 4); fprintf(g_dump, " %08x", u); }
    fputc('\n', g_dump);
}

static const float E2M1[16] = { 0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6 };

/* peso MXFP4 secondo la specifica OCP MX, indipendente dal kernel */
static double mx_weight(const unsigned char *pr, const unsigned char *sr, int i, int group)
{
    unsigned char b = pr[i >> 1];
    unsigned char nib = (i & 1) ? (b >> 4) : (b & 15);
    unsigned char s = sr[i / group];
    return s == 255 ? 0.0 : (double)E2M1[nib] * ldexp(1.0, (int)s - 127);
}

static void t_rmsnorm(void)
{
    enum { N = 1000 };
    float x[N], w[N], y[N]; fill(x, N, -3, 3); fill(w, N, 0.5f, 1.5f);
    llmcpu_rmsnorm(y, x, w, N, 1e-5f);
    double ss = 0; for (int i = 0; i < N; i++) ss += (double)x[i] * x[i];
    double inv = 1.0 / sqrt(ss / N + 1e-5), worst = 0;
    for (int i = 0; i < N; i++) { double e = relerr(y[i], (double)w[i] * x[i] * inv); if (e > worst) worst = e; }
    check("rmsnorm vs double", worst < 1e-6, worst); dump("rmsnorm", y, N);
}

static void t_situ(void)
{
    enum { N = 513 };
    float x[2 * N], y[N]; fill(x, 2 * N, -20, 20);
    const float b1 = 4.f, b2 = 25.f;
    llmcpu_situ_glu(y, x, N, b1, b2);
    double worst = 0;
    for (int i = 0; i < N; i++) {
        double g = x[i], u = x[N + i];
        double a = b1 * tanh(g / b1) / (1.0 + exp(-g)), uu = b2 * tanh(u / b2);
        double e = relerr(y[i], a * uu); if (e > worst) worst = e;
    }
    check("situ_glu vs double", worst < 1e-5, worst); dump("situ", y, N);
}

static void t_shortconv(void)
{
    enum { C = 37, K = 4, T = 9 };
    float x[T * C], w[C * K], y[T * C], st[C * (K - 1)] = {0}, y2[T * C], st2[C * (K - 1)] = {0};
    fill(x, T * C, -2, 2); fill(w, C * K, -1, 1);
    llmcpu_shortconv(y, x, w, NULL, C, K, T);
    double worst = 0;
    for (int t = 0; t < T; t++) for (int c = 0; c < C; c++) {
        double acc = 0;
        for (int j = 0; j < K; j++) { int tt = t - (K - 1) + j; double xv = tt >= 0 ? x[tt * C + c] : 0.0; acc += (double)w[c * K + j] * xv; }
        double e = relerr(y[t * C + c], acc / (1.0 + exp(-acc))); if (e > worst) worst = e;
    }
    check("shortconv vs double", worst < 1e-5, worst);
    /* stato portato: T passi in un colpo == T chiamate da 1 col carry dello stato */
    for (int t = 0; t < T; t++) llmcpu_shortconv(y2 + t * C, x + t * C, w, st2, C, K, 1);
    int same = memcmp(y, y2, sizeof y) == 0;
    check("shortconv carry == one-shot (bit)", same, 0); (void)st;
    dump("shortconv", y, T * C);
}

static void t_decay_step(void)
{
    enum { H = 3, D = 8, DK = 16, DV = 12 };
    float z[H * D], A[H], dtb[H * D], g[H * D], al[H * D];
    fill(z, H * D, -3, 3); fill(A, H, -1, 1); fill(dtb, H * D, -1, 1);
    llmcpu_kda_decay(g, al, z, A, dtb, H, D, -5.f);
    double worst = 0;
    for (int h = 0; h < H; h++) for (int d = 0; d < D; d++) {
        double zz = (double)z[h * D + d] + dtb[h * D + d];
        double gg = -5.0 / (1.0 + exp(-exp((double)A[h]) * zz));
        double e = relerr(g[h * D + d], gg); if (e > worst) worst = e;
        e = relerr(al[h * D + d], exp(gg)); if (e > worst) worst = e;
    }
    check("kda_decay vs double", worst < 1e-5, worst); dump("kda_g", g, H * D);

    float S[DK * DV], q[DK], k[DK], v[DV], alpha[DK], o[DV];
    fill(S, DK * DV, -1, 1); fill(q, DK, -1, 1); fill(k, DK, -1, 1); fill(v, DV, -1, 1); fill(alpha, DK, 0.5f, 1.f);
    double R[DK][DV], ro[DV]; for (int i = 0; i < DK; i++) for (int j = 0; j < DV; j++) R[i][j] = S[i * DV + j];
    const double beta = 0.37;
    llmcpu_kda_step(S, o, q, k, v, alpha, (float)beta, DK, DV);
    for (int i = 0; i < DK; i++) for (int j = 0; j < DV; j++) R[i][j] *= alpha[i];
    double u[DV]; for (int j = 0; j < DV; j++) { u[j] = 0; for (int i = 0; i < DK; i++) u[j] += R[i][j] * k[i]; }
    for (int i = 0; i < DK; i++) for (int j = 0; j < DV; j++) R[i][j] += (double)k[i] * beta * ((double)v[j] - u[j]);
    for (int j = 0; j < DV; j++) { ro[j] = 0; for (int i = 0; i < DK; i++) ro[j] += R[i][j] * q[i]; }
    worst = 0;
    for (int j = 0; j < DV; j++) { double e = fabs(o[j] - ro[j]); if (e > worst) worst = e; }
    for (int i = 0; i < DK; i++) for (int j = 0; j < DV; j++) { double e = fabs(S[i * DV + j] - R[i][j]); if (e > worst) worst = e; }
    /* errore ASSOLUTO: lo stato S e' float, il riferimento double; grandezze O(1) */
    check("kda_step (decay,read,write,out)", worst < 1e-6, worst); dump("kda_o", o, DV); dump("kda_S", S, DK * DV);
}

static void t_matmul(void)
{
    const int in = 1003, out = 131;   /* in dispari/non multiplo di 4: copre la coda scalare */
    float *x = malloc(in * 4), *W = malloc((size_t)in * out * 4), *y = malloc(out * 4), *y2 = malloc(out * 4);
    uint16_t *B = malloc((size_t)in * out * 2); float *Wb = malloc((size_t)in * out * 4);
    fill(x, in, -1, 1);
    for (size_t i = 0; i < (size_t)in * out; i++) { B[i] = (uint16_t)(rnd64() >> 48); /* anche NaN/Inf possibili: evita */
        if ((B[i] & 0x7f80) == 0x7f80) B[i] &= 0x3fff; uint32_t u = (uint32_t)B[i] << 16; memcpy(&Wb[i], &u, 4); }
    fill(W, (size_t)in * out, -1, 1);
    llmcpu_matmul(y, x, W, in, out);
    double worst = 0;
    for (int o = 0; o < out; o++) { double a = 0; for (int i = 0; i < in; i++) a += (double)W[(size_t)o * in + i] * x[i];
        double e = relerr(y[o], a); if (e > worst) worst = e; }
    check("matmul f32 vs double", worst < 1e-5, worst); dump("matmul", y, out);
    llmcpu_matmul_bf16(y, x, B, in, out);
    llmcpu_matmul(y2, x, Wb, in, out);
    check("matmul bf16 == f32(widened) (bit)", memcmp(y, y2, out * 4) == 0, 0); dump("matmul_bf16", y, out);
    free(x); free(W); free(y); free(y2); free(B); free(Wb);
}

static void t_mxfp4(void)
{
    const int groups[] = { 32, 16, 64 };
    for (int gi = 0; gi < 3; gi++) {
        const int group = groups[gi], in = 3 * group * 5 + (group == 32 ? 64 : 0), rows = 67;
        const int pcols = in / 2, ngrp = (in + group - 1) / group;
        unsigned char *P = malloc((size_t)rows * pcols), *S = malloc((size_t)rows * ngrp);
        float *x = malloc(in * 4), *y = malloc(rows * 4), *deq = malloc((size_t)rows * in * 4), *y2 = malloc(rows * 4);
        for (size_t i = 0; i < (size_t)rows * pcols; i++) P[i] = (unsigned char)rnd64();
        for (size_t i = 0; i < (size_t)rows * ngrp; i++) S[i] = (unsigned char)(120 + rnd64() % 15);   /* 2^-7..2^7 */
        fill(x, in, -1, 1);
        llmcpu_matmul_mxfp4(y, x, P, S, in, rows, group);
        double worst = 0;
        for (int r = 0; r < rows; r++) { double a = 0;
            for (int i = 0; i < in; i++) a += mx_weight(P + (size_t)r * pcols, S + (size_t)r * ngrp, i, group) * x[i];
            double e = relerr(y[r], a); if (e > worst) worst = e; }
        char nm[64]; snprintf(nm, sizeof nm, "mxfp4 matmul vs spec (g=%d)", group);
        check(nm, worst < 1e-5, worst); char tg[32]; snprintf(tg, sizeof tg, "mxfp4_g%d", group); dump(tg, y, rows);
        llmcpu_mxfp4_dequant(deq, P, S, rows, pcols, group);
        int exact = 1;
        for (int r = 0; r < rows && exact; r++) for (int i = 0; i < in; i++)
            if (deq[(size_t)r * in + i] != (float)mx_weight(P + (size_t)r * pcols, S + (size_t)r * ngrp, i, group)) { exact = 0; break; }
        snprintf(nm, sizeof nm, "mxfp4 dequant == spec (g=%d)", group); check(nm, exact, 0);
        llmcpu_matmul(y2, x, deq, in, rows);
        double w2 = 0; for (int r = 0; r < rows; r++) { double e = relerr(y[r], y2[r]); if (e > w2) w2 = e; }
        snprintf(nm, sizeof nm, "mxfp4 direct ~ dequant+matmul (g=%d)", group); check(nm, w2 < 1e-5, w2);
        free(P); free(S); free(x); free(y); free(deq); free(y2);
    }
}

int main(int argc, char **argv)
{
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--dump")) { g_dump = fopen(argv[i + 1], "w"); if (!g_dump) { perror("dump"); return 2; } }
    printf("llmcpu tests (ABI %u)\n", LLMCPU_ABI_VERSION);
    t_rmsnorm(); t_situ(); t_shortconv(); t_decay_step(); t_matmul(); t_mxfp4();
    if (g_dump) fclose(g_dump);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
