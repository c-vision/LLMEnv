/* llmcpu.h - kernel numerici CPU puri (C99), deterministici, per LLMEnv.
 *
 * Derivati dai kernel foglia di kimi-k3-in-c (Apache-2.0, vedi ../NOTICE). Nessuna
 * dipendenza oltre libm (e OpenMP, opzionale). Nessun grafo forward, nessuna
 * architettura cablata: sono i mattoni su cui un backend CPU guidato dai .gmbarch
 * (LLMEngine) costruira' il forward.
 *
 * CONTRATTO: compilare con -ffp-contract=off e senza -ffast-math. Accumulo in double.
 * I percorsi scalare / AVX2 / NEON / OpenMP danno risultati BIT-IDENTICI (vedi
 * tests/test_llmcpu.c e tests/run_bitexact.sh).
 */
#ifndef LLMCPU_H
#define LLMCPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLMCPU_ABI_VERSION 1u

/* y = w * x / sqrt(mean(x^2) + eps). eps DENTRO la radice; accumulo double. */
void llmcpu_rmsnorm(float *y, const float *x, const float *w, int n, float eps);

/* SiTU-GLU su un input di 2*n elementi [gate | up]:
 *   a = b1 * tanh(gate / b1) * sigmoid(gate)   (sigmoid sul gate NON limitato)
 *   u = b2 * tanh(up / b2)
 *   y = a * u */
void llmcpu_situ_glu(float *y, const float *x, int n, float b1, float b2);

/* Convoluzione causale depthwise con SiLU fusa. w e' [channels][k]; state contiene i
 * (k-1) ingressi precedenti per canale ed e' AGGIORNATO IN PLACE; state = NULL => storia
 * nulla (inizio sequenza). */
void llmcpu_shortconv(float *y, const float *x, const float *w, float *state,
                      int channels, int k, int T);

/* Catena di decadimento KDA, per testa h e canale d:
 *   z = ...; g = lb * sigmoid(exp(A_log[h]) * z); alpha = exp(g) */
void llmcpu_kda_decay(float *g, float *alpha, const float *z, const float *A_log,
                      const float *dt_bias, int H, int D, float lb);

/* Un passo di ricorrenza KDA per una testa. S e' [dk][dv] row-major. L'ORDINE E' VINCOLANTE:
 *   1. decay S[i][:] *= alpha[i]   2. u = S^T k   3. S += k (beta*(v-u))^T   4. o = S^T q
 * q deve arrivare gia' scalato di dk^-0.5. dv <= 256 (buffer automatico) oppure heap. */
void llmcpu_kda_step(float *S, float *o, const float *q, const float *k,
                     const float *v, const float *alpha, float beta, int dk, int dv);

/* y[out] = W[out][in] . x[in]; W row-major f32, nessun bias. */
void llmcpu_matmul(float *y, const float *x, const float *W, int in, int out);

/* Come llmcpu_matmul con W in bf16, allargato in lettura (shift esatto di 16 bit):
 * identico bit-a-bit a llmcpu_matmul su una copia f32 degli stessi pesi. */
void llmcpu_matmul_bf16(float *y, const float *x, const uint16_t *W, int in, int out);

/* MXFP4 (OCP MX): pesi a 4 bit E2M1, una scala E8M0 ogni `group` pesi (group <= 64).
 * packed: `rows` righe da in/2 byte (due elementi per byte, nibble basso per primo);
 * scales: `rows` righe da ceil(in/group) byte, peso = E2M1[nibble] * 2^(scala-127).
 * `in` deve essere pari. Il matmul legge i nibble DIRETTAMENTE (nessuna dequantizzazione
 * in memoria). */
void llmcpu_matmul_mxfp4(float *y, const float *x, const unsigned char *packed,
                         const unsigned char *scales, int in, int rows, int group);

/* Dequantizza una matrice MXFP4 in f32 (diagnostica/riferimento): rows righe, pcols byte
 * per riga (= in/2); out e' [rows][2*pcols]. Scala E8M0 = 255 (NaN per specifica) -> 0. */
void llmcpu_mxfp4_dequant(float *out, const unsigned char *packed,
                          const unsigned char *scales, int rows, int pcols, int group);

#ifdef __cplusplus
}
#endif
#endif /* LLMCPU_H */
