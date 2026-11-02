/* ============================================================================
 * llm_mlx_session_logprob.c — dominio LOGPROBS (ABI v2): log p(token) alla posizione "pending".
 *
 * Riusa la stessa distribuzione di final_step (final_norm + lm_head + softcap) e la normalizza
 * in log-softmax in host. Non modifica MAI lo stato della sessione: legge pending_h (come
 * greedy_prob) e restituisce. Per questo e' sicuro chiamarla PRIMA di un passo di generate per
 * catturare la logprob del token che lo step emettera'.
 *
 * generate_probs cuce il tutto in un helper: snapshot della distribuzione -> generate(1) ->
 * log p(id emesso). Esatta anche con sampling, perche' l'id emesso e' cercato nella distribuzione
 * PRE-step del modello.
 * ============================================================================ */
#include "llmengine.h"
#include "llmengine_mlx.h"
#include "llm_mlx_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Logits (f32, host) alla posizione pending + logsumexp. Scrive *out_logits (malloc, vocab float;
 * il chiamante libera) e *out_logsumexp. Ritorna vocab (>0) o -1 su errore. Non tocca lo stato. */
static int position_logits_host(LlmMlxSession* s, float** out_logits, double* out_logsumexp) {
    if (s == NULL || out_logits == NULL || out_logsumexp == NULL) return -1;
    if (!s->has_pending) return -1;
    LlmMlxModel* m = s->model;

    /* Modello DELEGATO (DS4/DS4.1): logprob non esposto dall'ABI a 9 metodi -> non supportato. */
    if (m->deleg) return -1;

    OutputTensors t;
    if (!load_output_tensors(m, &t)) return -1;
    mlx_array normed = mlx_array_new();
    bool ok = llm_mlx_final_norm(m, s->pending_h, t.final_norm_w, &normed);
    mlx_array logits = mlx_array_new();
    /* Ternary-Bonsai: lm_head e' elencato -> si ruota il suo ingresso (come final_step). */
    if (ok) ok = llm_bonsai_rotate(&normed, m, -1, "lm_head.weight", false);
    if (ok) ok = quantized_linear_cfg(&logits, normed, t.out_w, t.out_s, t.out_b,
                                      (m->lmhead_q_group>0?m->lmhead_q_group:m->cfg.quant_group_size), (m->lmhead_q_bits>0?m->lmhead_q_bits:m->cfg.quant_bits), m->cfg.quant_mode, m->stream);
    mlx_array capped = mlx_array_new();
    if (ok && m->cfg.final_logit_softcap > 0.0f) {
        ok = llm_mlx_logit_softcap(&capped, logits, m->cfg.final_logit_softcap, m->stream);
    } else if (ok) {
        ok = mlx_array_set(&capped, logits) == 0;
    }
    /* Scala dei logits finali (granitemoehybrid: logits_scaling; falcon_h1: lm_head/embed mult).
     * position_logits_host (topk/logprob/entropy) deve applicarla come final_step. */
    if (ok && m->cfg.falcon_h1_out_scale > 0.0f && m->cfg.falcon_h1_out_scale != 1.0f) {
        mlx_array sc = mlx_array_new_float32(m->cfg.falcon_h1_out_scale);
        mlx_array cc = mlx_array_new();
        ok = mlx_multiply(&cc, capped, sc, m->stream) == 0;
        if (ok) mlx_array_set(&capped, cc);
        mlx_array_free(sc); mlx_array_free(cc);
    }
    mlx_array capped32 = mlx_array_new();
    if (ok) ok = llm_mlx_logits_f32(&capped32, capped, m->stream);
    if (ok) ok = mlx_array_eval(capped32) == 0;

    float* lg = NULL;
    int V = 0;
    if (ok) {
        const float* d = mlx_array_data_float32(capped32);
        size_t n = mlx_array_size(capped32);
        ok = (d != NULL && n > 0);
        if (ok) {
            V = (int)n;
            lg = (float*)malloc((size_t)V * sizeof(float));
            if (!lg) ok = false;
            else memcpy(lg, d, (size_t)V * sizeof(float));
        }
    }
    mlx_array_free(normed);
    mlx_array_free(logits);
    mlx_array_free(capped);
    mlx_array_free(capped32);
    free_output_tensors(&t);
    if (!ok || lg == NULL) { free(lg); return -1; }

    double mx = lg[0];
    for (int i = 1; i < V; i++) if (lg[i] > mx) mx = lg[i];
    double sum = 0.0;
    for (int i = 0; i < V; i++) sum += exp((double)lg[i] - mx);
    *out_logits = lg;
    *out_logsumexp = mx + log(sum);
    return V;
}

int llm_ai_mlx_session_logprob_of(llm_ai_mlx_session_handle handle, int32_t token_id,
                                  float* out_logprob) {
    if (handle == NULL || out_logprob == NULL) return -1;
    LlmMlxSession* s = (LlmMlxSession*)handle;
    float* lg = NULL;
    double lse = 0.0;
    int V = position_logits_host(s, &lg, &lse);
    if (V <= 0) { free(lg); return -1; }
    if (token_id < 0 || token_id >= V) { free(lg); return -1; }
    *out_logprob = (float)((double)lg[token_id] - lse);
    free(lg);
    return 0;
}

int llm_ai_mlx_session_last_logprob(llm_ai_mlx_session_handle handle, float* out_logprob) {
    if (handle == NULL || out_logprob == NULL) return -1;
    LlmMlxSession* s = (LlmMlxSession*)handle;
    if (!s->has_pending) return -1;
    float* lg = NULL;
    double lse = 0.0;
    int V = position_logits_host(s, &lg, &lse);
    if (V <= 0) { free(lg); return -1; }
    int32_t id = s->pending_next_id;
    if (id < 0 || id >= V) { free(lg); return -1; }
    *out_logprob = (float)((double)lg[id] - lse);
    free(lg);
    return 0;
}

int llm_ai_mlx_session_topk(llm_ai_mlx_session_handle handle, int k, int32_t* out_ids,
                            float* out_logprobs) {
    if (handle == NULL || k <= 0 || out_ids == NULL || out_logprobs == NULL) return -1;
    LlmMlxSession* s = (LlmMlxSession*)handle;
    float* lg = NULL;
    double lse = 0.0;
    int V = position_logits_host(s, &lg, &lse);
    if (V <= 0) { free(lg); return -1; }
    if (k > V) k = V;
    /* Selezione dei k logits maggiori mantenendo l'ordine decrescente per inserimento: i k
     * migliori finora stanno in [0,k) e l'ultimo e' il minimo del gruppo. O(V*k), con k
     * richiesto piccolo (top_logprobs tipico <= 20). */
    for (int i = 0; i < k; i++) { out_ids[i] = -1; out_logprobs[i] = -INFINITY; }
    for (int v = 0; v < V; v++) {
        float x = lg[v];
        if (x <= out_logprobs[k - 1]) continue;
        int j = k - 1;
        while (j > 0 && out_logprobs[j - 1] < x) {
            out_logprobs[j] = out_logprobs[j - 1];
            out_ids[j] = out_ids[j - 1];
            j--;
        }
        out_logprobs[j] = x;
        out_ids[j] = v;
    }
    /* Da logit a log-softmax: log p = logit - logsumexp (stesso denominatore del campione). */
    for (int i = 0; i < k; i++)
        if (out_ids[i] >= 0) out_logprobs[i] = (float)((double)out_logprobs[i] - lse);
    free(lg);
    return k;
}

int llm_ai_mlx_session_generate_probs(llm_ai_mlx_session_handle handle, int max_new, int32_t eos,
                                      int32_t* out_ids, float* out_logprobs) {
    if (handle == NULL || max_new <= 0 || out_ids == NULL || out_logprobs == NULL) return -1;
    LlmMlxSession* s = (LlmMlxSession*)handle;
    int n = 0;
    for (int i = 0; i < max_new; i++) {
        /* 1. distribuzione del modello alla posizione di partenza di QUESTO step. */
        float* lg = NULL;
        double lse = 0.0;
        int V = position_logits_host(s, &lg, &lse);
        if (V <= 0) { free(lg); return (n > 0) ? n : -1; }
        /* 2. passo di generate standard (rispetta sampling/async/eos come generate_ids). */
        int32_t id = 0;
        int got = llm_ai_mlx_session_generate(handle, 1, eos, &id);
        if (got < 0) { free(lg); return (n > 0) ? n : -1; }
        if (got == 0) { free(lg); break; }   /* EOS non emesso: come generate */
        out_ids[i] = id;
        out_logprobs[i] = (id >= 0 && id < V) ? (float)((double)lg[id] - lse) : 0.0f;
        free(lg);
        n++;
    }
    return n;
}

/* Entropia (bit) della distribuzione completa alla posizione pending. Usata per il logits report.
 * Ritorna 0 e scrive *out_entropy (-1.0 se non calcolabile). */
int llm_ai_mlx_session_entropy(llm_ai_mlx_session_handle handle, float* out_entropy) {
    if (handle == NULL || out_entropy == NULL) return -1;
    LlmMlxSession* s = (LlmMlxSession*)handle;
    float* lg = NULL; double lse = 0.0;
    int V = position_logits_host(s, &lg, &lse);
    if (V <= 0) { free(lg); *out_entropy = -1.0f; return -1; }
    double H = 0.0;
    for (int i = 0; i < V; i++) { double p = exp((double)lg[i] - lse); if (p > 1e-12) H -= p * log(p); }
    *out_entropy = (float)(H / log(2.0));
    free(lg);
    return 0;
}

/* ============================================================================
 * DECIDE (ABI v8, CAP_DECIDE) — readout batch di N opzioni a token singolo.
 *
 * L'upstream ms-swift (decision model) impone il vincolo HARD "un token per opzione":
 * la distribuzione del modello all'ultima posizione reale viene letta UNA volta e si
 * raccolgono le log-prob dei token-opzione. Lo score calibrato è
 *     z_k = (logprob_k + bias_k) / (head_T * T_k)
 * e la probabilità è la softmax mascherata sulle sole opzioni della domanda (i pad a -inf).
 * bias/T sono INPUT del chiamante (scoring_head.json): il motore non incorpora artefatti PUL.
 * Il piano NON modifica lo stato della sessione: `run` è ripetibile.
 * ============================================================================ */

typedef struct {
    LlmEngineDecideOption* options;
    int n_options;
    float head_temperature;
    llm_ai_mlx_session_handle session;
} LlmMlxDecidePlan;

/* Softmax mascherata sulle opzioni: z_k = (logprob_k + bias_k) / (head_T * T_k); i pad
 * (option_token_id < 0) restano a probabilità 0. Model-free, quindi testabile senza pesi. */
static void llm_mlx_decide_softmax(const float* logprob, const LlmEngineDecideOption* opts,
                                   int n, float head_t, float* out_prob, int* out_argmax) {
    double maxz = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (opts[i].option_token_id < 0) continue;
        double t = (double)(opts[i].temperature > 0.0f ? opts[i].temperature : 1.0f)
                 * (double)(head_t > 0.0f ? head_t : 1.0f);
        double z = ((double)logprob[i] + (double)opts[i].bias) / t;
        if (z > maxz) maxz = z;
    }
    if (!isfinite(maxz)) {
        for (int i = 0; i < n; i++) out_prob[i] = 0.0f;
        *out_argmax = -1;
        return;
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        if (opts[i].option_token_id < 0) { out_prob[i] = 0.0f; continue; }
        double t = (double)(opts[i].temperature > 0.0f ? opts[i].temperature : 1.0f)
                 * (double)(head_t > 0.0f ? head_t : 1.0f);
        double z = ((double)logprob[i] + (double)opts[i].bias) / t;
        sum += exp(z - maxz);
    }
    int arg = -1;
    double best = -1.0;
    for (int i = 0; i < n; i++) {
        if (opts[i].option_token_id < 0) { out_prob[i] = 0.0f; continue; }
        double t = (double)(opts[i].temperature > 0.0f ? opts[i].temperature : 1.0f)
                 * (double)(head_t > 0.0f ? head_t : 1.0f);
        double z = ((double)logprob[i] + (double)opts[i].bias) / t;
        double p = exp(z - maxz) / sum;
        out_prob[i] = (float)p;
        if (p > best) { best = p; arg = i; }
    }
    *out_argmax = arg;
}

int llm_ai_mlx_session_logprob_many(llm_ai_mlx_session_handle handle, const int32_t* ids,
                                    int n, float* out_logprob) {
    if (handle == NULL || ids == NULL || n <= 0 || out_logprob == NULL) return -1;
    LlmMlxSession* s = (LlmMlxSession*)handle;
    float* lg = NULL;
    double lse = 0.0;
    int V = position_logits_host(s, &lg, &lse);
    if (V <= 0) { free(lg); return -1; }
    for (int i = 0; i < n; i++) {
        int32_t id = ids[i];
        if (id < 0) { out_logprob[i] = -INFINITY; continue; }   /* pad: assente */
        if (id >= V) { free(lg); return -1; }
        out_logprob[i] = (float)((double)lg[id] - lse);
    }
    free(lg);
    return 0;
}

void* llm_ai_mlx_decide_plan_create(llm_ai_mlx_session_handle handle,
                                    const LlmEngineDecideOption* options, int n_options,
                                    float head_temperature) {
    if (handle == NULL || options == NULL || n_options <= 0 || n_options > 256) return NULL;
    int valid = 0;
    for (int i = 0; i < n_options; i++) {
        if (options[i].option_token_id < -1) return NULL;
        if (options[i].option_token_id >= 0) valid++;
    }
    if (valid == 0) return NULL;

    LlmMlxDecidePlan* p = (LlmMlxDecidePlan*)calloc(1, sizeof(LlmMlxDecidePlan));
    if (p == NULL) return NULL;
    p->options = (LlmEngineDecideOption*)malloc((size_t)n_options * sizeof(LlmEngineDecideOption));
    if (p->options == NULL) { free(p); return NULL; }
    memcpy(p->options, options, (size_t)n_options * sizeof(LlmEngineDecideOption));
    p->n_options = n_options;
    p->head_temperature = (head_temperature > 0.0f) ? head_temperature : 1.0f;
    p->session = handle;
    return p;
}

void llm_ai_mlx_decide_plan_free(void* plan) {
    LlmMlxDecidePlan* p = (LlmMlxDecidePlan*)plan;
    if (p == NULL) return;
    free(p->options);
    free(p);
}

int llm_ai_mlx_decide_plan_run(void* plan, float* out_logprob, float* out_prob, int* out_argmax) {
    LlmMlxDecidePlan* p = (LlmMlxDecidePlan*)plan;
    if (p == NULL || p->session == NULL || p->options == NULL ||
        out_logprob == NULL || out_prob == NULL || out_argmax == NULL) return -1;

    int32_t* ids = (int32_t*)malloc((size_t)p->n_options * sizeof(int32_t));
    if (ids == NULL) return -1;
    for (int i = 0; i < p->n_options; i++) ids[i] = p->options[i].option_token_id;
    int rc = llm_ai_mlx_session_logprob_many(p->session, ids, p->n_options, out_logprob);
    free(ids);
    if (rc != 0) return -1;

    llm_mlx_decide_softmax(out_logprob, p->options, p->n_options, p->head_temperature,
                           out_prob, out_argmax);
    return 0;
}

int llm_ai_mlx_decide_selftest(char* out, size_t cap) {
    int fails = 0;
    char line[256];
    size_t used = 0;
#define DEC_OUT(...) do { if (cap > used) { int _n = snprintf(line, sizeof(line), __VA_ARGS__); \
        if (_n > 0) { size_t _c = (size_t)_n; if (_c > cap - used - 1) _c = cap - used - 1; \
        memcpy(out + used, line, _c); used += _c; out[used] = 0; } } } while (0)

    /* 1. logprob uguali -> uniforme, argmax 0 */
    {
        LlmEngineDecideOption o[2] = {{100, 0.0f, 1.0f}, {101, 0.0f, 1.0f}};
        float lp[2] = {0.0f, 0.0f}, pr[2]; int arg = -1;
        llm_mlx_decide_softmax(lp, o, 2, 1.0f, pr, &arg);
        if (!(fabsf(pr[0] - 0.5f) < 1e-4f && fabsf(pr[1] - 0.5f) < 1e-4f && arg == 0)) fails++;
        DEC_OUT("equal: p0=%.6f p1=%.6f argmax=%d\n", pr[0], pr[1], arg);
    }
    /* 2. logprob [0, ln3] -> [0.25, 0.75], argmax 1 */
    {
        LlmEngineDecideOption o[2] = {{100, 0.0f, 1.0f}, {101, 0.0f, 1.0f}};
        float lp[2] = {0.0f, 1.0986123f}, pr[2]; int arg = -1;
        llm_mlx_decide_softmax(lp, o, 2, 1.0f, pr, &arg);
        if (!(fabsf(pr[0] - 0.25f) < 1e-4f && fabsf(pr[1] - 0.75f) < 1e-4f && arg == 1)) fails++;
        DEC_OUT("ln3: p0=%.6f p1=%.6f argmax=%d\n", pr[0], pr[1], arg);
    }
    /* 3. bias[0]=1 -> p0=e/(e+1) */
    {
        LlmEngineDecideOption o[2] = {{100, 1.0f, 1.0f}, {101, 0.0f, 1.0f}};
        float lp[2] = {0.0f, 0.0f}, pr[2]; int arg = -1;
        llm_mlx_decide_softmax(lp, o, 2, 1.0f, pr, &arg);
        if (!(fabsf(pr[0] - 0.7310586f) < 1e-4f && arg == 0)) fails++;
        DEC_OUT("bias: p0=%.6f p1=%.6f argmax=%d\n", pr[0], pr[1], arg);
    }
    /* 4. T=2 su ln3 -> 3^0.5/(1+3^0.5) */
    {
        LlmEngineDecideOption o[2] = {{100, 0.0f, 1.0f}, {101, 0.0f, 2.0f}};
        float lp[2] = {0.0f, 1.0986123f}, pr[2]; int arg = -1;
        llm_mlx_decide_softmax(lp, o, 2, 1.0f, pr, &arg);
        float want = 1.7320508f / (1.0f + 1.7320508f);
        if (!(fabsf(pr[1] - want) < 1e-4f && arg == 1)) fails++;
        DEC_OUT("temp2: p0=%.6f p1=%.6f argmax=%d\n", pr[0], pr[1], arg);
    }
    /* 5. pad (-1) -> prob 0 e argmax sulla sola opzione valida */
    {
        LlmEngineDecideOption o[2] = {{100, 0.0f, 1.0f}, {-1, 0.0f, 1.0f}};
        float lp[2] = {0.0f, 0.0f}, pr[2]; int arg = -1;
        llm_mlx_decide_softmax(lp, o, 2, 1.0f, pr, &arg);
        if (!(fabsf(pr[0] - 1.0f) < 1e-6f && pr[1] == 0.0f && arg == 0)) fails++;
        DEC_OUT("pad: p0=%.6f p1=%.6f argmax=%d\n", pr[0], pr[1], arg);
    }
    /* 6. head_T=2 su ln3 -> 3^0.5/(1+3^0.5) */
    {
        LlmEngineDecideOption o[2] = {{100, 0.0f, 1.0f}, {101, 0.0f, 1.0f}};
        float lp[2] = {0.0f, 1.0986123f}, pr[2]; int arg = -1;
        llm_mlx_decide_softmax(lp, o, 2, 2.0f, pr, &arg);
        float want = 1.7320508f / (1.0f + 1.7320508f);
        if (!(fabsf(pr[1] - want) < 1e-4f && arg == 1)) fails++;
        DEC_OUT("headT2: p0=%.6f p1=%.6f argmax=%d\n", pr[0], pr[1], arg);
    }
#undef DEC_OUT
    if (out != NULL && cap > 0 && used == 0) out[0] = 0;
    return fails == 0 ? 0 : -1;
}
