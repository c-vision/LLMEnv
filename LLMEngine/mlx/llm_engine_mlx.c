/* llm_engine_mlx.c — adapter del motore MLX all'ABI comune `llmengine`.
 * Delega 1:1 alle funzioni native `llm_ai_mlx_*` (nessuna logica duplicata). MLX lavora a
 * token-id: caps = IDS (la tokenizzazione sta a monte, in C#). */
#include "llmengine.h"
#include "llmengine_mlx.h"
#include "llm_engine_opts.h"
#include <stdio.h>
#include <string.h>

/* Opzione comune `device=cpu`: il motore MLX gira solo sulla GPU Apple. Si RIFIUTA con un messaggio
 * esplicito invece di ignorare in silenzio la richiesta e usare comunque la GPU. */
static LlmEngineLlmModel mlx_load(const char* path) {
    char dev[16] = {0};
    if (llm_ai_mlx_opt_get_str("device", dev, (int)sizeof dev) == 0 && strcmp(dev, "cpu") == 0) {
        fprintf(stderr, "[mlx] device=cpu non supportato dal motore MLX (solo GPU Apple). "
                        "Usare un GGUF col ramo llama.cpp, oppure device=auto.\n");
        return NULL;
    }
    return (LlmEngineLlmModel)llm_ai_mlx_load_model(path);
}
static void        mlx_free(LlmEngineLlmModel m)    { llm_ai_mlx_free_model((llm_ai_mlx_model_handle)m); }
static LlmEngineLlmSession mlx_sess(LlmEngineLlmModel m)  { return (LlmEngineLlmSession)llm_ai_mlx_create_session((llm_ai_mlx_model_handle)m); }
static void        mlx_dsess(LlmEngineLlmSession s) { llm_ai_mlx_destroy_session((llm_ai_mlx_session_handle)s); }

static int mlx_append_ids(LlmEngineLlmSession s, const int32_t* ids, int n) {
    return llm_ai_mlx_session_append((llm_ai_mlx_session_handle)s, ids, n);
}
static int mlx_generate_ids(LlmEngineLlmSession s, int max_new, int32_t eos, int32_t* out) {
    return llm_ai_mlx_session_generate((llm_ai_mlx_session_handle)s, max_new, eos, out);
}
static int mlx_set_sampling(LlmEngineLlmSession s, const LlmEngineLlmSampling* sp) {
    if (sp == NULL) return -1;
    llm_ai_mlx_session_handle h = (llm_ai_mlx_session_handle)s;
    llm_ai_mlx_session_set_sampling(h, sp->temperature, sp->top_p, sp->top_k, sp->seed);
    llm_ai_mlx_session_set_repetition_penalty(h, sp->repetition_penalty);
    llm_ai_mlx_session_set_frequency_penalty(h, sp->frequency_penalty);
    llm_ai_mlx_session_set_presence_penalty(h, sp->presence_penalty);
    return 0;
}
static void mlx_free_str(char* p) { llm_ai_mlx_free_str(p); }

/* ABI v2 — LOGPROBS: delega 1:1 ai path nativi (distribuzione alla posizione pending). */
static int mlx_token_logprob(LlmEngineLlmSession s, int32_t token_id, float* out_logprob) {
    return llm_ai_mlx_session_logprob_of((llm_ai_mlx_session_handle)s, token_id, out_logprob);
}
static int mlx_last_logprob(LlmEngineLlmSession s, float* out_logprob) {
    return llm_ai_mlx_session_last_logprob((llm_ai_mlx_session_handle)s, out_logprob);
}
static int mlx_generate_ids_probs(LlmEngineLlmSession s, int max_new, int32_t eos,
                                  int32_t* out_ids, float* out_logprobs) {
    return llm_ai_mlx_session_generate_probs((llm_ai_mlx_session_handle)s, max_new, eos,
                                             out_ids, out_logprobs);
}

/* ABI v2 — CONSTRAINED: un token con argmax ristretto (nativo). */
static int mlx_generate_id_constrained(LlmEngineLlmSession s, const int32_t* allowed_ids, int n_allowed,
                                       int32_t* out_token_id) {
    return llm_ai_mlx_session_generate_constrained((llm_ai_mlx_session_handle)s, allowed_ids,
                                                   n_allowed, out_token_id);
}

/* ABI v3 — TOPK: distribuzione top-k alla posizione pending (nativo). */
static int mlx_token_topk(LlmEngineLlmSession s, int k, int32_t* out_ids, float* out_logprobs) {
    return llm_ai_mlx_session_topk((llm_ai_mlx_session_handle)s, k, out_ids, out_logprobs);
}

/* ABI v4 — EMBED IDS: mean-pool IDS-based (nativo, senza sessione del chiamante). */
static int mlx_embed_dim(LlmEngineLlmModel m) {
    return llm_ai_mlx_embed_dim((llm_ai_mlx_model_handle)m);
}
static int mlx_embed_ids(LlmEngineLlmModel m, const int32_t* ids, int n, float* out, int cap) {
    return llm_ai_mlx_embed_ids((llm_ai_mlx_model_handle)m, ids, n, out, cap);
}

/* ABI v5 — EXPERT SWAP: offload esperti da disco (scelta del consumer, nessun env). */
static void mlx_set_expert_swap(const char* dir) { llm_ai_mlx_set_moe_swap_dir(dir); }

/* ABI v6 — MASKED: argmax ristretto a una bitmask sul vocabolario (grammatica). */
/* ABI v7: statistiche di speculazione per la sessione (totals + AL + accept_h{i}). */
static int mlx_spec_stats(LlmEngineLlmSession s, LlmEngineLlmSpecStats* out) {
    if (s == NULL || out == NULL || out->size < (int32_t)sizeof(int32_t)) return -1;
    long long drafts = 0, accepted = 0; double rate = 0.0;
    if (llm_ai_mlx_session_spec_stats((llm_ai_mlx_session_handle)s, &drafts, &accepted, &rate) != 0) return -1;
    int prop[8], acc[8];
    int npos = llm_ai_mlx_session_spec_stats_pos((llm_ai_mlx_session_handle)s, prop, acc, 8);
    if (npos < 0) npos = 0;
    long long rounds = 0;
    {   /* i round sono nel campo omologo della sessione: letti via la variante pos (stessa struct) */
        extern long long llm_mlx_session_spec_rounds(void* session);   /* definita in llm_mlx_session_spec.c */
        rounds = llm_mlx_session_spec_rounds(s);
    }
    out->drafts = drafts; out->accepted = accepted; out->rate = rate;
    out->rounds = rounds;
    out->al = (rounds > 0) ? (double)accepted / (double)rounds : 1.0;
    out->npos = npos;
    for (int i = 0; i < 8; ++i) { out->proposed[i] = (i < npos) ? prop[i] : 0; out->accepted_pos[i] = (i < npos) ? acc[i] : 0; }
    return 0;
}

static int mlx_generate_id_masked(LlmEngineLlmSession s, const uint32_t* mask_words, int n_words, int32_t* out_token_id) {
    return llm_ai_mlx_session_generate_masked((llm_ai_mlx_session_handle)s, mask_words, n_words, out_token_id);
}

/* ABI v2 — KV: reset in-place + stats. */
static int mlx_kv_clear(LlmEngineLlmSession s) {
    return llm_ai_mlx_session_reset((llm_ai_mlx_session_handle)s);
}
static int mlx_kv_stats(LlmEngineLlmSession s, int* out_used, int* out_cap) {
    return llm_ai_mlx_session_kv_stats((llm_ai_mlx_session_handle)s, out_used, out_cap);
}

/* Estensioni opzionali (capacità MLX-specifiche): prefill a chunk, prefix cache radix, batching. */
static int mlx_set_prefill_chunk(LlmEngineLlmSession s, int chunk) {
    return llm_ai_mlx_session_set_prefill_chunk((llm_ai_mlx_session_handle)s, chunk);
}
static int mlx_append_ids_prefix(LlmEngineLlmModel m, LlmEngineLlmSession s, const int32_t* ids, int n, int min_match) {
    return llm_ai_mlx_session_append_auto_prefix((llm_ai_mlx_session_handle)s, (llm_ai_mlx_model_handle)m, ids, n, min_match);
}
static int mlx_save_prefix(LlmEngineLlmModel m, const char* name, LlmEngineLlmSession s) {
    return llm_ai_mlx_model_save_prefix((llm_ai_mlx_model_handle)m, name, (llm_ai_mlx_session_handle)s);
}
static int mlx_generate_batch(LlmEngineLlmSession* sess, int n, int max_new, int32_t eos, int32_t* out) {
    return llm_ai_mlx_session_generate_batch((llm_ai_mlx_session_handle*)sess, n, max_new, eos, out);
}

/* TRAIN/LoRA (CAP_LORA): adapter su (layer, proj) + cattura hidden. Oggi solo MLX. */
static void mlx_lora_clear(LlmEngineLlmModel m) { llm_ai_mlx_model_lora_clear((llm_ai_mlx_model_handle)m); }
static int mlx_lora_add(LlmEngineLlmModel m, int layer, const char* proj, int rank, float scale,
                        const float* a, const float* b, int in_dim, int out_dim) {
    return llm_ai_mlx_model_lora_add((llm_ai_mlx_model_handle)m, layer, proj, rank, scale, a, b, in_dim, out_dim);
}
static int mlx_lora_set_enabled(LlmEngineLlmModel m, int enabled) {
    return llm_ai_mlx_model_lora_set_enabled((llm_ai_mlx_model_handle)m, enabled != 0);
}
static int mlx_lora_load(LlmEngineLlmModel m, const char* path) { return llm_ai_mlx_model_lora_load((llm_ai_mlx_model_handle)m, path); }
static int mlx_capture_hidden(LlmEngineLlmSession s, const int32_t* ids, int n, float* out, int cap) {
    return llm_ai_mlx_session_capture_hidden((llm_ai_mlx_session_handle)s, ids, n, out, cap);
}

/* CAP_KV_MAX: imposta la capienza della KV-cache (contesto) a runtime, per qualunque modello. */
static int mlx_kv_set_max(LlmEngineLlmModel m, int n) {
    return llm_ai_mlx_model_set_kv_max((llm_ai_mlx_model_handle)m, n);
}

/* CAP_DECIDE (ABI v8): readout batch di opzioni + restricted softmax. */
static void* mlx_decide_plan_create(LlmEngineLlmSession s, const LlmEngineDecideOption* options,
                                    int n_options, float head_temperature) {
    return llm_ai_mlx_decide_plan_create((llm_ai_mlx_session_handle)s, options, n_options, head_temperature);
}
static int mlx_decide_plan_run(void* plan, float* out_logprob, float* out_prob, int* out_argmax) {
    return llm_ai_mlx_decide_plan_run(plan, out_logprob, out_prob, out_argmax);
}
static void mlx_decide_plan_free(void* plan) { llm_ai_mlx_decide_plan_free(plan); }

static const LlmEngineLlmEngine LLM_MLX_ENGINE = {
    .name = "mlx",
    .caps = LLMMODELIO_CAP_IDS | LLMMODELIO_CAP_PREFIX | LLMMODELIO_CAP_BATCH |
            LLMMODELIO_CAP_CHUNK | LLMMODELIO_CAP_LORA | LLMMODELIO_CAP_KV |
            LLMMODELIO_CAP_LOGPROBS | LLMMODELIO_CAP_CONSTRAINED | LLMMODELIO_CAP_EMBED |
            LLMMODELIO_CAP_KV_MAX | LLMMODELIO_CAP_DECIDE,
    .load_model = mlx_load, .free_model = mlx_free,
    .create_session = mlx_sess, .destroy_session = mlx_dsess,
    .append_ids = mlx_append_ids, .append_text = NULL,
    .generate_ids = mlx_generate_ids, .generate_text = NULL,
    .set_sampling = mlx_set_sampling,
    .kv_clear = mlx_kv_clear, .kv_stats = mlx_kv_stats,
    .tokenize = NULL, .detokenize = NULL,
    .set_prefill_chunk = mlx_set_prefill_chunk,
    .append_ids_prefix = mlx_append_ids_prefix,
    .save_prefix = mlx_save_prefix,
    .generate_batch = mlx_generate_batch,
    /* CAP_KV_MAX: contesto/KV a runtime (generico, tutti i modelli MLX). */
    .kv_set_max = mlx_kv_set_max,
    .emb_dim = mlx_embed_dim, .embed_text = NULL,
    .vision_load = NULL, .vision_read_image = NULL, .vision_read_audio = NULL, .vision_unload = NULL,
    .lora_clear = mlx_lora_clear, .lora_add = mlx_lora_add, .lora_set_enabled = mlx_lora_set_enabled,
    .lora_save = NULL, .lora_load = mlx_lora_load, .capture_hidden = mlx_capture_hidden,
    .free_str = mlx_free_str,
    /* ABI v2 (in coda): logprobs + constrained. */
    .token_logprob = mlx_token_logprob,
    .last_logprob = mlx_last_logprob,
    .generate_ids_probs = mlx_generate_ids_probs,
    .generate_id_constrained = mlx_generate_id_constrained,
    /* ABI v3 (in coda): top-k della distribuzione pending. */
    .token_topk = mlx_token_topk,
    /* ABI v4 (in coda): embedding IDS-based. */
    .embed_ids = mlx_embed_ids,
    /* ABI v5 (in coda): offload esperti da disco. */
    .set_expert_swap = mlx_set_expert_swap,
    /* ABI v6 (in coda): grammatica con bitmask. */
    .generate_id_masked = mlx_generate_id_masked,
    /* ABI v7 (in coda): statistiche di speculazione per posizione. */
    .spec_stats = mlx_spec_stats,
    /* ABI v8 (in coda): decide = readout opzioni + restricted softmax. */
    .decide_plan_create = mlx_decide_plan_create,
    .decide_plan_run = mlx_decide_plan_run,
    .decide_plan_free = mlx_decide_plan_free,
};

const LlmEngineLlmEngine* llmengine_llm_engine_mlx(void) { return &LLM_MLX_ENGINE; }

unsigned llmengine_abi_version(void) { return LLMENGINE_ABI_VERSION; }
