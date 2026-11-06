/* ============================================================================
 * Dominio model IO: write_mlx_meta_file, read_mlx_meta_file (swap meta), llm_ai_mlx_load_model, llm_ai_mlx_free_model.
 * Estratto VERBATIM da llmengine_mlx.c (split).
 * ============================================================================ */
#include "llm_mlx_memgov.h"      /* B9: budget memoria (reserve/grow_min) */
#include "llm_mlx_execplan.h"    /* §9.A M10 EXECUTION PLANNER (runtime manager) */
#include "llm_mlx_expolicy.h"    /* §9.A EXPERT_RESIDENCY_POLICY (applicazione live) */
#include "llmengine_mlx.h"
#include "llm_engine_opts.h"   /* opt_env: registro */
#include "llmengine_plugin.h"
#include "llm_mlx_internal.h"
#include "llmcodec_rolemap.h"   /* role map HF<->GGUF (.gmbarch): gguf_rm per artefatti da GGUF */
#include "llm_mlx_ops.h"
#include "llm_mlx_kvpage.h"
#include "llm_mlx_kvdisk.h"
#include "llm_mlx_ngram.h"
#include "llm_mlx_qwen4exp.h"
#include "llm_mlx_dsv4_layer_ops.h"   /* pipeline layer DS4 dal `.llmarch` (stato nel motore) */
#include "llm_gguf.h"                 /* lettura GGUF (rilevazione arch per il routing engine) */
#include "llm_mlx_which_path.h"
#include "llm_mlx_dispatch_profile.h"
#include <cJSON.h>
#include "llm_mlx_bonsai_hadamard.h"

#include <stdio.h>
#include <stdlib.h>
#include <mach/mach.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <sys/sysctl.h>

extern const LlmEnginePluginPrimMLX* g_primmlx_norm;
extern void* g_primmlx_norm_h;
/* FASE 2b (MLX): formato meta per lo swap su disco -- stesso spirito di LLMKV02 in
 * llmengine_llama.cpp, ma senza model_handle: il model handle di MLX e' un puntatore
 * in-processo (non un intero da registro come in llama.cpp), non ha senso serializzarlo --
 * il chiamante C# lo passa esplicitamente a llm_ai_mlx_session_swap_in (ha gia'
 * _modelHandle come campo). n_layers/hidden_size sono un controllo di coerenza col modello
 * a swap-in, non dati funzionali -- un modello diverso da quello di swap-out deve fallire
 * esplicitamente, non produrre stato corrotto. */
static const char kMlxMetaMagic[8] = {'G', 'M', 'B', 'M', 'X', '0', '1', '\0'};

#include <dlfcn.h>
/* Risolve un accessor d'engine (`llmengine_llm_engine_*`) per NOME: nessuna dipendenza di link,
 * i consumatori scelgono a runtime. */
static const LlmEngineLlmEngine* llm_mlx_engine_symbol(const char* name) {
    const LlmEngineLlmEngine* (*fn)(void);
    *(void**)(&fn) = dlsym(RTLD_DEFAULT, name);
    return fn ? fn() : NULL;
}
/* Engine per un modello DS4: il VENDOR (unico motore GGUF). Prima `_ds4n`, poi il vecchio nome
 * `_ds4` (alias del vendor dal 2026-10-30): cosi' funziona anche con una dylib piu' vecchia. */
static const LlmEngineLlmEngine* llm_mlx_pick_ds4_engine(void) {
    const LlmEngineLlmEngine* e = llm_mlx_engine_symbol("llmengine_llm_engine_ds4n");
    return e != NULL ? e : llm_mlx_engine_symbol("llmengine_llm_engine_ds4");
}
/* Le famiglie GGUF che il VENDOR esegue. Prima del 2026-10-30 qui c'era solo `deepseek4`: cosi'
 * un consumer che carica via `llm_ai_mlx_load_model` (GMBasic server/brain) non poteva eseguire
 * V4.1/GLM 5.3/Qwen3.8 anche se LLMEnv li supporta. */
static int llm_mlx_arch_is_ds4(const char* a) {
    return a != NULL && (strcmp(a, "deepseek4") == 0 || strcmp(a, "deepseek41") == 0 ||
                         strcmp(a, "glm-dsa") == 0 || strcmp(a, "glm5-next") == 0 ||
                         strcmp(a, "qwen4exp") == 0);
}


bool write_mlx_meta_file(const char* path, const MlxSwapMeta* meta) {
    FILE* f = fopen(path, "wb");
    if (f == NULL) return false;
    bool ok = true;
    ok = ok && fwrite(kMlxMetaMagic, 1, sizeof(kMlxMetaMagic), f) == sizeof(kMlxMetaMagic);
    ok = ok && fwrite(&meta->cache_offset, sizeof(int32_t), 1, f) == 1;
    ok = ok && fwrite(&meta->pending_next_id, sizeof(int32_t), 1, f) == 1;
    uint8_t has_pending_byte = meta->has_pending ? 1 : 0;
    ok = ok && fwrite(&has_pending_byte, 1, 1, f) == 1;
    ok = ok && fwrite(&meta->n_layers, sizeof(int32_t), 1, f) == 1;
    ok = ok && fwrite(&meta->hidden_size, sizeof(int32_t), 1, f) == 1;
    fclose(f);
    return ok;
}

bool read_mlx_meta_file(const char* path, MlxSwapMeta* out) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return false;
    bool ok = true;
    char magic[sizeof(kMlxMetaMagic)] = {0};
    ok = ok && fread(magic, 1, sizeof(magic), f) == sizeof(magic);
    if (!ok || memcmp(magic, kMlxMetaMagic, sizeof(kMlxMetaMagic)) != 0) { fclose(f); return false; }
    int32_t cache_offset = 0, pending_next_id = 0, n_layers = 0, hidden_size = 0;
    ok = ok && fread(&cache_offset, sizeof(int32_t), 1, f) == 1;
    ok = ok && fread(&pending_next_id, sizeof(int32_t), 1, f) == 1;
    uint8_t has_pending_byte = 0;
    ok = ok && fread(&has_pending_byte, 1, 1, f) == 1;
    ok = ok && fread(&n_layers, sizeof(int32_t), 1, f) == 1;
    ok = ok && fread(&hidden_size, sizeof(int32_t), 1, f) == 1;
    fclose(f);
    if (!ok) return false;
    out->cache_offset = cache_offset;
    out->pending_next_id = pending_next_id;
    out->has_pending = has_pending_byte != 0;
    out->n_layers = n_layers;
    out->hidden_size = hidden_size;
    return true;
}






/* Auto-policy SENZA env: imposta un default di modello nel REGISTRO (avanzato) se l'utente non
 * l'ha gia' scelto. Equivale al vecchio setenv(...,overwrite=0) ma resta nel registro (niente env). */
static void llm_engine_opt_auto(const char* name, const char* value) {
    if (llm_ai_mlx_opt_is_set(name)) return;
    (void)llm_ai_mlx_opt_set(name, value);
}/* ── Registrazione qparams PER-MODULO dal config (`quantization` con chiavi modulo) ─────────
 * I checkpoint MLX reali non sono uniformi (router 8/64, PLE 4/32, esperti 2/32). Si registra
 * (array.ctx -> group,bits) cosi' `quantized_linear_cfg` usa i valori giusti per ogni tensore.
 * Solo per modelli da dir MLX (chiavi HF); per GGUF la role map resta l'autorita'. */

/* PACKED (sperimentale): libera gli array dei tensori che il forward legge dai descrittori
 * zero-copy. Rilasciare l'entry del map fa scendere il footprint Metal del modello; il forward
 * (attention q/k/v/o, GDN qkv/z/out, router) usa il descrittore mmap. Default: no-op. */


/* join prefix+layer: alcuni modelli hanno layer_prefix con '.' finale (qwen4). */
static void llm_mlx_join_layer(const char* prefix, int il, const char* tail, char* out, size_t cap) {
    size_t n = strlen(prefix);
    if (n && prefix[n-1] == '.') snprintf(out, cap, "%s%d.%s", prefix, il, tail);
    else snprintf(out, cap, "%s.%d.%s", prefix, il, tail);
}

int llm_mlx_qp_name_get(const char* name, int* group, int* bits);

void* g_mlx_release_dummy = NULL;

static int llm_mlx_cmp_str(const void* a, const void* b) {
    return strcmp(*(const char* const*)a, *(const char* const*)b);
}

static void llm_mlx_packed_release_wired(LlmMlxModel* m) {
    if (!llm_mlx_weights_backend_packed() || !m) return;
    if (m->cfg.model_type[0] && strstr(m->cfg.model_type, "qwen4") == NULL) return;
    for (int il = 0; il < m->cfg.n_layers; il++) {
        static const char* chk[][2] = {{"mlp.switch_mlp.gate_proj","3"},{"attn_hyper_connection.input_mix_weight_down","2"}};
        for (int c = 0; c < 2; c++) {
            char base[256], path[1600];
            llm_mlx_join_layer(m->cfg.layer_prefix, il, chk[c][0], base, sizeof base);
            snprintf(path, sizeof path, "%s/model.safetensors", m->model_dir);
            { char ip[1200]; snprintf(ip, sizeof ip, "%s/model.safetensors.index.json", m->model_dir);
              FILE* f = fopen(ip, "rb");
              if (f) { fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
                char* j=(char*)malloc((size_t)n+1);
                if (j && fread(j,1,(size_t)n,f)==(size_t)n) { j[n]=0; char key[700]; snprintf(key,sizeof key,"%s.weight",base);
                  char* p=strstr(j,key); if (p) { char* q=strstr(p,".safetensors"); if (q) { char* b=q; while (b>j && b[-1]!='"') --b;
                    size_t len=(size_t)(q+12-b); size_t rl=strlen(m->model_dir);
                    if (rl+1+len<sizeof path) { memcpy(path,m->model_dir,rl); path[rl]='/'; memcpy(path+rl+1,b,len); path[rl+1+len]=0; } } } }
                free(j); }
              fclose(f); }
            int okv, ckb = m->cfg.quant_bits, ckg = 0, ckq = 0;
            if (llm_mlx_qp_name_get(base, &ckg, &ckq) && ckq > 0) ckb = ckq;
            if (ckb != 4 && ckb != 2) return;
            if (chk[c][1][0] == '3') { LlmMlxPackedW3 w3; okv = (llm_mlx_packed_open3d(path, base, ckb, m->cfg.quant_group_size, &w3) == 0); if (okv) llm_mlx_packed_close3d(&w3); }
            else { LlmMlxPackedW w2; okv = (llm_mlx_packed_open(path, base, ckb, m->cfg.quant_group_size, &w2) == 0); if (okv) llm_mlx_packed_close(&w2); }
            if (!okv) return;
        }
    }
    static const char* base_suffix[] = {
        /* mlp.gate e mlp.shared_expert_gate: Q8/gs64, non packabili col kernel Q4 -> restano nel map MLX */
        "mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
    };
    static const char* aux[] = {".weight", ".scales", ".biases"};
    /* mlx-c non permette entry vuote: si sostituisce con un array dummy valido. Il forward
     * packed non legge queste entry (lette dai descrittori); il fallback e' escluso dalla
     * verifica preliminare qui sopra. */
    mlx_array dummy = mlx_array_new_float32(0.0f);
    g_mlx_release_dummy = dummy.ctx;   /* NON liberato: serve al diagnostic */
    size_t nrel = 0;
    for (int il = 0; il < m->cfg.n_layers; il++)
        for (size_t b = 0; b < sizeof base_suffix / sizeof base_suffix[0]; b++)
            for (int a = 0; a < 3; a++) {
                char base[256], nm[300];
                llm_mlx_join_layer(m->cfg.layer_prefix, il, base_suffix[b], base, sizeof base);
                snprintf(nm, sizeof nm, "%s%s", base, aux[a]);
                for (int si = 0; si < m->weights.count; si++)
                    (void)mlx_map_string_to_array_insert(m->weights.shards[si], nm, dummy);
                nrel++;
            }
    mlx_clear_cache();
    { size_t act = 0; (void)mlx_get_active_memory(&act);
      fprintf(stderr, "[packed-release] %zu entry sostituite; active=%.2fGB\n", nrel, (double)act / 1073741824.0);
      m->p4_weights_bytes = act; }
    m->p4_plan_done = 0;
    llm_p4_plan_init(m);
}

static void llm_mlx_register_module_qparams(const char* dir, MultiShardWeights* W, LlmMlxModel* m) {
    if (dir == NULL || W == NULL || W->shards == NULL) return;
    char pth[1200]; snprintf(pth, sizeof pth, "%s/config.json", dir);
    FILE* f = fopen(pth, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (1<<24)) { fclose(f); return; }
    char* js = (char*)malloc((size_t)sz + 1);
    if (!js) { fclose(f); return; }
    size_t rd = fread(js, 1, (size_t)sz, f); js[rd] = 0; fclose(f);
    const char* q = strstr(js, "\"quantization\"");
    if (!q) { free(js); return; }
    if (q) {
        const char* v = strchr(q, ':'); if (!v) { free(js); return; }
        ++v; while (*v==' '||*v=='\t'||*v=='\n'||*v=='\r') ++v;
        if (*v != '{') { free(js); return; }
        const char* p = v + 1;
        char mod[192]; int mg = 0, mb = 0;
        while (*p && *p != '}') {
            while (*p && (*p==' '||*p==','||*p=='\t'||*p=='\n'||*p=='\r')) ++p;
            if (*p != '"') { p++; continue; }
            const char* ke = strchr(p+1, '"'); if (!ke) break;
            size_t kl = (size_t)(ke - p - 1);
            const char* c = strchr(ke, ':'); if (!c) break;
            const char* o = c + 1; while (*o==' '||*o=='\t'||*o=='\n'||*o=='\r') ++o;
            if (*o != '{') {
                const char* np = o; if (*np=='"') { const char* q2 = strchr(np+1,'"'); np = q2 ? q2+1 : np+1; }
                p = np; continue;
            }
            const char* oe = o; int dep = 0;
            for (; *oe; ++oe) { if (*oe=='{') dep++; else if (*oe=='}') { dep--; if (!dep) break; } }
            mg = 0; mb = 0;
            { const char* bx = strstr(o, "\"bits\""); const char* gx = strstr(o, "\"group_size\"");
              if (bx && bx < oe) { const char* cc = strchr(bx, ':'); if (cc) mb = atoi(cc+1); }
              if (gx && gx < oe) { const char* cc = strchr(gx, ':'); if (cc) mg = atoi(cc+1); } }
            if (kl > 0 && kl < sizeof mod && mg > 0 && mb > 0) {
                memcpy(mod, p+1, kl); mod[kl] = 0;
                if (m && strstr(mod, "embed_tokens") != NULL) { m->embed_q_group = mg; m->embed_q_bits = mb; }
                if (m && strstr(mod, "lm_head") != NULL) { m->lmhead_q_group = mg; m->lmhead_q_bits = mb; }
                llm_mlx_qp_name_set(mod, (int)mg, (int)mb);
                /* registra ogni tensore `.weight` il cui nome inizia con questo modulo */
                for (int si = 0; si < W->count; ++si) {
                    mlx_map_string_to_array_iterator it = mlx_map_string_to_array_iterator_new(W->shards[si]);
                    const char* key = NULL; mlx_array val = mlx_array_new();   /* NON lasciarlo non inizializzato: iterator_next vi assegna dentro */
                    while (mlx_map_string_to_array_iterator_next(&key, &val, it) == 0) {
                        if (key == NULL || val.ctx == NULL) continue;
                        size_t klen = strlen(key);
                        if (klen <= 7 || strcmp(key + klen - 7, ".weight") != 0) continue;
                        if (strncmp(key, mod, kl) == 0 && (key[kl] == '.' || key[kl] == 0)) {
                            { int rr = (mlx_array_ndim(val) >= 2) ? (int)mlx_array_shape(val)[0] : 0;
                              int pp = (mlx_array_ndim(val) >= 2) ? (int)mlx_array_shape(val)[mlx_array_ndim(val) - 1] : 0;
                              /* niente registrazione per ctx: val e' una copia riusata a ogni iterazione (e liberata a fine ciclo), il ctx non identifica il tensore; vale la chiave per forma */
                              llm_mlx_qp_register_shape(rr, pp, mg, mb);
                              /* VERIFICA DI CONSISTENZA (2026-10-30): il peso packed e le scales devono
                               * implicare gli stessi bits dichiarati dal config. bits = 32*cols_w/(cols_s*group).
                               * Senza questo controllo un override non onorato produce output degenere
                               * invece di un errore — misurato su Qwen3.8-Flash-Next 2bit (global bits=2,
                               * attenzione/embed/lm_head 4-bit): prima riga "the name of the name of…". */
                              if (mlx_array_dtype(val) == MLX_UINT32 && mlx_array_ndim(val) >= 2) {
                                  char sk[256];
                                  int nsk = snprintf(sk, sizeof sk, "%.*s.scales", (int)kl, mod);
                                  mlx_array sc = mlx_array_new();
                                  if (nsk > 0 && nsk < (int)sizeof sk &&
                                      mlx_map_string_to_array_get(&sc, W->shards[si], sk) == 0 &&
                                      sc.ctx != NULL && mlx_array_ndim(sc) >= 2) {
                                      int scols = (int)mlx_array_shape(sc)[mlx_array_ndim(sc) - 1];
                                      if (pp > 0 && scols > 0 && mg > 0) {
                                          int implied = (int)((32 * (long long)pp) / ((long long)scols * (long long)mg));
                                          if (implied != mb)
                                              fprintf(stderr, "[quant-check] %s: config bits=%d ma il layout implica %d "
                                                      "(w cols=%d, scales cols=%d, group=%d) — override NON onorato?\n",
                                                      mod, mb, implied, pp, scols, mg);
                                      }
                                  }
                                  mlx_array_free(sc);
                              } }
                        }
                    }
                    mlx_array_free(val);
                    mlx_map_string_to_array_iterator_free(it);
                }
            }
            p = oe + 1;
        }
    }
    free(js);
}

llm_ai_mlx_model_handle llm_ai_mlx_load_model(const char* model_dir) {
    if (getenv("LLM_MLX_ERRTRACE")) mlx_set_error_handler(llm_mlx_err_trace_handler, NULL, NULL);
    if (model_dir == NULL) return NULL;

    /* Swap esperti: la dir può arrivare dal REGISTRO dell'host (`moe_swap_dir`, letto con
     * `gmb_opt_moe_swap_dir`) e va applicata PRIMA di aprire i pesi (ABI v5). Senza host o con
     * voce vuota non cambia nulla: resta valida la scelta del consumer via `set_expert_swap`. */
    llm_mlx_moe_swap_apply_registry();

    LlmMlxModel* m = (LlmMlxModel*)malloc(sizeof(LlmMlxModel));
    llm_mlx_model_init(m);
    { size_t _n = strlen(model_dir); if (_n >= sizeof(m->model_dir)) _n = sizeof(m->model_dir)-1; memcpy(m->model_dir, model_dir, _n); m->model_dir[_n] = '\0'; }
    llm_mlx_wcache_clear();   /* le chiavi del memo sono per-modello */
    llm_mlx_set_layer_ops(NULL, 0);    /* pipeline del layer: reset (canonica) finche' il .llmarch non la dichiara */
    llm_dsv4_set_layer_ops(NULL, 0);

    /* WIRING PLUGIN: la `.llmarch` puo' fornire la PRIMITIVA (MLX-aware) al posto del codice
     * built-in. Qui l'engine CONSULTA la descrizione e carica le primitive dichiarate (handle
     * opachi, zero copie); un plugin assente lascia il built-in — gap visibile, mai silenzioso. */
    {
        LlmDesc arch;
        if (llm_mlx_resolve_arch(model_dir, &arch) == 0) {
            for (int i = 0; i < arch.n_struct; i++) {
                const char* pr = arch.structures[i].prim;
                if (pr != NULL && *pr != 0) {
                    const LlmEnginePluginPrimMLX* p = llmengine_plugin_prim_mlx_get(pr);
                    if (p != NULL) {
                        fprintf(stderr, "[arch] primitiva '%s' (kind=%s) dal plugin per struttura '%s'\n",
                                p->name, p->kind, arch.structures[i].key);
                        if (strcmp(arch.structures[i].key, "norm") == 0) {
                            g_primmlx_norm = p; g_primmlx_norm_h = p->create(NULL);
                        }
                    }
                    else
                        fprintf(stderr, "[arch] primitiva '%s' dichiarata per '%s' ma plugin assente\n",
                                pr, arch.structures[i].key);
                }

                /* COMPOSIZIONE (livello 3): la struttura puo' essere una PIPELINE ordinata di
                 * primitive (`steps`). L'engine la risolve passo-passo (plugin MLX -> reference);
                 * un passo vuoto e' il built-in. Cosi' una struttura nuova = una lista di primitive. */
                const LlmDescStruct* S = &arch.structures[i];
                if (S->n_steps > 0) {
                    fprintf(stderr, "[arch] pipeline '%s' (%s):", S->key, S->type[0] ? S->type : "-");
                    for (int k = 0; k < S->n_steps; k++) {
                        const char* spr = S->steps[k].prim;
                        const char* src = "-";
                        if (spr != NULL && *spr) {
                            if (llmengine_plugin_prim_mlx_get(spr) != NULL) src = "mlx";
                            else if (llmengine_plugin_prim_get(spr) != NULL) src = "prim";
                            else if (llmengine_plugin_codec_get(spr) != NULL) src = "codec";
                            else src = "ASSENTE";
                        }
                        fprintf(stderr, " %s->%s(%s)", S->steps[k].op, (spr && *spr) ? spr : "-", src);
                    }
                    fprintf(stderr, "\n");
                    /* COMPOSIZIONE del LAYER: la pipeline dichiarata guida il forward DS4. */
                    if (strcmp(S->key, "layer") == 0) {
                        const char* ops[LLM_DSV4_MAX_OPS]; int no = 0;
                        for (int k = 0; k < S->n_steps && no < LLM_DSV4_MAX_OPS; k++) ops[no++] = S->steps[k].op;
                        llm_dsv4_set_layer_ops(ops, no);   /* pipeline del forward DS4 (whole-model) */
                        llm_mlx_set_layer_ops(ops, no);    /* pipeline del forward generico (layer_forward) */
                    }
                }
            }
        }
    }

    /* §9.A: leggi SEMPRE (GGUF **o** dir MLX) il PIANO ESECUTIVO per-layer (`execplan`) e la
     * POLITICA di residenza esperti (`expolicy`). Prima era dentro il ramo `.gguf` -> non lette
     * per i modelli a directory (MLX). */
    { char ep[2048]; if (llm_ai_mlx_opt_get_str("execplan", ep, (int)sizeof ep) == 0 && ep[0]) llm_mlx_execplan_load(ep); else llm_mlx_execplan_reset(); }
    { char xp[2048]; if (llm_ai_mlx_opt_get_str("expolicy", xp, (int)sizeof xp) == 0 && xp[0]) { if (llm_mlx_expolicy_load(xp) == 0) llm_mlx_expolicy_apply(); } else llm_mlx_expolicy_reset(); }

    /* DS4 (tutte le famiglie GGUF che il VENDOR esegue): engine AUTONOMO (ABI a 9 metodi), non
     * il forward MLX generico. L'arch si legge dal GGUF e si delega SOLO per le famiglie note
     * (`deepseek4`, `deepseek41`, `glm-dsa`, `glm5-next`, `qwen4exp`): il loader vendored non e'
     * sicuro su un GGUF arbitrario (`ds4.c:required_u32` fa exit(1) sui metadati mancanti).
     * Cosi' anche chi carica via `llm_ai_mlx_load_model` (GMBasic server/brain) puo' eseguire
     * tutti i modelli DS4, non solo V4 Flash. */
    {
        size_t dn = strlen(model_dir);
        if (dn > 5 && strcmp(model_dir + dn - 5, ".gguf") == 0) {
            char ds4arch[64] = "";
            { LlmEngineMoeGguf g; void* gmap = NULL; size_t gmaplen = 0;
              if (llm_gguf_open_file(model_dir, &g, &gmap, &gmaplen)) {
                  const LlmGgufVal* v = llm_gguf_find_val(&g, "general.architecture");
                  if (v != NULL && v->type == GGSTR && v->s != NULL && v->slen > 0) {
                      int n = (int)v->slen; if (n > 63) n = 63; memcpy(ds4arch, v->s, (size_t)n); ds4arch[n] = 0;
                  }
                  llm_gguf_close_file(&g, gmap, gmaplen);
              }
            }
            if (llm_mlx_arch_is_ds4(ds4arch)) {
                const LlmEngineLlmEngine* eng = llm_mlx_pick_ds4_engine();
                if (eng != NULL && eng->load_model != NULL) {
                    void* dm;
                    /* Store/cache esperti: trigger dal PARAMETRO di offload (--offload-experts ->
                     * set_expert_swap), mai da env. DS4 (~97 GB) streama gli esperti di default. */
                    int want_swap = llm_mlx_moe_swap_on();
                    if (llm_ai_mlx_opt_is_set("offload") != 1) want_swap = 1;
                    if (eng->set_expert_swap) eng->set_expert_swap(want_swap ? model_dir : NULL);
                    dm = eng->load_model(model_dir);
                    if (dm == NULL) {
                        /* FALLBACK: se il motore scelto non carica (es. il VENDORED senza la cartella
                         * `metal/` accanto all'eseguibile), prova l'altro DS4 (nativo) prima di
                         * arrendersi: un DS4 non deve fallire per un artefatto di deploy mancante. */
                        const LlmEngineLlmEngine* alt = llm_mlx_engine_symbol("llmengine_llm_engine_ds4");
                        if (alt != NULL && alt != eng && alt->load_model != NULL) {
                            fprintf(stderr, "llm_ai_mlx_load_model: engine '%s' non carica -> fallback '%s'\n",
                                    eng->name, alt->name);
                            eng = alt;
                            if (eng->set_expert_swap) eng->set_expert_swap(want_swap ? model_dir : NULL);
                            dm = eng->load_model(model_dir);
                        }
                    }
                    if (dm != NULL) {
                        m->deleg = eng;
                        m->deleg_model = dm;
                        snprintf(m->cfg.model_type, sizeof m->cfg.model_type, "%s", "deepseek_v4");
                        fprintf(stderr, "llm_ai_mlx_load_model: deepseek_v4 via engine '%s'\n", eng->name);
                        return m;
                    }
                }
            }
        }
    }

    /* GGUF GENERICO (llama/qwen2/qwen3/…): arch nella ARCH_TABLE standard (non DS4). Riusa il
     * forward per-arch esistente; costruisce cfg/pesi dal GGUF (llm_mlx_load_generic_gguf). */
    {
        size_t dn = strlen(model_dir);
        if (dn > 5 && strcmp(model_dir + dn - 5, ".gguf") == 0) {
            LlmEngineMoeGguf g; void* gmap = NULL; size_t gmaplen = 0;
            if (llm_gguf_open_file(model_dir, &g, &gmap, &gmaplen)) {
                const LlmGgufVal* v = llm_gguf_find_val(&g, "general.architecture");
                char at[64] = "";
                if (v != NULL && v->type == GGSTR && v->s != NULL && v->slen > 0) {
                    int n = (int)v->slen; if (n > 63) n = 63; memcpy(at, v->s, (size_t)n); at[n] = 0;
                }
                llm_gguf_close_file(&g, gmap, gmaplen);
                if (at[0] != 0 && !llm_mlx_arch_is_ds4(at) && find_arch_ops(at) != NULL) {
                    if (llm_mlx_load_generic_gguf(model_dir, m, at)) { m->arch = find_arch_ops(at); return m; }
                    fprintf(stderr, "llm_ai_mlx_load_model: load GGUF generico fallito (%s)\n", model_dir);
                    llm_mlx_model_destroy(m); free(m); return NULL;
                }
            }
        }
    }

    /* DeepSeek V4.1: gestito dall'engine AUTONOMO `ds41-native` (stessi 9 metodi dell'ABI), non
     * dal forward MLX generico. Il release ha config.json HF-root; si rileva la firma
     * `"deepseek_v41"` PRIMA di load_config (che non accetta quel formato). */
    {
        char cpath[4096];
        if ((size_t)snprintf(cpath, sizeof cpath, "%s/config.json", model_dir) < sizeof cpath) {
            FILE* cf = fopen(cpath, "rb");
            if (cf) {
                fseek(cf, 0, SEEK_END); long cn = ftell(cf); fseek(cf, 0, SEEK_SET);
                char* cb = cn > 0 ? (char*)malloc((size_t)cn + 1) : NULL;
                if (cb) {
                    size_t rd = fread(cb, 1, (size_t)cn, cf); cb[rd] = '\0';
                    bool is_dsv41 = strstr(cb, "\"deepseek_v41\"") != NULL;
                    free(cb);
                    fclose(cf);
                    if (is_dsv41) {
                        const LlmEngineLlmEngine* eng = llm_mlx_engine_symbol("llmengine_llm_engine_ds41");
                        void* dm = (eng != NULL && eng->load_model != NULL) ? eng->load_model(model_dir) : NULL;
                        if (dm == NULL) {
                            fprintf(stderr, "llm_ai_mlx_load_model: deepseek_v41 load fallito (%s)\n", model_dir);
                            llm_mlx_model_destroy(m); free(m); return NULL;
                        }
                        m->deleg = eng;
                        m->deleg_model = dm;
                        snprintf(m->cfg.model_type, sizeof m->cfg.model_type, "%s", "deepseek_v41");
                        fprintf(stderr, "llm_ai_mlx_load_model: deepseek_v41 via engine '%s'\n", eng->name);
                        return m;
                    }
                } else { fclose(cf); }
            }
        }
    }

    if (!load_config(model_dir, &m->cfg)) {
        llm_mlx_model_destroy(m);
        free(m);
        return NULL;
    }

    /* FASE 1b.0: risolve model_type -> ARCH_TABLE. Un model_type non ancora
     * supportato (nessuna entry combacia) fallisce qui esplicitamente, non a
     * metà del primo forward -- stesso principio delle altre validazioni di
     * load_config (fallire prima, non silenziosamente più tardi). */
    m->arch = find_arch_ops(m->cfg.model_type);
    /* Ternary-Bonsai 2 27B: il contratto Hadamard del pack (block, sign per width, nomi da
     * ruotare, embed inverso). Serve agli hook llm_bonsai_rotate nel forward. */
    {
        /* Il contratto Hadamard si rileva dal FILE (il model_type e' normalizzato a qwen3_5 in
         * load_config): e' l'unico marker affidabile. Se il file non c'e', non e' un pack Prism. */
        LlmBonsaiHadamard* bh = (LlmBonsaiHadamard*)calloc(1, sizeof(*bh));
        if (bh != NULL && llm_bonsai_hadamard_load(model_dir, bh) == 0) {
            m->bonsai_had = bh;
            /* Il base e' qwen3_5: NORMALIZZO il model_type perche' tutti i controlli interni del
             * motore (rope, naming, dispatch per-layer, chunk, ...) confrontano "qwen3_5" e col
             * nome del pack cadrebbero nel ramo sbagliato. La provenienza Prism resta visibile in
             * m->bonsai_had != NULL (ed e' quello che abilita gli hook). */
            snprintf(m->cfg.model_type, sizeof(m->cfg.model_type), "qwen3_5");
            /* STATO 2026-09-23: gli hook (llm_bonsai_rotate) sono cablati e girano su tutte le
             * proiezioni elencate + embed/lm_head, ma la trasformata applicata NON riproduce il
             * modello (output incoerente in tutte le 4 combinazioni sign/embed-inv). Resta da
             * determinare la variante esatta della Hadamard (ordinamento Walsh/sequency vs
             * natural/Sylvester) con l'A/B empirico. Finche' non e' risolta si FALLISCE FORTE:
             * mai un output sbagliato in silenzio. Vedi il todo Ternary-Bonsai (P1). */
            /* RISOLTO 2026-09-25: la de-rotazione Hadamard e' ora fedele (segni PER-BLOCCO +
             * embed-inverse + niente permutazione GDN) e verificata bit-per-bit col reference
             * mlx-vlm (IDS 11751 13 198 ... == reference). Il vecchio rifiuto e' rimosso. */
            if (getenv("LLM_BONSAI_DBG"))
            fprintf(stderr, "llm_ai_mlx_load_model: contratto Hadamard del pack letto "
                            "(block=%d, widths=%d, weight_names=%d, inverse=%d)\n",
                    bh->block, bh->n_widths, bh->n_names, bh->n_inv);
        } else { free(bh); }
    }
    if (!m->arch) {
        if (strcmp(m->cfg.model_type, "deepseek_v41") == 0)
            fprintf(stderr, "llm_ai_mlx_load_model: deepseek_v41 — port MATEMATICO completo e "
                            "verificato (mHC/CSA2/MoE/Engram/RoPE + packing FP8, logits identici "
                            "al riferimento tiny), ma il FORWARD nel motore MLX non e' ancora "
                            "integrato (model_type non in ARCH_TABLE). "
                            "Vedi Todo/(open) - DeepSeek-V41-Port.\n");
        else
            fprintf(stderr, "llm_ai_mlx_load_model: model_type \"%s\" non supportato (nessuna entry in ARCH_TABLE)\n", m->cfg.model_type);
        llm_mlx_model_destroy(m);
        free(m);
        return NULL;
    }

    /* ★ 2026-10-03 — qmv_wide (kernel MLX per M>=2): -43% a M=8 (il verify DFlash2), ~-7% prefill
     * (misurato con l'oracolo model-free `gemv_bench` + sul modello: +34% sul DFlash2 K=7). Rompe
     * la bit-parity BATCH di gpt-oss -> si controlla dal REGISTRO (opzione `qmv_wide`), NIENTE env.
     * Default -1 = auto: ON per qwen3_5/_moe (parita' id verificata identica) e per qwen3_moe, OFF per
     * gli altri. qwen3_moe (2026-10-16, TODO MLX-Trace-Matmul-Quantizzata): con qmv_wide OFF la q_proj
     * 8-bit del Coder-30B differiva di 1 ulp bf16 da mlx_lm (che usa qmv_wide stock), amplificato dalla
     * q_norm; con ON la q_proj e' bit-exact vs mlx_lm. */
    {
        int qw = -1;
        (void)llm_ai_mlx_opt_get_int("qmv_wide", &qw);
        if (qw < 0) {
            qw = (strcmp(m->cfg.model_type, "qwen3_5") == 0 ||
                  strcmp(m->cfg.model_type, "qwen3_5_moe") == 0 ||
                  strcmp(m->cfg.model_type, "qwen3_moe") == 0) ? 1 : 0;
        }
        mlx_set_qmv_wide(qw);
        g_qmv_wide_cur = qw;
    }

    /* Attivazioni a 16 bit di DEFAULT (come mlx_lm) dove VALIDATO e vantaggioso:
     *  - gpt_oss con quant per-tensore mista (20b MXFP4-Q8): +18% prefill, output identico.
     *  - MoE affine (qwen3_moe/qwen3_5_moe root affine, es. 35B-A3B OptiQ-4bit, Coder-30B 8bit):
     *    +40-50% decode, token identici. I mxfp4 PURI (A10B, gpt-oss-120b) con bf16 sono 10x PIU'
     *    lenti o crashano -> restano fp32.
     *  - denso qwen3_5 4-bit/8-bit affine (Qwen3.6-27B-4bit, Qwen3.8-27B-8bit): +24,5% / +20%
     *    decode, qualita' a parita' (gate loss/token corso oggi, vedi il commento del ramo).
     * Il ramo qwen2/DeepSeek NON e' qui: il suo flavor (f16) dipende dal dtype delle SCALE, che e'
     * nei safetensors e non nel config -> si decide dopo load_all_shards, vedi
     * llm_mlx_auto_pair_act_dtype. llama resta ESCLUSA (bf16 BOTH corrompe device-side, task #5). */
    /* I due bit a 16 bit sono GLOBALI DI FILE (scelti cosi' perche' i siti che li leggono sono ~20
     * e nessun handle arriva fin li'), quindi sopravvivono a uno swap di modello nello STESSO
     * processo: il secondo modello ereditava `g_bf16_all` e il flavor del primo. Ora che anche
     * l'accoppiamento automatico legge quello stato, l'eredita' non e' piu' innocua (un qwen2
     * caricato dopo un mixtral si fosse creduto "gia' promosso"). Azzerare QUI, prima del default
     * per-architettura; `bfloat16_input` invece e' per-modello (vive in m->cfg, gia' fresco). */
    g_bf16_all = false;
    g_act16 = MLX_BFLOAT16;

    bool want_bf16 = false;
    bool want_f16 = false;   /* FIX 2026-09-17 Mixtral: flavour ACCOPPIATO alle scale F16 del checkpoint */
    /* gpt-oss: bf16-promotion in oss/ (llm_oss_config.c; kill-switch LLM_GPTOSS_BF16=0). */
    if (llm_oss_is_gptoss(m))
        want_bf16 = llm_oss_want_bf16(m);
    /* glm4_moe DENTRO dal 2026-09-09: NON c'era, e la cosa era invisibile perche' la riga
     * "[bf16:default] applicato" compariva per mixtral e non per GLM -- cioe' GLM-4.5-Air girava
     * gli ESPERTI in fp32 con le scale BF16 del checkpoint, che e' esattamente il "leak fp32" gia'
     * misurato sui densi. Misura nella STESSA finestra, 2 rep alternate, decodectx N=4096 M=32,
     * stesso dylib, solo bf16= both vs niente: decode 10,4 -> 27,8 tok/s (x2,67), prefill
     * 548 -> 961 tok/s (x1,75). Stessa finestra ha anche falsificato un'altra cosa: il flag
     * sperimentale LLMENGINE_MOE_QQ16 (allineare x al dtype delle scale del gather esperti; ELIMINATO
     * il 2026-09-09 perche' questa misura ne ha reso inutile l'esistenza) sul GLM
     * PROMOSSO non vale nulla (27,8 -> 27,5 decode, 961 -> 943 prefill = rumore), perche' con il
     * flavor x arriva BF16 e le scale sono BF16: la promozione mancante era la causa, il cast no.
     * Gate di qualita' (braccia off/both nello stesso processo, teacher forcing su 1500 posizioni
     * di testo reale, 2 rep, ordine alternato): vedi la sezione "L28bis" di
     * AiWiki/01-Projects/LLMEnv/Knowledge/LLMEnv-vs-RapidMLX-Comparison.md. */
    else if (strcmp(m->cfg.model_type, "qwen3_moe") == 0 || strcmp(m->cfg.model_type, "qwen3_5_moe") == 0
             || strcmp(m->cfg.model_type, "glm4_moe") == 0)
        /* PROMOSSO 2026-09-17 (bug 122B-A10B-mxfp4): il ramo mxfp4 era tenuto fp32 sulla fede di
         * una nota obsoleta ("mxfp4 puri con bf16 sono 10x piu' lenti o crashano"). MISURATO oggi,
         * 122B ctx4096 gen32: fp32 101,05 ms/tok -> bf16 35,05 ms/tok = **2,88x**, IDS BIT-IDENTICI.
         * E il probe MLX mostra gather_qmm mxfp4 a piena banda (87-90 GB/s) con lhs f32/bf16/f16 ->
         * il "10x o crash" NON era di MLX. gpt-oss mxfp4 era GIA' promosso (policy sotto): stessa
         * regola. Kill-switch per A/B e rollback: LLM_MXFP4_PURE_FP32=1 riporta a fp32. */
        want_bf16 = strcmp(m->cfg.quant_mode, "affine") == 0
                    || (strcmp(m->cfg.quant_mode, "mxfp4") == 0 && llm_ai_mlx_opt_env("LLM_MXFP4_PURE_FP32") == NULL);
    else if (strcmp(m->cfg.model_type, "mixtral") == 0) {
        /* FIX 2026-09-17 (bug MLX-Mixtral-8x22B-Prefill-Decode-Spazzatura): le scale/biases del
         * checkpoint Mixtral sono **F16** (3138 tensori verificati) -> il flavour ACCOPPIATO e' **f16**.
         * Con bf16 si ha `promote(bf16,f16)=f32` a OGNI quantized_matmul = "leak fp32": numerica
         * divergente dall'oracolo mlx_lm (che gira f16) e BYTE DOPPI (2,0 tok/s misurati vs ~22 attesi
         * dalla banda sui pesi attivi). Stessa regola del caso GLM (scale BF16 -> bf16) e qwen3_5
         * 6-bit: "niente promozioni per analogia, il flavour si ACCOPPIA alle scale". */
        want_bf16 = strcmp(m->cfg.quant_mode, "affine") == 0;
        want_f16 = want_bf16;
    }
    else if (strcmp(m->cfg.model_type, "qwen3_5") == 0)
        /* PROMOSSO 2026-09-08, denso qwen3_5 affine 4-bit, 6-bit E 8-bit (Qwen3.6-27B-4bit,
         * Qwen3.8-27B-8bit, Opus-Distilled-27B-6bit): era il "leak fp32" dei densi. Gate di
         * QUALITA' su 600 posizioni di
         * testo reale (teacher forcing, braccia nello stesso processo, ordine alternato):
         *   4bit  loss 0,6677 bf16 vs 0,6711 fp32 | top-1 326/600 vs 324/600 | nessun P>1
         *   8bit  loss 0,6872 bf16 vs 0,6877 fp32 | top-1 327/600 vs 325/600 | nessun P>1
         * Velocita' decode (gen=128, 3 rep adiacenti, ordine alternato):
         *   4bit  25,3 -> 31,5 tok/s = 1,245x  |  8bit  13,9 -> 16,7 tok/s = 1,20x
         * Riferimento rapidMLX misurato lo stesso giorno, stesso modello: 4bit 28, 8bit 15-16
         * tok/s -> il denso qwen3_5 passa da 0,90x/0,92x a 1,13x/1,07x contro rapid.
         * 6-bit DENTRO dal 2026-09-08 (era "escluso perche' mai misurato"): misurato su
         * Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit (affine, group 64, `.scales` = **BF16**
         * -> bf16 e' anche il flavor ACCOPPIATO, non solo quello che va bene): decode
         * 14,1/14,8/14,8 -> 17,9/17,7/17,6 = **+21%**, prefill 4096 405 -> 544 = **+37%** (3 rep
         * alternate, load 4,1-4,5). Gate a 1800 posizioni (3 processi indipendenti, teacher
         * forcing): loss 0,6007 -> 0,6013 (**+0,0006**), top-1 1052 -> 1051 (**−1**), argmax
         * diversi **99/5400 = 1,83%**.
         * CONTROLLO che ha deciso la promozione: lo STESSO gate sullo STESSO testo sulla famiglia
         * 8-bit gia' promossa di default (Qwen3.8-27B-8bit, scale BF16) dava loss 0,6125 -> 0,6123
         * (**−0,0002**), top-1 1105 -> 1099 (**−6**), argmax diversi **38/1800 = 2,11%** — cioe'
         * DIVARICA MAGGIORE di quella del 6-bit, e gia' dentro il default. Il 6-bit non aggiunge
         * rischio qualitativo rispetto a cio' che questo motore gia' fa.
         * Nota di onesta' sul gate vecchio: i 600 posizioni qui sopra non hanno MAI misurato la
         * divergenza di argmax (guardano loss, top-1 e "nessun P>1"), quindi non esiste un numero
         * "IDS identici" per 4/8-bit da confrontare; la frase "IDS greedy identici" che circola
         * nella doc appartiene al gate f16 di DeepSeek, non a questa promozione.
         * Guardie che restano: su llama embed+matmul
         * INSIEME danno spazzatura device-side dal primo token, e su qwen2 denso 8bit
         * (DeepSeek-R1-32B) bf16 non vale nulla (1,03x, misurato) -> il win e' dipendente
         * dall'architettura, non dal solo "bf16": niente promozioni per analogia. */
        want_bf16 = strcmp(m->cfg.quant_mode, "affine") == 0
                    && (m->cfg.quant_bits == 4 || m->cfg.quant_bits == 6 || m->cfg.quant_bits == 8);
    else if (strcmp(m->cfg.model_type, "kimi_linear") == 0)
        /* kimi_linear: le scale del checkpoint sono BF16 e i layer KDA/MLA-assorbita/MoE usano
         * quantized_matmul affine, che su Metal RICHIEDE attivazioni f16/bf16 — con input f32
         * fallisce ("prefill fallito", verificato). bf16 e' anche il dtype naturale del modello.
         * Non e' una promozione per analogia: e' necessaria per correttezza. */
        want_bf16 = strcmp(m->cfg.quant_mode, "affine") == 0;
    else if (strcmp(m->cfg.model_type, "qwen3") == 0)
        /* qwen3 DENSO (Qwen3-8B; NON qwen3_moe ne' qwen3_5): era il "leak fp32" dei densi non
         * promossi -- girava fp32 con scale BF16, cioe' il caso peggiore per la GEMV.
         * MISURA 2026-09-16 (Qwen3-8B-4bit, gen=256, 3 rep alternate, load 1,8-2,2, stesso dylib):
         *   fp32 2,64/2,64/2,66 s  ->  bf16 2,38/2,38/2,38 s = **-10%** wall (~+11% tok/s)
         *   (f16 2,35 s = -11%, ma bf16 e' il flavor ACCOPPIATO: le scale del checkpoint sono
         *    BF16 -> promote(bf16,bf16)=bf16, zero AsType per-token e nessuna conversione al load.)
         * IDS greedy IDENTICI a fp32 su 192 token, sia bf16 sia f16 (verificato prima di promuovere).
         * NON e' una promozione per analogia: e' misurata su QUESTA architettura (la regola qui
         * sopra). Kill-switch: LLM_BF16_DENSE=off. Limite dichiarato: il gate di loss/top-1 su
         * testo reale non e' stato rifatto in questa sessione (evidenza disponibile = IDS).
         * BIT 4/6/8 come la famiglia densa sorella qwen3_5: il caso **2-bit NON entra** (non
         * misurato qui; Ternary-Bonsai-4B e' qwen3 affine 2-bit e resta sul comportamento attuale). */
        want_bf16 = strcmp(m->cfg.quant_mode, "affine") == 0
                    && (m->cfg.quant_bits == 4 || m->cfg.quant_bits == 6 || m->cfg.quant_bits == 8);
    if (want_bf16) {
        m->cfg.bfloat16_input = true;
        g_bf16_all = true;
        g_act16 = want_f16 ? MLX_FLOAT16 : MLX_BFLOAT16; /* flavour accoppiato alle scale (Mixtral=F16) */
        /* Il dtype di calcolo di un modello caricato NON puo' cambiare in silenzio: stampa sempre
         * (stesso formato di llm_mlx_apply_bf16_mode, cosi' un log dice quale bit e' acceso e per
         * perche'). Kill-switch: LLM_BF16_DENSE=off, oppure mlxComputeDtype="off" nel config. */
        fprintf(stderr, "[%s:default] applicato: model_type=%s quant_mode=%s quant_bits=%d "
                        "mode=both dt=%s embed=1 matmul=1\n",
                want_f16 ? "f16" : "bf16", m->cfg.model_type, m->cfg.quant_mode, m->cfg.quant_bits,
                want_f16 ? "f16" : "bf16");
    }

    /* G2 (piano antigravity 2026-09-08): diagnostica bf16 forzata sui modelli DENSE non promossi
     * dal default (llama/qwen2/qwen3 denso/gemma4, e i qwen3_5 con quant diverse da affine-4bit che
     * non sono stati misurati). Regola di ammissione e stampa del rifiuto stanno in
     * llm_mlx_apply_bf16_mode, condivisa con la config esplicita. Da quando i densi promossi
     * esistono, l'ambiente è anche KILL-SWITCH (LLM_BF16_DENSE=off spegne qwen3_5 4bit).
     * BISECTION (G2 passo 1): ciascun bit DA SOLO e' token-identico al default su llama-1B-4bit e
     * Qwen3.6-27B-4bit; la COMBINAZIONE produce spazzatura silenziosa SOLO su llama (head_dim 64),
     * mentre su qwen3_5 (head_dim 256) resta identica -> il difetto e' locale a
     * llama_attention_block, NON un "bf16 denso rotto". */
    const char* bf16_dense = llm_ai_mlx_opt_env("LLM_BF16_DENSE");
    /* La richiesta esplicita dell'ospite VINCE sull'accoppiamento automatico del flavor (che
     * comunque non si applica se i bit a 16 bit sono gia' accesi): questo flag vive fino al punto
     * dopo load_all_shards dove il dtype delle scale diventa leggibile. */
    const bool dtype_explicit = bf16_dense != NULL;
    if (bf16_dense != NULL) {
        /* Mode nota usata alla lettera (incluso "off"), "altro/vuoto" = entrambi, per non rompere
         * le misure dell'08/09 prese con LLM_BF16_DENSE=1. NON e' piu' condizionato a !want_bf16:
         * con il default che accende i densi, l'ambiente deve poterli anche SPENERE (kill-switch);
         * apply_bf16_mode e' idempotente sullo stato gia' richiesto. */
        llm_mlx_apply_bf16_mode(m, llm_mlx_bf16_mode_known(bf16_dense) ? bf16_dense : "both",
                                "env LLM_BF16_DENSE");
    }

    mlx_device gpu = mlx_device_new_type(MLX_GPU, 0);
    bool gpu_available = false;
    mlx_device_is_available(&gpu_available, gpu);
    mlx_device chosen = gpu_available ? gpu : mlx_device_new_type(MLX_CPU, 0);
    if (!gpu_available) mlx_device_free(gpu);
    if (mlx_set_default_device(chosen) != 0) {
        fprintf(stderr, "llm_ai_mlx_load_model: mlx_set_default_device fallita\n");
        mlx_device_free(chosen);
        llm_mlx_model_destroy(m);
        free(m);
        return NULL;
    }
    mlx_device_free(m->device);
    m->device = chosen;

    if (mlx_get_default_stream(&m->stream, m->device) != 0) {
        fprintf(stderr, "llm_ai_mlx_load_model: mlx_get_default_stream fallita\n");
        llm_mlx_model_destroy(m);
        free(m);
        return NULL;
    }
    /* REGISTRA lo stream come default del thread (2026-10-03): la sola
     * `mlx_get_default_stream` restituisce lo stream ma NON garantisce che resti il default
     * del thread per le successive eval (es. su un worker `RunBigStack` lato C#: senza questa
     * riga, `mlx_array_new`/eval aborta con "no Stream(gpu,0) in current thread"). */
    (void)mlx_set_default_stream(m->stream);
    /* Limite alla cache buffer MLX. PROMOSSO a 8 GiB (2026-09-12): con 2 GiB il modello
     * piu' esigente in buffer temporanei (gpt-oss-120b, 128 esperti) finiva in churn
     * alloc/free ad ogni eval -> decode ~1,8x piu' lento (misurato: 11,2 -> 20,3 tok/s,
     * 3/3 rep, parita' IDS bit-identica, maxRSS +0,6GB). 8 GiB satura (16/64 GiB uguali) e
     * resta neutro su 20b e llama-1B. Limite VOLUTO (bounded): senza, i buffer liberati
     * restano nel cache allocator e la memoria active cresce a dismisura (Mixtral: +2,7GB/
     * layer -> ~150GB -> thrash). Override diagnostico: LLM_MLX_CACHE_LIMIT_MB. */
    size_t cache_lim = (size_t)8 << 30; /* 8 GiB */
    const char* clim_env = llm_ai_mlx_opt_env("LLM_MLX_CACHE_LIMIT_MB");
    if (clim_env && clim_env[0]) {
        long mb = atol(clim_env);
        if (mb > 0) cache_lim = (size_t)mb << 20;
    }
    mlx_set_cache_limit(&cache_lim, cache_lim);
    /* mlx_set_wired_limit — pinna N GB di memoria unificata (come fa rapidMLX: "asks the OS to
     * keep model resident"). POLICY (misurata 2026-09-12): NON e' un default globale — aiuta i
     * modelli grandi sotto pressione di memoria (Mixtral: prefill -27%, ordine-invariante; il
     * 120b a load alto: prefill 5,7->3,9s) ma a load BASSO il 120b peggiora (sovra-pin senza
     * pressione). Quindi: (a) `LLM_MLX_WIRED_GB=N` forza N GB (diagnostica/opt-in); (b)
     * `LLM_NO_WIRE=1` disabilita; (c) AUTO solo per `model_type=="mixtral"`.
     *
     * FIX 2026-09-17 — CAUSA del gap 27-40x di Mixtral (prefill 5-10 tok/s vs 272 di mlx_lm).
     * Il cap AUTO fisso a 64 GB era SOTTO il footprint di Mixtral (73,9 GB = 68,8 GiB): il wired
     * veniva SALTATO -> modello NON pinnato -> thrash. mlx_lm non ha il problema perche'
     * `wired_limit()` (mlx_lm/generate.py:257) pinna a `max_recommended_working_set_size`, che su
     * questo M5 Max vale 96 GiB (`sysctl iogpu.wired_limit_mb` = 98304) -> Mixtral interamente
     * pinnato. Prova che chiude TUTTE le ipotesi: (1) i modelli <64 GB (gpt-oss-120b 61 GB,
     * GLM-4.5-Air 56 GB) erano pinnati e VINCONO mlx_lm; solo Mixtral (l'unico >64 GB) perde;
     * (2) un Mixtral SINTETICO alle dimensioni reali (h6144/i16384, L8=11 GB, L16=22,6 GB) gira
     * a PARITA' (L8: 2980 vs 2680 tok/s) o 2,2x PIU' VELOCE (L16: 1434 vs 650) di mlx_lm, e scala
     * LINEARMENTE con i layer -> il codice/path non c'entra. Non era quindi ne' le forme
     * gather_qmm, ne' sorted/unsorted, ne' i kernel: era la RESIDENZA.
     * Ora il cap AUTO = min(massimo OS, footprint+8 GiB), con floor 64 GiB: si alza quel tanto che
     * serve a pinnare il modello senza sovra-pin. Si salta SOLO se nemmeno il massimo OS copre il
     * footprint (allora il wired non e' applicabile). */
    { const char* we = llm_ai_mlx_opt_env("LLM_MLX_WIRED_GB");
      const char* nw = llm_ai_mlx_opt_env("LLM_NO_WIRE");
      const size_t mbytes = llm_mlx_dir_safetensors_bytes(model_dir);
      const long fp_gib = mbytes > 0 ? (long)(mbytes >> 30) : 0;
      long gb = 0;
      if (we && we[0]) gb = atol(we);
      /* PROMOSSO 2026-09-17: AUTO per TUTTI i modelli (era solo mixtral). Il fix Mixtral del
       * 17/09 aveva ristretto l'AUTO a mixtral -> tutti gli altri grandi restavano NON pinnati ->
       * pressione memoria (free ~0,08 GB!) -> CLIFF. MISURATO, 3-6 run per modello, ctx4096:
       * 122B-mxfp4 34,9 -> 21,2 ms/tok (1,65x); gpt-oss-120b 20,8 -> 15,2 (1,37x);
       * GLM-4.5-Air 34,0 -> 28,5 (1,19x); Qwen3-8B 12,39 -> 12,04 (neutro). Nessun danno trovato.
       * Kill-switch: LLM_NO_WIRE=1 (o LLM_MLX_WIRED_GB=N per forzare). */
      else if (nw == NULL && fp_gib >= 64 && !llm_mlx_weights_backend_packed()) {   /* packed: i pesi sono mmap a richiesta, non vanno pinnati (il pin li leggerebbe tutti) */
          /* Massimo consentito dall'OS/MLX = lo stesso valore che pinna mlx_lm. */
          long maxrec_gb = 0;
          { mlx_device_info info = mlx_device_info_new();
            size_t mrs = 0;
            if (mlx_device_info_get(&info, m->device) == 0 &&
                mlx_device_info_get_size(&mrs, info, "max_recommended_working_set_size") == 0 && mrs > 0)
                maxrec_gb = (long)(mrs >> 30);
            mlx_device_info_free(info); }
          if (maxrec_gb <= 0) {
              size_t ramsz = 0; size_t sz = sizeof(ramsz);
              if (sysctlbyname("hw.memsize", &ramsz, &sz, NULL, 0) == 0 && ramsz > 0)
                  maxrec_gb = (long)((ramsz * 6 / 10) >> 30);   /* fallback 60% RAM */
          }
          gb = 64;                                  /* floor storico (min(60% RAM,64)) */
          if (maxrec_gb > 0 && gb > maxrec_gb) gb = maxrec_gb;
          if (fp_gib > 0) {                         /* alza il cap per coprire il footprint */
              long need = fp_gib + 8;
              if (maxrec_gb > 0 && need > maxrec_gb) need = maxrec_gb;
              if (gb < need) gb = need;
          }
      }
      if (gb > 0 && we == NULL && fp_gib > 0 && gb < fp_gib) {
          fprintf(stderr, "[wired] skip: modello %.1f GiB > cap OS %ld GiB (nemmeno il massimo OS "
                          "copre il footprint; LLM_MLX_WIRED_GB per forzare)\n",
                  (double)mbytes / 1073741824.0, gb);
          gb = 0;
      }
      if (gb > 0) { size_t prev = 0;
          int rc = mlx_set_wired_limit(&prev, (size_t)gb << 30);
          fprintf(stderr, "[wired] model_type=%s GB=%ld (footprint=%ld GiB) rc=%d prev=%zu\n",
                  m->cfg.model_type, gb, fp_gib, rc, prev); } }

    /* AUTO-POLICY leve model-dependent (2026-09-12) — vedi
     * Todo/(open) - MLX-Leve-Model-Dependent-Fine-Tuning.md. Abilita leve misurate
     * order-invarianti + parità IDS, SOLO per il modello che ne beneficia (mai globale).
     * `setenv(..., overwrite=0)`: non sovrascrive una scelta esplicita dell'utente.
     * Kill-switch: LLM_NO_<LEVA> (il loader salta l'abilitazione). */
    if (strcmp(m->cfg.model_type, "gemma4") == 0 && llm_ai_mlx_opt_env("LLMMETAL_NO_FUSE_GEGLU_METAL") == NULL) {
        llm_engine_opt_auto("LLMMETAL_FUSE_GEGLU_METAL", "1");  /* +1,2% decode (unico dense_geglu_ffn) */
        fprintf(stderr, "[auto-policy] gemma4 -> LLMMETAL_FUSE_GEGLU_METAL=1\n");
    }
    /* gemma4: bf16 "matmul" (g_bf16_all, NON bfloat16_input). Il checkpoint e' dtype=bfloat16
     * → bf16 e' il dtype NATIVO (LLM girava f32 = "leak fp32"; rapid/mlx-lm usano bf16). Misurato
     * +21% decode; il bit `embed` e' piu' lento e `both` aveva argmax 9,0% -> solo `matmul`
     * (argmax 7,4%, acc 2,0% = livello accettato; gate §44). Kill-switch LLM_NO_BF16. */
    if (strcmp(m->cfg.model_type, "gemma4") == 0 && llm_ai_mlx_opt_env("LLM_NO_BF16") == NULL) {
        llm_mlx_apply_bf16_mode(m, "matmul", "auto-policy gemma4");
        fprintf(stderr, "[auto-policy] gemma4 -> bf16 matmul\n");
    }
    /* oQ A8 (prefill INT8 x Q4/Q5 sui tensor unit M5) e' MODEL-DEPENDENT, misurato con
     * llm_batch_scale_probe (sessione nuova + warm-up):
     *   qwen3 denso (Qwen3-8B, hidden 4096): N=1024/2048/4096 -> ON/OFF 0,72x/0,84x/0,77x
     *                                        = **ON vince +16..28%**
     *   llama (Llama-1B, hidden 2048):       N=16..2048 -> ON/OFF 3,38x..1,93x = **ON perde 2-6x**
     *     (l'overhead per-call del bridge eager non si ammortizza sui GEMM piu' piccoli)
     * -> abilitato SOLO per qwen3 denso. setenv(...,overwrite=0): una scelta esplicita
     * dell'utente (LLMMETAL_OQ_A8=1 o =0) vince SEMPRE su questa auto-policy. */
    /* AUTO-POLICY (riattivata 2026-09-19 sera, dopo la diagnosi): il "bug qualita'" NON era il
     * W8A8 ma la combo con bf16-mode OFF (guard in llm_mlx_oq_a8_active_for). Con bf16 ON la
     * qualita' e' identica a MLX (score 256 pos: W8A8 89,8% vs MLX 90,6%) -> il W8A8 resta
     * attivo di default sui qwen3 come deciso il 2026-09-18. */
    if ((strcmp(m->cfg.model_type, "qwen3") == 0 || strcmp(m->cfg.model_type, "qwen3_5") == 0) && llm_ai_mlx_opt_env("LLMMETAL_OQ_A8") == NULL) {
        llm_engine_opt_auto("LLMMETAL_OQ_A8", "1");
        fprintf(stderr, "[auto-policy] qwen3 -> LLMMETAL_OQ_A8=1 (misurato +16-28%% prefill N>=1024; "
                        "su llama sarebbe -2/-6x)\n");
    }
    if (strcmp(m->cfg.model_type, "qwen3_next") == 0 && llm_ai_mlx_opt_env("LLM_NO_MXFP4_ACT_F16") == NULL) {
        llm_engine_opt_auto("LLM_MXFP4_ACT_F16", "1");     /* +7% prefill (misurato neutro su qwen3_5_moe) */
        fprintf(stderr, "[auto-policy] qwen3_next -> LLM_MXFP4_ACT_F16=1\n");
    }
    /* B7 (2026-09-29): opzione di REGISTRO `kvquant` = off|8[:finestra]|auto[:soglia]|16.
     * `16` = KV in bf16 esplicito (nessuna quant). `auto` = attiva l'int8 Splash da sola quando
     * il contesto supera la soglia (default 8192, il crossover misurato). Default del registro:
     * `auto`. Precedenza: opzione di registro > env legacy > config.json. */
    if (!m->cfg.kv_quantize) {
        char kvs[64];
        if (llm_ai_mlx_opt_get_str("kvquant", kvs, sizeof kvs) == 0 && kvs[0]) {
            if (strncmp(kvs, "off", 3) == 0) {
                /* resta bf16 (default) */
            } else if (strncmp(kvs, "auto", 4) == 0) {
                /* W5 (2026-10-03): default 8192 -> 65536. L'int8 e' una feature di MEMORIA (contesti
                 * estremi): ai contesti normali (<=64k) il kernel int8 di decode e' ~3x piu' lento
                 * dell'FP16 in-place, quindi NON conviene di default. Override: `kvquant=auto:N`. */
                int trig = 65536; const char* c = strchr(kvs, ':');
                if (c) trig = atoi(c + 1);
                if (trig < 512) trig = 512;
                m->cfg.kv_quantize_auto = true;
                m->cfg.kv_quantize_auto_trigger = trig;
                fprintf(stderr, "[kvquant] auto: int8 Splash oltre %d token (finestra 2048)\n", trig);
            } else {
                int bits = atoi(kvs);
                int thr = 0;
                const char* c = strchr(kvs, ':');
                if (c) thr = atoi(c + 1);
                if (bits == 16) {
                    m->cfg.kv_quantize = false; m->cfg.kv_quantize_bits = 16; m->cfg.kv_quantize_threshold = 0;
                    fprintf(stderr, "[kvquant] bf16 (nessuna quant, opzione di registro)\n");
                } else if (bits == 8) {
                    /* B7 (2026-09-29): KV-quant SPLASH int8 (pool int8 storage primario + read fused). */
                    m->cfg.kv_quantize = true;
                    m->cfg.kv_quantize_bits = 8;
                    m->cfg.kv_quantize_threshold = thr > 0 ? thr : 2048;
                    fprintf(stderr, "[kvquant] int8 Splash attivata threshold=%d\n", m->cfg.kv_quantize_threshold);
                } else if (bits == 4) {
                    fprintf(stderr, "[kvquant] bits=4 non supportato dal pool Splash (solo 8)\n");
                } else {
                    fprintf(stderr, "[kvquant] valore '%s' non valido (off|8[:finestra]|auto[:soglia]|16)\n", kvs);
                }
            }
        }
    }
    /* LLM_KVQUANT (=1 attiva; _BITS default 8; _THRESH default 2048): abilita la KV-quant T3.2
     * (cold block affine) via env, senza editare il config.json dei modelli (nessun config lo
     * imposta oggi). NB: il path e' DEQUANT-ON-READ (layer_forward dequantizza la cold all'inizio
     * e la ri-quantizza alla fine) -> riduce la memoria a contesto lungo ma costa 2xO(pos)/token. */
    if (!m->cfg.kv_quantize && 0 && llm_ai_mlx_opt_env("LLM_KVQUANT") != NULL) {   /* B7: env disattivata (port Splash incompleto, vedi TODO) */
        const char* b = llm_ai_mlx_opt_env("LLM_KVQUANT_BITS");
        const char* t = llm_ai_mlx_opt_env("LLM_KVQUANT_THRESH");
        m->cfg.kv_quantize = true;
        m->cfg.kv_quantize_bits = b ? atoi(b) : 8;
        m->cfg.kv_quantize_threshold = t ? atoi(t) : 2048;
        fprintf(stderr, "[kvquant] attivato bits=%d threshold=%d\n",
                m->cfg.kv_quantize_bits, m->cfg.kv_quantize_threshold);
    }

    /* mlx_load_safetensors non ha implementazione GPU ("Load::eval_gpu Not
     * implemented", verificato con un errore runtime reale) -- il
     * caricamento dei pesi da disco va sempre fatto su uno stream CPU,
     * indipendentemente dallo stream (GPU-preferred) usato per il calcolo
     * dei layer sotto. Memoria unificata Apple Silicon: gli array caricati
     * su CPU sono utilizzabili senza copie esplicite dalle op successive su
     * stream GPU. */
    mlx_stream cpu_stream = mlx_default_cpu_stream_new();
    bool shards_ok = load_all_shards(model_dir, cpu_stream, &m->weights);
    mlx_stream_free(cpu_stream);
    /* Role map `.gmbarch` dell'arch (da `config.json`): se i pesi sono chiavati coi nomi CANONICI
     * GGUF (artefatto MLX derivato da un GGUF via `LLM MODEL SAVE`), il forward chiede nomi HF:
     * `multishard_get` traduce HF->canonico via questa mappa (fallback-only, la lookup diretta dei
     * modelli HF nativi riesce sempre -> nessun impatto). Prima di ogni lookup (awq/pretouch/forward). */
    if (shards_ok) {
        char archp[2048]; LlmDesc adesc; memset(&adesc, 0, sizeof adesc);
        if (llmdesc_resolve(model_dir, &adesc, archp, sizeof archp) == 0 && archp[0]) {
            LlmCodecRoleMap* rm = (LlmCodecRoleMap*)calloc(1, sizeof(LlmCodecRoleMap));
            if (rm != NULL) { if (llmcodec_rolemap_load(archp, rm) == 0) m->weights.gguf_rm = rm; else free(rm); }
        }
    }
    if (!shards_ok) {
        llm_mlx_model_destroy(m);
        free(m);
        return NULL;
    }
    /* AWQ (autoawq GEMM): dequantizza `<base>.qweight/qzeros/scales` in `<base>.weight` F16
     * PRIMA di qualunque lookup (le wcache memorizzano i miss) e PRIMA di auto_pair/pretouch. */
    {
        int awq_n = awq_synthesize_weights(&m->weights, m->stream);
        if (awq_n < 0) {
            fprintf(stderr, "llm_ai_mlx_load_model: awq_synthesize_weights fallita\n");
            llm_mlx_model_destroy(m);
            free(m);
            return NULL;
        }
        if (awq_n > 0) {
            fprintf(stderr, "[awq] dequantizzati %d tensori qweight/qzeros/scales -> <base>.weight F16\n", awq_n);
            llm_mlx_wcache_clear();
        }
    }
    /* GPTQ (autogptq/gptqmodel) e bitsandbytes NF4: stesso hook dell'AWQ, per i checkpoint
     * 4-bit che non hanno `<base>.weight` plain. Va PRIMA di auto_pair/pretouch. */
    {
        int qn = gptq_nf4_synthesize_weights(&m->weights, m->stream);
        if (qn < 0) {
            fprintf(stderr, "llm_ai_mlx_load_model: gptq_nf4_synthesize_weights fallita\n");
            llm_mlx_model_destroy(m);
            free(m);
            return NULL;
        }
        if (qn > 0) {
            fprintf(stderr, "[quant] dequantizzati %d tensori GPTQ/NF4 -> <base>.weight F16\n", qn);
            llm_mlx_wcache_clear();
        }
    }
    /* TurboQuant (PolarQuant-MLX, mode:"turboquant"): dequant `<base>.weight U32 + scales + signs
     * + codebook` in F16 plain. Stesso hook (PRIMA di auto_pair/pretouch). */
    {
        int tqn = turboquant_synthesize_weights(&m->weights, m->stream);
        if (tqn < 0) {
            fprintf(stderr, "llm_ai_mlx_load_model: turboquant_synthesize_weights fallita\n");
            llm_mlx_model_destroy(m);
            free(m);
            return NULL;
        }
        if (tqn > 0) {
            fprintf(stderr, "[turboquant] dequantizzati %d tensori -> <base>.weight F16\n", tqn);
            llm_mlx_wcache_clear();
        }
    }
    /* Mixtral va sanitizzato PRIMA del pretouch, come mlx_lm: materializzare qui gli
     * expert separati e poi creare gli stack produce due copie residenti del MoE
     * (misurato sul 8x22B: 79.39 -> 155.49 GB attivi). Per le altre architetture il
     * pretouch resta nella posizione storica. */
    const bool is_mixtral = strcmp(m->cfg.model_type, "mixtral") == 0;
    const bool pretouch_weights = llm_mlx_pretouch_weights_enabled();
    if (!is_mixtral && pretouch_weights)
        llm_mlx_pretouch_weights(&m->weights);
    llm_mlx_qp_clear();
    llm_mlx_register_module_qparams(model_dir, &m->weights, m);
    if (m->embed_q_group > 0) llm_mlx_embed_qp_set(m->embed_q_group, m->embed_q_bits);
    llm_mlx_dp_memory("post-shard-load"); /* prima dello stacking: sono i GB dei soli pesi */
    /* Il dtype delle scale si conosce SOLO qui: e' nel checkpoint, non nel config. */
    llm_mlx_auto_pair_act_dtype(m, dtype_explicit);

    /* Qwen4-Exp N-gram/PLE: la tabella di embedding vive in un file separato
     * (`ngram_table.bin`, formato safetensors), troppo grande per stare nell'index dei pesi
     * principali (30GB su un checkpoint reale). Aperta SOLO se il config ha layer PLE
     * attivi, via qwen4_exp_ngram_table_open -- parsa l'header JSON a mano e tiene il file
     * aperto per pread() mirati a riga, MAI mlx_load_safetensors su questo file (vedi
     * commento su LlmMlxModel.ngram_fd: quel percorso forzerebbe la materializzazione
     * dell'intero array a ogni gather). Se il file manca o l'header e' malformato, i layer
     * PLE continuano a rifiutarsi esplicitamente (nessun crash del load dell'intero modello). */
    if (m->cfg.ple_layer_ids_n > 0) {
        char ngram_path[1200];
        snprintf(ngram_path, sizeof(ngram_path), "%s/ngram_table.bin", model_dir);
        m->ngram_table_loaded = qwen4_exp_ngram_table_open(ngram_path, m);
        if (!m->ngram_table_loaded) {
            /* Checkpoint UFFICIALE mlx-community: niente `ngram_table.bin` monolitico, la
             * tabella e' inline nei safetensors principali in 128 shard row-wise. Stesso API
             * a valle (qwen4_exp_ngram_read_rows), lettura sempre on-demand via pread. */
            m->ngram_table_loaded = qwen4_exp_ngram_table_open_shards(model_dir, m);
            if (m->ngram_table_loaded) {
                fprintf(stderr, "llm_ai_mlx_load_model: N-gram/PLE da %d shard inline "
                                "(rows_per_shard=%lld, bits=%d group=%d)\n",
                        m->ngram_nshards, (long long)m->ngram_rows_per_shard,
                        m->ngram_table_bits, m->ngram_table_group_size);
            }
        }
        if (!m->ngram_table_loaded) {
            fprintf(stderr, "llm_ai_mlx_load_model: ple_layer_ids non vuoto ma %s assente/illeggibile -- "
                            "i layer PLE si rifiuteranno esplicitamente\n", ngram_path);
        }
    }

    /* FASE 1b.3 (Mixtral): impila i pesi per-esperto separati in un unico tensore
     * stacked per gate_proj/up_proj/down_proj, UNA SOLA VOLTA qui (non ad ogni
     * forward) -- vedi commento su stack_mixtral_moe_experts sopra per il perché. */
    const bool is_mixtral_arch = strcmp(m->cfg.model_type, "mixtral") == 0;
    const bool is_olmoe_arch = strcmp(m->cfg.model_type, "olmoe") == 0;
    if (is_mixtral_arch || is_olmoe_arch) {
        bool sok = is_olmoe_arch
            ? stack_moe_experts(&m->cfg, &m->weights, m->stream, "mlp", "gate_proj", "up_proj", "down_proj")
            : stack_moe_experts(&m->cfg, &m->weights, m->stream, "block_sparse_moe", "w1", "w3", "w2");
        if (!sok) {
            fprintf(stderr, "llm_ai_mlx_load_model: stack_moe_experts fallita\n");
            llm_mlx_model_destroy(m);
            free(m);
            return NULL;
        }
        /* Copia rapidMLX moe_fusion.py: dopo lo stack, fonde gate+up in un
         * solo tensore per layer (una gather_qmm nel decode invece di due). */
        if (is_mixtral_arch && !fuse_mixtral_gate_up(&m->cfg, &m->weights, m->stream)) {
            fprintf(stderr, "llm_ai_mlx_load_model: fuse_mixtral_gate_up fallita\n");
        }
        /* Una sola eval di TUTTI i parametri finali (kept + stack), non 504 eval
         * indipendenti: e' la sequenza di mlx_lm load_model(sanitize -> load -> eval).
         * LLM_NO_STACK_EVAL conserva il kill-switch diagnostico storico. */
        if (pretouch_weights && !llm_env_isset("LLM_NO_STACK_EVAL"))
            llm_mlx_pretouch_weights(&m->weights);
    }

    /* Kimi Linear: deriva i tensori MLA assorbiti (embed_q/unembed_out) da kv_b_proj e
     * iniettali come shard sintetico (UNA VOLTA a load). I layer KDA sono saltati. */
    if (strcmp(m->cfg.model_type, "kimi_linear") == 0) {
        if (!kimi_linear_synthesize_absorbed_mla(&m->cfg, &m->weights, m->stream)) {
            fprintf(stderr, "llm_ai_mlx_load_model: kimi_linear_synthesize_absorbed_mla fallita\n");
            llm_mlx_model_destroy(m);
            free(m);
            return NULL;
        }
    }

    /* Hoist il cast bf16/f16->fp32 delle scale fuori dal percorso per-token (default ON;
     * LLM_F32_SCALES=0 opt-out). Prima del pack QKV perche' llm_mlx_attn_quant popola qs/qb dal map. */
    llm_mlx_promote_scales_f32(m);

    /* QKV candidate: pack only the two validated naming/architecture families.
     * Originals remain available for fallback, LoRA and runtime dtype selection. */
    if (llm_mlx_qkv_enabled()) {
        int packed = 0;
        if (strcmp(m->cfg.quant_mode, "affine") == 0 &&
            (strcmp(m->cfg.model_type, "llama") == 0 || strcmp(m->cfg.model_type, "qwen3") == 0)) {
            for (int l = 0; l < m->cfg.n_layers; ++l) {
                GattnQuant* c = llm_mlx_attn_quant(m, l);
                if (!c) continue;
                mlx_array w[3] = {c->qw, c->kw, c->vw};
                mlx_array s[3] = {c->qs, c->ks, c->vs};
                mlx_array b[3] = {c->qb, c->kb, c->vb};
                if (llm_mlx_qkv_pack(&c->packed_qkv, w, s, b, m->stream)) ++packed;
            }
        }
        fprintf(stderr, "[packed-qkv] model=%s packed=%d/%d%s\n", m->cfg.model_type,
                packed, m->cfg.n_layers, packed ? "" : " fallback: architecture/quantization/cache ineligible");
    }
    /* P4 memory plan: calcolato e stampato ORA al load (a pesi materializzati, KV ancora assente),
     * non alla prima `append`. Il piano e' a livello MODELLO (dipende solo da cfg e dai pesi), quindi
     * anticiparlo non cambia i numeri ma fa uscire la diagnostica all'avvio — prima del prompt in
     * `fastllm chat`, non dopo il primo messaggio. Idempotente: `p4_plan_done` rende la chiamata in
     * session_append un no-op. */
    llm_p4_plan_init(m);
    llm_mlx_dp_memory("post-load"); /* dopo lo stacking: il delta da post-shard-load e' nostro */
    /* W1 (2026-09-18) — DUMP DEL RAMO ATTIVO, una volta per load, dietro LLM_WHICH_PATH=1.
     * REGOLA branch-first (AGENTS §0sexies / Hard-Lessons/Ramo-Sbagliato-Prima-Del-Kernel.md):
     * prima di misurare, far dire all'engine QUALE percorso gira e PER QUALE flag. Caso reale:
     * LLM_KVQUANT=1 da solo non attivava il dequant-on-read -> percorso legacy per giorni.
     * PUNTO SICURO: qui, dopo la finalizzazione del cfg (il tentativo 1 moriva chiamandolo prima).
     * `want_bf16` e' la locale di questa funzione, in scope. Nessun costo quando il flag e' assente. */
    if (getenv("LLM_WHICH_PATH")) {
        LlmWhichPath wp; memset(&wp, 0, sizeof(wp));
        wp.model_type = m->cfg.model_type;
        wp.dt_name = want_bf16 ? "bf16" : ((m->cfg.quant_mode && strcmp(m->cfg.quant_mode, "mxfp4") == 0) ? "fp32" : "f16");
        wp.dtype_src = "policy(cfg/per_tensor/LLM_*)";
        wp.quant_name = m->cfg.quant_mode;
        wp.quant_bits = m->cfg.quant_bits;
        wp.kv_quant = m->cfg.kv_quantize;
        wp.kv_quant_bits = m->cfg.kv_quantize_bits;
        wp.kv_quant_thresh = m->cfg.kv_quantize_threshold;
        wp.kv_read = (m->cfg.kv_quantize && llm_ai_mlx_opt_env("LLM_KV_DEQUANT_READ")) ? 1 : 0;
        wp.kv_read_src = llm_ai_mlx_opt_env("LLM_KV_DEQUANT_READ") ? 1 : (m->cfg.kv_quantize ? 0 : 2);
        wp.kv_slice = llm_ai_mlx_opt_env("LLM_KVSLICE") != NULL;
        wp.kv_seg = llm_ai_mlx_opt_env("LLM_KVSEG") != NULL;
        wp.kv_f16 = llm_ai_mlx_opt_env("LLM_KVF16") != NULL;
        wp.kv_metal = llm_ai_mlx_opt_env("LLMMETAL_KVMETAL") != NULL;
        wp.kv_max_tokens = llm_ai_mlx_opt_env("LLM_KV_MAX_TOKENS") ? atoi(llm_ai_mlx_opt_env("LLM_KV_MAX_TOKENS")) : 0;
        wp.moe_fuse = llm_ai_mlx_opt_env("LLMENGINE_MOE_FUSE_MOE_DECODE") != NULL;
        wp.moe_mxfp4 = llm_ai_mlx_opt_env("LLMENGINE_MOE_FUSE_MOE_MXFP4") != NULL;
        wp.moe_gateup = llm_ai_mlx_opt_env("LLMENGINE_MOE_GATEUP_FUSE") != NULL;
        wp.moe_n = m->cfg.n_experts;
        wp.moe_topk = m->cfg.top_k;
        wp.at_flash_decode = llm_ai_mlx_opt_env("LLM_GEMMA_FLASH_DECODE") != NULL;
        wp.at_flash_prefill = llm_ai_mlx_opt_env("LLM_GEMMA_FLASH_PREFILL") != NULL;
        wp.at_fuse_rope = llm_ai_mlx_opt_env("LLM_FUSE_ROPE") != NULL;
        wp.at_sliding = m->cfg.sliding_window > 0;
        wp.w_packed_qkv = (strcmp(m->cfg.quant_mode, "affine") == 0 &&
                           (strcmp(m->cfg.model_type, "llama") == 0 || strcmp(m->cfg.model_type, "qwen3") == 0));
        wp.w_wcache = llm_ai_mlx_opt_env("LLM_WCACHE") != NULL;
        wp.w_reshape_canon = llm_ai_mlx_opt_env("LLM_RESHAPE_CANONICAL") != NULL;
        wp.w_scales_bf16 = want_bf16 ? 1 : 0;
        wp.w_gemvq4 = llm_ai_mlx_opt_env("LLM_GEMVQ4") != NULL;
        wp.w_oq_a8 = llm_ai_mlx_opt_env("LLMMETAL_OQ_A8") != NULL;
        wp.x_compile = llm_ai_mlx_opt_env("LLM_COMPILE") != NULL;
        wp.x_fixkv = llm_ai_mlx_opt_env("LLM_FIXKV") != NULL;
        wp.x_compile_dense = llm_ai_mlx_opt_env("LLM_COMPILE_DENSE") != NULL;
        wp.x_async = llm_ai_mlx_opt_env("LLM_ASYNC_DECODE") != NULL && llm_ai_mlx_opt_env("LLM_NO_ASYNC_DECODE") == NULL;
        wp.x_sampler_legacy = llm_ai_mlx_opt_env("LLM_SAMPLER_LEGACY") != NULL;
        llm_mlx_which_path_dump(&wp);
    }
    /* D15: prefix-cache PERSISTENTE — se l'opzione `prefix_cache` e' impostata, ricarica i
     * prefissi salvati (nome+token) e li registra (radix); con il tier SSD attivo la KV e'
     * restaurabile, quindi il riuso evita il re-prefill (TTFT cached) anche tra riavvii. */
    { char pp[2048];
      if (llm_prefix_cache_path(m, pp, (int)sizeof pp)[0] != '\0') {
          int nl = llm_ai_mlx_model_prefix_load((llm_ai_mlx_model_handle)m, pp);
          if (nl > 0) fprintf(stderr, "[prefix] %d prefissi persistenti caricati da %s\n", nl, pp);
      }
    }

    llm_mlx_packed_release_wired(m);
    return m;
}

void llm_ai_mlx_free_model(llm_ai_mlx_model_handle handle) {
    if (handle == NULL) return;
    LlmMlxModel* m = (LlmMlxModel*)handle;
    /* Profilo routing -> hotlist (opzione `moe_profile`): scritto alla chiusura del modello. */
    { char pp[1200];
      if (llm_ai_mlx_opt_get_str("moe_profile", pp, sizeof pp) == 0 && pp[0] != '\0') {
          if (llm_ai_mlx_moe_prof_write(pp) == 0)
              fprintf(stderr, "[moe-profile] scritto %s\n", pp);
      } }
    llm_mlx_kvseg_reset_all();   /* LLM_KVSEG: libera main/segmento per-layer */
    llm_mlx_pad512_reset();      /* PAD512: i pesi padded referenziano il modello */
    llm_mlx_gateup_reset();      /* FUSE_GATEUP: idem per i pesi gate+up concatenati */
    llm_mlx_model_destroy(m);
    free(m);
}
