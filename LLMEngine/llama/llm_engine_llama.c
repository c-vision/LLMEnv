/* llm_engine_llama.c — adapter del motore llama.cpp all'ABI comune `llmengine`.
 * Delega 1:1 alle funzioni native `llm_ai_*` (nessuna logica duplicata). llama.cpp possiede
 * tokenizer/template e lavora a chat di testo: caps = TEXT. Gli handle nativi sono `int`:
 * li incapsuliamo in un void* (intptr_t), non-NULL per handle validi. */
#include "llmengine.h"
#include "llmengine_llama.h"
#include "llmengine_llama_ocr.h"
#include "llm_engine_opts.h"
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>

/* Memoria del sistema: macOS usa sysctl/mach, Linux /proc/meminfo.
 * Prima erano inclusi <sys/sysctl.h> e <mach/mach.h> SENZA guardia: su Linux
 * <sys/sysctl.h> non esiste ("fatal error: sys/sysctl.h: No such file or directory") e la build
 * del motore llama.cpp si fermava qui. */
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#else
#include <unistd.h>
#endif

/* ── Parametri dal REGISTRO OPZIONI (mai env, vedi Startup-Protocol) ────────────
 * `llm_ai_mlx_opt_get_int` restituisce anche il default compilato, quindi la
 * presenza va decisa con `is_set`; il ponte `opt_env` resta per il registro
 * avanzato (nomi non curati) e per la transizione. */
/* 1 se l'opzione comune `device` vale "cpu" (solo CPU). Mai da env: solo registro opzioni. */
static int lc_device_is_cpu(void) {
    char dev[16] = {0};
    if (llm_ai_mlx_opt_get_str("device", dev, (int)sizeof dev) != 0) return 0;
    return strcmp(dev, "cpu") == 0;
}

static int lc_opt_int(const char* name, int def) {
    if (llm_ai_mlx_opt_is_set(name) == 1) {
        int v = 0;
        if (llm_ai_mlx_opt_get_int(name, &v) == 0) return v;
    }
    const char* s = llm_ai_mlx_opt_env(name);
    if (s != NULL && *s != '\0') {
        char* end = NULL;
        long l = strtol(s, &end, 10);
        if (end != s) return (int)l;
        if (strcmp(s, "auto") == 0) return def;
    }
    return def;
}

static LlmEngineLlmModel lc_load(const char* path) { return (LlmEngineLlmModel)(intptr_t)llm_ai_load_model(path, 0); }
static LlmEngineLlmModel lc_load_opts(const char* path, int n_gpu_layers) { return (LlmEngineLlmModel)(intptr_t)llm_ai_load_model(path, n_gpu_layers); }static void        lc_free(LlmEngineLlmModel m)    { llm_ai_unload_model((int)(intptr_t)m); }
static LlmEngineLlmSession lc_sess(LlmEngineLlmModel m)  { return (LlmEngineLlmSession)(intptr_t)llm_ai_create_session((int)(intptr_t)m, 0, 0, 0); }
static void        lc_dsess(LlmEngineLlmSession s) { llm_ai_destroy_session((int)(intptr_t)s); }

static int lc_append_text(LlmEngineLlmSession s, const char* role, const char* text) {
    return llm_ai_session_append((int)(intptr_t)s, role, text);
}
static char* lc_generate_text(LlmEngineLlmSession s, int max_new) {
    return llm_ai_session_generate((int)(intptr_t)s, max_new);
}
static int lc_set_sampling(LlmEngineLlmSession s, const LlmEngineLlmSampling* sp) {
    if (sp == NULL) return -1;
    return llm_ai_session_set_sampling((int)(intptr_t)s, sp->temperature, sp->top_p, sp->top_k, sp->seed);
}
static void lc_free_str(char* p) { llm_ai_free_string(p); }

/* EMBED (CAP_EMBED) e VISION/OCR (CAP_VISION): capacità del wrapper llama.cpp/mtmd. */
static int lc_emb_dim(LlmEngineLlmModel m) { return llm_ai_emb_dim((int)(intptr_t)m); }
static int lc_embed_text(LlmEngineLlmModel m, const char* text, float* out, int cap) {
    return llm_ai_model_embed_text((int)(intptr_t)m, text, out, cap);
}
static LlmEngineLlmVision lc_vision_load(const char* model_path, const char* mmproj_path, int n_ctx, int n_gpu_layers) {
    return (LlmEngineLlmVision)llm_ai_ocr_load(model_path, mmproj_path, n_ctx, n_gpu_layers);
}
static char* lc_vision_read_image(LlmEngineLlmVision v, const char* image_path, const char* prompt, int max_tokens) {
    return llm_ai_ocr_read_image((llm_ai_ocr_handle)v, image_path, prompt, max_tokens);
}
static char* lc_vision_read_audio(LlmEngineLlmVision v, const char* audio_path, const char* prompt, int max_tokens) {
    return llm_ai_ocr_read_audio((llm_ai_ocr_handle)v, audio_path, prompt, max_tokens);
}
static void lc_vision_unload(LlmEngineLlmVision v) { llm_ai_ocr_unload((llm_ai_ocr_handle)v); }

static const LlmEngineLlmEngine LLMENGINE_LLAMA_LLAMACPP_ENGINE = {
    .name = "llamacpp",
    .caps = LLMMODELIO_CAP_TEXT | LLMMODELIO_CAP_EMBED | LLMMODELIO_CAP_VISION,
    .load_model = lc_load, .load_model_opts = lc_load_opts, .free_model = lc_free,
    .create_session = lc_sess, .destroy_session = lc_dsess,
    .append_ids = NULL, .append_text = lc_append_text,
    .generate_ids = NULL, .generate_text = lc_generate_text,
    .set_sampling = lc_set_sampling,
    .kv_clear = NULL, .kv_stats = NULL,
    .tokenize = NULL, .detokenize = NULL,
    .set_prefill_chunk = NULL, .append_ids_prefix = NULL, .save_prefix = NULL, .generate_batch = NULL,
    .emb_dim = lc_emb_dim, .embed_text = lc_embed_text,
    .vision_load = lc_vision_load, .vision_read_image = lc_vision_read_image,
    .vision_read_audio = lc_vision_read_audio, .vision_unload = lc_vision_unload,
    .lora_clear = NULL, .lora_add = NULL, .lora_set_enabled = NULL, .lora_save = NULL, .lora_load = NULL, .capture_hidden = NULL,
    .free_str = lc_free_str,
};

const LlmEngineLlmEngine* llmengine_llm_engine_llamacpp(void) { return &LLMENGINE_LLAMA_LLAMACPP_ENGINE; }

/* ── Variante a ID di token (`llamacpp_ids`) ──────────────────────────────────────────────────────────────
 * Stessa libreria llama.cpp, ma esposta come motore a id (CAP_IDS): il chiamante porta tokenizer e chat template (FastLLM li
 * costruisce dai metadati del GGUF) e la sessione decodifica/genera id. Serve per eseguire qualunque GGUF che llama.cpp sa
 * caricare con lo stesso flusso (streaming, stop, ragionamento) degli altri motori. */
/* Gli handle nativi partono da 0 e l ABI comune tratta NULL come errore: qui si codificano come handle+1. */
static int g_ids_ctx = 0;   /* contesto richiesto con kv_set_max: 0 = automatico (contesto di addestramento, entro la memoria) */
void llm_ai_shutdown(void);   /* definita in llmengine_llama.c */
static LlmEngineLlmModel lci_load(const char* path) {
    /* Placement dal registro opzioni (2026-10-30): `n_cpu_moe` decide se gli esperti
     * stanno in CPU (file-backed) o sul device; `llama_ngl` quanti strati su Metal.
     * `n_cpu_moe` default AUTO: se il file del modello supera il 60% del budget RAM
     * (o della RAM fisica) gli esperti vanno tutti in CPU — è il caso "modello più
     * grande della RAM", es. 125B su 24 GB. `llama_ram_budget_mb` permette di
     * simulare una macchina più piccola senza toccare il sistema. */
    llm_ai_model_params mp;
    llm_ai_model_params_defaults(&mp);
    mp.n_gpu_layers   = lc_opt_int("llama_ngl", -1);
    mp.n_cpu_moe      = lc_opt_int("n_cpu_moe", -2);
    mp.ram_budget_mb  = lc_opt_int("llama_ram_budget_mb", 0);
    mp.load_mode      = lc_opt_int("llama_load_mode", -1);
    mp.check_tensors  = lc_opt_int("llama_check_tensors", 0);
    mp.no_host        = lc_opt_int("llama_no_host", 0);
    /* device=cpu (opzione comune a tutti i motori): nessuna GPU. `auto`/`gpu` = comportamento storico. */
    mp.cpu_only       = lc_device_is_cpu();

    int h = llm_ai_load_model_ex(path, &mp);
    /* All uscita libera sessioni e modelli PRIMA che ggml distrugga il device Metal (altrimenti GGML_ASSERT sui residency set).
     * Va registrato DOPO il load: gli atexit girano in ordine inverso e il device Metal nasce (e registra il suo distruttore)
     * durante il load, quindi un atexit registrato prima verrebbe eseguito dopo. */
    { static int reg = 0; if (!reg) { reg = 1; atexit(llm_ai_shutdown); } }
    return h < 0 ? NULL : (LlmEngineLlmModel)(intptr_t)(h + 1);
}
static void lci_free(LlmEngineLlmModel m) { llm_ai_unload_model((int)(intptr_t)m - 1); }
/* Contesto della sessione. llama.cpp preassegna l intera KV-cache alla creazione, quindi la scelta dipende dalla memoria:
 *  - richiesta esplicita (> 0): rispettata, ridotta solo se la KV non entra nel budget (meta' della RAM meno i pesi);
 *  - automatico (0): il contesto di addestramento del modello, sempre entro il budget, minimo 2048.
 * Se llama.cpp rifiuta l allocazione si dimezza fino a 2048. Una riga su stderr dice cosa e' stato scelto e perche'. */
/* RAM totale e memoria OTTENIBILE ora (per il budget della KV).
 * macOS: sysctl hw.memsize + host_statistics64 (free+inactive+speculative).
 * Linux: sysconf(_SC_PHYS_PAGES) + /proc/meminfo MemAvailable (stima del kernel, senza swap). */
static void lc_mem_stats(uint64_t* ram, uint64_t* avail) {
    *ram = 0; *avail = 0;
#if defined(__APPLE__)
    size_t rl = sizeof *ram;
    if (sysctlbyname("hw.memsize", ram, &rl, NULL, 0) != 0) *ram = 0;
    vm_statistics64_data_t vs; mach_msg_type_number_t vc = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &vc) == KERN_SUCCESS)
        *avail = ((uint64_t)vs.free_count + vs.inactive_count + vs.speculative_count) * (uint64_t)vm_page_size;
#else
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psz > 0) *ram = (uint64_t)pages * (uint64_t)psz;
    FILE* f = fopen("/proc/meminfo", "r");
    if (f != NULL) {
        char line[256];
        while (fgets(line, sizeof line, f) != NULL) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { *avail = (uint64_t)kb * 1024u; break; }
        }
        fclose(f);
    }
    if (*avail == 0 && *ram > 0) *avail = *ram / 4;   /* fallback prudente */
#endif
}

static LlmEngineLlmSession lci_sess(LlmEngineLlmModel m) {
    const int mh = (int)(intptr_t)m - 1;
    int n_train = 0; size_t kv_tok = 0, mbytes = 0;
    (void)llm_ai_model_ctx_info(mh, &n_train, &kv_tok, &mbytes);
    /* Budget per la KV: il 60% della memoria libera o recuperabile ORA (i pesi sono gia' caricati), al massimo un terzo della RAM. */
    uint64_t ram = 0, avail = 0;
    lc_mem_stats(&ram, &avail);
    uint64_t budget = avail > 0 ? avail / 10 * 6 : ram / 4;
    if (ram > 0 && budget > ram / 3) budget = ram / 3;
    /* Simulazione di una macchina piu' piccola (es. 24 GB su un M5 Max): il budget
     * dichiarato vince su quello misurato, altrimenti la KV mangia la pagina-cache
     * del modello (con un MoE mmap'd da 76 GB sarebbe thrashing, non contesto). */
    int ram_budget_mb = lc_opt_int("llama_ram_budget_mb", 0);
    if (ram_budget_mb > 0) {
        uint64_t cap = (uint64_t)ram_budget_mb * 1024u * 1024u / 3u;
        if (budget > cap) budget = cap;
    }
    (void)mbytes;
    /* contesto massimo la cui KV entra nel budget (KV monotona in n_ctx: ricerca binaria); 0 = ignoto */
    long long fit = 0;
    if (llm_ai_model_kv_bytes(mh, 2048) > 0) {
        long long lo = 2048, hi = 16777216;
        if (llm_ai_model_kv_bytes(mh, hi) <= budget) lo = hi;
        else while (hi - lo > 1024) { long long mid = lo + (hi - lo) / 2; if (llm_ai_model_kv_bytes(mh, mid) <= budget) lo = mid; else hi = mid; }
        fit = lo;
    }
    long long want = g_ids_ctx > 0 ? g_ids_ctx : (n_train > 0 ? n_train : 8192);
    long long eff = want;
    if (fit > 0 && eff > fit) eff = fit;
    if (eff < 2048) eff = 2048;
    int s = -1;
    for (;;) {
        /* Due knob di batch (2026-10-30), prima non esposti:
         * `n_batch` = batch logico del prefill (chunk per llama_decode),
         * `n_ubatch` = microbatch fisico (buffer di calcolo).
         * Misurato: la RAM la decide n_ubatch, non n_batch. Qui servono a
         * scegliere il compromesso prefill/latenza, non a risparmiare memoria. */
        llm_ai_session_params sp;
        llm_ai_session_params_defaults(&sp);
        sp.n_ctx          = (int)eff;
        sp.n_batch        = lc_opt_int("llama_n_batch", 0);
        sp.n_ubatch       = lc_opt_int("llama_n_ubatch", 0);
        sp.n_threads      = lc_opt_int("llama_threads", 0);
        sp.n_threads_batch= lc_opt_int("llama_threads_batch", 0);
        sp.flash_attn     = lc_opt_int("llama_flash_attn", -1);
        sp.offload_kqv    = lc_opt_int("llama_offload_kqv", -1);
        s = llm_ai_create_session_ex(mh, &sp);
        if (s >= 0 || eff <= 2048) break;
        eff /= 2; if (eff < 2048) eff = 2048;
    }
    if (s < 0) return NULL;
    fprintf(stderr, "[llamacpp] contesto %lld token (%s%lld; addestramento %d; KV ~%.2f GiB)%s%s\n", eff,
            g_ids_ctx > 0 ? "richiesto " : "automatico, ", want, n_train,
            (double)llm_ai_model_kv_bytes(mh, eff) / 1073741824.0,
            eff < want ? " -- ridotto per la memoria disponibile" : "",
            (n_train > 0 && eff > n_train) ? " -- oltre il contesto di addestramento: la qualita' puo' degradare" : "");
    return (LlmEngineLlmSession)(intptr_t)(s + 1);
}
static void lci_dsess(LlmEngineLlmSession s) { llm_ai_destroy_session((int)(intptr_t)s - 1); }
static int lci_kv_set_max(LlmEngineLlmModel m, int n) {   /* contesto delle prossime sessioni; 0 = automatico */
    (void)m; g_ids_ctx = n < 0 ? 0 : n; return 0;
}
static int lci_set_sampling(LlmEngineLlmSession s, const LlmEngineLlmSampling* sp) {
    if (sp == NULL) return -1;
    return llm_ai_session_set_sampling((int)(intptr_t)s - 1, sp->temperature, sp->top_p, sp->top_k, sp->seed);
}
static int lci_append_ids(LlmEngineLlmSession s, const int32_t* ids, int n) {
    return llm_ai_session_append_ids((int)(intptr_t)s - 1, ids, n);
}
static int lci_generate_ids(LlmEngineLlmSession s, int max_new, int32_t eos, int32_t* out) {
    return llm_ai_session_generate_ids((int)(intptr_t)s - 1, max_new, eos, out);
}
static int lci_kv_clear(LlmEngineLlmSession s) { return llm_ai_session_cache_clear((int)(intptr_t)s - 1); }
static int lci_kv_stats(LlmEngineLlmSession s, int* used, int* cap) {
    int n_ctx = 0, n_tok = 0;
    if (llm_ai_session_cache_stats((int)(intptr_t)s - 1, &n_ctx, &n_tok, NULL, NULL, NULL) != 0) return -1;
    if (used) *used = n_tok;
    if (cap) *cap = n_ctx;
    return 0;
}

static const LlmEngineLlmEngine LLMENGINE_LLAMA_IDS_ENGINE = {
    .name = "llamacpp_ids",
    .caps = LLMMODELIO_CAP_IDS | LLMMODELIO_CAP_KV | LLMMODELIO_CAP_KV_MAX,
    .load_model = lci_load, .free_model = lci_free,
    .create_session = lci_sess, .destroy_session = lci_dsess,
    .append_ids = lci_append_ids, .generate_ids = lci_generate_ids,
    .set_sampling = lci_set_sampling,
    .kv_clear = lci_kv_clear, .kv_stats = lci_kv_stats, .kv_set_max = lci_kv_set_max,
    .free_str = lc_free_str,
};

#if defined(__APPLE__) && !defined(LLMENGINE_LLAMA_VARIANT_CPU)
#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
/* device=cpu su macOS: ggml registra Metal nel costruttore del registro (compile-time), quindi con
 * questa libreria il device Metal viene comunque inizializzato (~137 MB, ~50 ms) pur senza usarlo.
 * Se accanto a questo dylib c'e' la VARIANTE senza Metal (libllm_ai_llamacpp_cpu.dylib, build opt-in
 * LLMENGINE_LLAMA_CPU_VARIANT) la si carica e si restituisce IL SUO motore: tutte le funzioni
 * dell'ABI appartengono alla variante. Le opzioni gia' impostate qui vengono COPIATE nel registro
 * della variante (ha il suo: libreria separata). Ritorna NULL se la variante non c'e' o non e'
 * utilizzabile: il chiamante ricade sul percorso solo-CPU di questa libreria. */
static const LlmEngineLlmEngine* lc_try_cpu_variant(void) {
    static const LlmEngineLlmEngine* cached = NULL;
    static int tried = 0;
    if (tried) return cached;
    tried = 1;
    Dl_info info;
    if (!dladdr((void*)&lc_try_cpu_variant, &info) || !info.dli_fname) return NULL;
    char path[PATH_MAX];
    char dir[PATH_MAX];
    snprintf(dir, sizeof dir, "%s", info.dli_fname);
    snprintf(path, sizeof path, "%s/libllm_ai_llamacpp_cpu.dylib", dirname(dir));
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return NULL;   /* variante assente: nessun messaggio, e' la configurazione normale */
    int (*v_set)(const char*, const char*) = (int (*)(const char*, const char*))dlsym(h, "llm_ai_mlx_opt_set");
    const LlmEngineLlmEngine* (*v_eng)(void) =
        (const LlmEngineLlmEngine* (*)(void))dlsym(h, "llmengine_llm_engine_llamacpp_ids");
    if (!v_set || !v_eng) { dlclose(h); return NULL; }
    for (int i = 0, n = llm_ai_mlx_opt_count(); i < n; i++) {
        const char* name = NULL; char val[512];
        if (llm_ai_mlx_opt_at(i, &name, NULL, val, (int)sizeof val) != 0 || !name) continue;
        if (llm_ai_mlx_opt_is_set(name) == 1) (void)v_set(name, val);
    }
    cached = v_eng();
    fprintf(stderr, "[llamacpp] device=cpu: variante senza Metal (%s)\n", path);
    return cached;
}
#endif

const LlmEngineLlmEngine* llmengine_llm_engine_llamacpp_ids(void) {
#if defined(__APPLE__) && !defined(LLMENGINE_LLAMA_VARIANT_CPU)
    if (lc_device_is_cpu()) {
        const LlmEngineLlmEngine* v = lc_try_cpu_variant();
        if (v) return v;
    }
#endif
    return &LLMENGINE_LLAMA_IDS_ENGINE;
}
