/* llm_mlx_decide_e2e.c — DECIDE (ABI v8) end-to-end su un modello reale.
 * Uso: llm_mlx_decide_e2e <model_dir>
 * Verifica: logprob delle opzioni == session_logprob_of (stessa posizione), softmax somma 1,
 * argmax coerente, run ripetibile (lo stato della sessione non viene toccato). */
#include <stdio.h>
#include <math.h>

#include "llmengine.h"
#include "llmengine_mlx.h"

int main(int argc, char** argv) {
    if (argc < 2) { printf("uso: llm_mlx_decide_e2e <model_dir>\n"); return 2; }
    llm_ai_mlx_model_handle m = llm_ai_mlx_load_model(argv[1]);
    if (!m) { printf("LOAD FAIL\n"); return 3; }
    llm_ai_mlx_session_handle s = llm_ai_mlx_create_session(m);
    if (!s) { printf("SESSION FAIL\n"); llm_ai_mlx_free_model(m); return 4; }
    int32_t prompt[4] = {1, 2, 3, 4};
    if (llm_ai_mlx_session_append(s, prompt, 4) != 0) { printf("APPEND FAIL\n"); return 5; }

    LlmEngineDecideOption opts[3] = {{100, 0.0f, 1.0f}, {200, 0.0f, 1.0f}, {300, 0.0f, 1.0f}};
    void* plan = llm_ai_mlx_decide_plan_create(s, opts, 3, 1.0f);
    if (!plan) { printf("PLAN FAIL\n"); return 6; }

    float lp[3] = {0}, pr[3] = {0}; int arg = -1;
    if (llm_ai_mlx_decide_plan_run(plan, lp, pr, &arg) != 0) { printf("RUN FAIL\n"); return 7; }

    int ok = 1;
    for (int i = 0; i < 3; i++) {
        float ref = 0.0f;
        if (llm_ai_mlx_session_logprob_of(s, opts[i].option_token_id, &ref) != 0) ok = 0;
        if (fabsf(ref - lp[i]) > 1e-5f) ok = 0;
    }
    float sum = pr[0] + pr[1] + pr[2];
    if (fabsf(sum - 1.0f) > 1e-5f) ok = 0;
    int best = 0;
    for (int i = 1; i < 3; i++) if (pr[i] > pr[best]) best = i;
    if (best != arg) ok = 0;

    float lp2[3] = {0}, pr2[3] = {0}; int arg2 = -1;
    if (llm_ai_mlx_decide_plan_run(plan, lp2, pr2, &arg2) != 0) ok = 0;
    for (int i = 0; i < 3; i++)
        if (fabsf(lp[i] - lp2[i]) > 1e-6f || fabsf(pr[i] - pr2[i]) > 1e-6f) ok = 0;
    if (arg2 != arg) ok = 0;

    printf("lp=[%.6f %.6f %.6f] pr=[%.6f %.6f %.6f] sum=%.6f arg=%d\n",
           lp[0], lp[1], lp[2], pr[0], pr[1], pr[2], sum, arg);
    printf("DECIDE-E2E %s\n", ok ? "PASS" : "FAIL");

    llm_ai_mlx_decide_plan_free(plan);
    llm_ai_mlx_destroy_session(s);
    llm_ai_mlx_free_model(m);
    return ok ? 0 : 1;
}
