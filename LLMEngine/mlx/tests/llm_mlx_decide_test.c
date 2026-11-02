/* llm_mlx_decide_test.c — DECIDE (ABI v8, CAP_DECIDE): test MODEL-FREE della matematica di
 * scoring (bias/T/softmax mascherata/pad/argmax) e della validazione del piano.
 * Non carica pesi: la parte che legge i logits è coperta da llm_mlx_decide_e2e.c (model path). */
#include <stdio.h>
#include <string.h>

#include "llmengine.h"
#include "llmengine_mlx.h"

int main(void) {
    int fails = 0;
    char out[4096];
    out[0] = 0;

    if (llm_ai_mlx_decide_selftest(out, sizeof(out)) != 0) fails++;
    printf("%s", out);

    /* Validazione del piano (senza sessione: i controlli avvengono prima del readout). */
    LlmEngineDecideOption pad[2] = {{-1, 0.0f, 1.0f}, {-1, 0.0f, 1.0f}};
    if (llm_ai_mlx_decide_plan_create(NULL, pad, 2, 1.0f) != NULL) fails++;
    if (llm_ai_mlx_decide_plan_create((llm_ai_mlx_session_handle)0x1, pad, 2, 1.0f) != NULL) fails++;

    LlmEngineDecideOption bad[2] = {{100, 0.0f, 1.0f}, {-2, 0.0f, 1.0f}};
    if (llm_ai_mlx_decide_plan_create((llm_ai_mlx_session_handle)0x1, bad, 2, 1.0f) != NULL) fails++;

    LlmEngineDecideOption ok[1] = {{100, 0.0f, 1.0f}};
    if (llm_ai_mlx_decide_plan_create((llm_ai_mlx_session_handle)0x1, ok, 1, 1.0f) == NULL) fails++;
    if (llm_ai_mlx_decide_plan_run(NULL, NULL, NULL, NULL) != -1) fails++;

    printf("DECIDE-TEST %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
