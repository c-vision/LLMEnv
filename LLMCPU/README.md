# LLMCPU

Kernel numerici per CPU, in C99 puro, **deterministici**: gli stessi byte in uscita su ogni
percorso (scalare, NEON, AVX2, OpenMP). Dipendono solo da libm (OpenMP è opzionale).

È il primo mattone di un percorso **solo CPU** per LLMEnv (nessun Metal, nessun MLX): serve a
(1) far girare modelli senza GPU, anche su Linux e Windows, (2) avere un **oracolo di parità**
bit-esatto contro cui confrontare i backend GPU, (3) testare in CI senza GPU.

Stato: **F1 del piano** «Motore CPU-solo MoE» (vault GMBasicMonoRepo, `Piani/`). Per ora
solo i kernel foglia; il forward guidato dai `.gmbarch` e il backend in `LLMEngine` non ci sono
ancora. Il modulo **non è agganciato** al CMake radice.

## Cosa c'è

| Funzione | Cosa fa |
|---|---|
| `llmcpu_rmsnorm` | RMSNorm, accumulo in double |
| `llmcpu_situ_glu` | SiTU-GLU su `[gate \| up]` |
| `llmcpu_shortconv` | convoluzione causale depthwise + SiLU, con stato portato |
| `llmcpu_kda_decay`, `llmcpu_kda_step` | decadimento e passo di ricorrenza della Kimi Delta Attention |
| `llmcpu_matmul`, `llmcpu_matmul_bf16` | matmul f32 e bf16 (bf16 ≡ f32 allargato, bit per bit) |
| `llmcpu_matmul_mxfp4`, `llmcpu_mxfp4_dequant` | MXFP4 (E2M1 + scala E8M0 ogni 32): il matmul legge i nibble **senza dequantizzare in memoria** |

API e semantica: [`include/llmcpu.h`](include/llmcpu.h).

## Il contratto numerico

Compilare con `-ffp-contract=off` e **senza** `-ffast-math`. Gli accumulatori sono double; il
percorso scalare è il riferimento; AVX2 e NEON usano la **stessa partizione a 4 accumulatori e lo
stesso albero di riduzione**; OpenMP divide solo le righe di output. Molti cicli sembrano
srotolati senza motivo: fissano l'**ordine di somma**. Non semplificarli.

## Provarlo

```sh
tests/run_bitexact.sh                 # scalare puro == SIMD == -O0 == OpenMP, bit per bit
cmake -S . -B /tmp/llmcpu-build && cmake --build /tmp/llmcpu-build && ctest --test-dir /tmp/llmcpu-build
```

`test_llmcpu` confronta ogni kernel con un riferimento ingenuo in double scritto indipendentemente
dalle formule di `llmcpu.h`, e verifica le proprietà di bit-esattezza. Gli ingressi sono
sintetici e deterministici: nessun peso di terzi nel repo. La prova di sensibilità: compilando con
`-ffast-math` le uscite cambiano e `run_bitexact.sh` lo rileva.

## Origine e licenza

Derivato da [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) (Apache-2.0). Vedi
[`NOTICE`](NOTICE) per le modifiche e l'attribuzione.
