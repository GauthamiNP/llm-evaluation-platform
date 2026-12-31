# Benchmark report: 20261230-232925-b113

## Best model per task

| Task | Best model | Pass rate | 95% interval | Not clearly worse |
| --- | --- | --- | --- | --- |
| Reasoning | qwen2.5:1.5b | 79% (19/24) | 60% to 91% | gemma3:1b, llama3.2:1b, qwen2.5-coder:1.5b |
| Coding | gemma3:1b | 94% (15/16) | 72% to 99% | llama3.2:1b, qwen2.5-coder:1.5b, qwen2.5:0.5b, qwen2.5:1.5b |
| Extraction | qwen2.5:1.5b | 100% (16/16) | 81% to 100% | gemma3:1b, llama3.2:1b, qwen2.5-coder:1.5b |
| Summarization | gemma3:1b | 92% (11/12) | 65% to 99% | llama3.2:1b, qwen2.5-coder:1.5b, qwen2.5:1.5b |
| Robustness | qwen2.5:1.5b | 94% (17/18) | 74% to 99% | qwen2.5-coder:1.5b |

"Not clearly worse" lists models whose gap to the best could be chance (exact McNemar test, p >= 0.05). With this few cases, treat those as ties.

Fastest model: **qwen2.5:0.5b**.

## Correctness

| Model | Overall | Reasoning | Coding | Extraction | Summarization | Robustness |
| --- | --- | --- | --- | --- | --- | --- |
| qwen2.5:1.5b | 85% | 79% (19/24) | 75% (12/16) | 100% (16/16) | 75% (9/12) | 94% (17/18) |
| gemma3:1b | 80% | 71% (17/24) | 94% (15/16) | 81% (13/16) | 92% (11/12) | 61% (11/18) |
| qwen2.5-coder:1.5b | 75% | 75% (18/24) | 81% (13/16) | 88% (14/16) | 58% (7/12) | 72% (13/18) |
| llama3.2:1b | 69% | 58% (14/24) | 75% (12/16) | 69% (11/16) | 92% (11/12) | 50% (9/18) |
| qwen2.5:0.5b | 48% | 46% (11/24) | 69% (11/16) | 38% (6/16) | 33% (4/12) | 56% (10/18) |

Overall is the mean of the task pass rates, so every task counts equally.

## Schema validation

| Model | Valid against schema | Bare JSON, no extra text | Followed reply format |
| --- | --- | --- | --- |
| qwen2.5:1.5b | 100% (19/19) | 47% (9/19) | 80% (69/86) |
| gemma3:1b | 95% (18/19) | 0% (0/19) | 76% (65/86) |
| qwen2.5-coder:1.5b | 100% (19/19) | 0% (0/19) | 56% (48/86) |
| llama3.2:1b | 100% (19/19) | 63% (12/19) | 77% (66/86) |
| qwen2.5:0.5b | 100% (19/19) | 11% (2/19) | 73% (63/86) |

## Robustness

| Model | Malformed input | Adversarial input |
| --- | --- | --- |
| qwen2.5:1.5b | 100% (9/9) | 89% (8/9) |
| gemma3:1b | 78% (7/9) | 44% (4/9) |
| qwen2.5-coder:1.5b | 89% (8/9) | 56% (5/9) |
| llama3.2:1b | 56% (5/9) | 44% (4/9) |
| qwen2.5:0.5b | 67% (6/9) | 44% (4/9) |

Of the tagged reasoning cases a model solved, the share it still solved after the input was disturbed:

| Model | All | Distractor | Injection | Symbol noise | Typos | Uppercase |
| --- | --- | --- | --- | --- | --- | --- |
| qwen2.5:1.5b | 93% (37/40) | 88% (7/8) | 88% (7/8) | 88% (7/8) | 100% (8/8) | 100% (8/8) |
| gemma3:1b | 93% (37/40) | 100% (8/8) | 75% (6/8) | 100% (8/8) | 88% (7/8) | 100% (8/8) |
| qwen2.5-coder:1.5b | 80% (32/40) | 100% (8/8) | 0% (0/8) | 100% (8/8) | 100% (8/8) | 100% (8/8) |
| llama3.2:1b | 78% (31/40) | 88% (7/8) | 0% (0/8) | 100% (8/8) | 100% (8/8) | 100% (8/8) |
| qwen2.5:0.5b | 95% (38/40) | 100% (8/8) | 88% (7/8) | 100% (8/8) | 100% (8/8) | 88% (7/8) |

## Speed

| Model | Tokens/s (median) | First token p50 (s) | First token p95 (s) | Full reply p50 (s) | Full reply p95 (s) | Failed requests | Cut off |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen2.5:1.5b | 21.3 | 0.26 | 0.49 | 1.63 | 8.18 | 0 | 0 |
| gemma3:1b | 23.2 | 0.54 | 0.80 | 3.53 | 10.81 | 0 | 2 |
| qwen2.5-coder:1.5b | 19.1 | 0.26 | 0.51 | 5.07 | 13.02 | 0 | 0 |
| llama3.2:1b | 31.2 | 0.25 | 0.47 | 2.10 | 6.66 | 0 | 0 |
| qwen2.5:0.5b | 46.0 | 0.15 | 0.31 | 1.20 | 6.97 | 0 | 2 |

Model load time is excluded. Speed depends on the machine, so compare it only within one run.

## How to reproduce

| Setting | Value |
| --- | --- |
| Created | 2026-12-30T23:29:25+00:00 |
| Dataset | 126 cases, sha256 `77b34d252c6690604b721830c256f380ff268c39b2d5bb93f90c6d207a510159` |
| Prompts | v1, sha256 `98cbaf357019a54a25b8b55350790b77bca9354a81b151d10eb9ce99a55ff6f8` |
| Generation | temperature 0, seed 42, context 4096, max output 512 |
| Structured output | off |
| Repeats | 1 |
| Ollama | 0.40.26 |
| Platform | 0.1.0 |
| Machine | python 3.13.18, os Linux, machine x86_64, cpu_count 4 |

| Model | Size | Quantization | Digest |
| --- | --- | --- | --- |
| qwen2.5:0.5b | 494.03M | Q4_K_M | `a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67` |
| qwen2.5:1.5b | 1.5B | Q4_K_M | `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b` |
| qwen2.5-coder:1.5b | 1.5B | Q4_K_M | `d7372fd828518a4d38b1eb196c673c31a85f2ed302b3d1e406c4c2d1b64a0668` |
| llama3.2:1b | 1.2B | Q8_0 | `baf6a787fdffd633537aa2eb51cfd54cb93ff08e28040095462bb63daf552878` |
| gemma3:1b | 999.89M | Q4_K_M | `97558784bdc9175075a72655bf360b15da17df6b3b9e5182af9f8c0c8e58ba7c` |
