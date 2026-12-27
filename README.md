# Catarata

A small CUDA inference engine for one model on one card: [NVIDIA Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) on a 24 GB RTX 3090.

"Catarata" is Portuguese for a large waterfall. [Leia em português](LEIAME.md).

- Written from scratch in CUDA C++, with the CUDA runtime as its only library. No ggml or llama.cpp code.
- Mamba-2, mixture of experts and attention, with the whole model in VRAM.
- 1M tokens of context.
- OpenAI-compatible server: streaming, thinking, tool calls, sampling on the GPU, conversation cache.
- Its own 4/8-bit weight format and the quantizer that writes it from NVIDIA's BF16 files.

Code comments and names are in Portuguese.

![A rotating voxel pagoda](docs/pagoda.gif)

*A page the model wrote on this engine, from the voxel pagoda prompt described in [Thinking limit](#thinking-limit). It is the best of six runs; four of the six pages worked.*

## Measured

One RTX 3090 (PCIe 4.0 x4), Windows 11, CUDA 12.8, `oito` variant.

| | |
|---|---|
| Writing, no speculative decoding | 220-231 tok/s |
| Reading, 42K-token prompt | about 3,250 tok/s |
| Reading, 100K-token prompt | about 2,170 tok/s |
| VRAM with 1M context allocated | 21.4 GB |
| Longest conversation run so far | 113K tokens |

Compared with the original BF16 weights on 11,234 tokens that were not used for calibration: KL divergence 0.022, same first choice 94.3% of the time, loss 1.414 against 1.412.

## Limits

- Only tested on one RTX 3090 under Windows. The kernels are built for `sm_86`, and the code uses Windows calls in a few places. There is no Linux build yet.
- It needs a 24 GB card. Experts are not offloaded to the CPU.
- One request runs at a time. The others wait in a queue.
- Text only.
- The model can think for a very long time. The server limits it (see [Thinking limit](#thinking-limit)), but the model still makes mistakes in what it writes.

## Build

You need Visual Studio 2022 (C++ tools), the CUDA Toolkit 12.8 and Python 3 with `numpy`, `tokenizers` and `jinja2`.

```bat
motor\compila.bat
quantiza\compila.bat
```

## Get the weights

This repository has no weights. The commands below download NVIDIA's files (63 GB) at a fixed revision, check their hashes, and write the 4/8-bit version.

```bat
python quantiza\baixa.py nvidia/Nemotron-Labs-Cascade-3-30B-A3B 382ac0c782af4bf77e1648df08cbfd219b99dcf1 pesos\original-bf16
python quantiza\plano.py pesos\catarata-q4 catarata.plano
quantiza\quant.exe catarata.plano
```

Copy `tokenizer.json` and `chat_template.jinja` from `pesos\original-bf16` to a folder named `modelo`.

The KL number above comes from weights made with an extra step, `--importancia`, which weighs each input column by how much real text uses it. Without that step the KL was 0.025. To do it, build the engine with `motor\compila.bat exe`, run the original model over your own token ids, and convert the result:

```bat
(echo out_folder & type ids.txt) | motor\catarata.exe pesos\original-bf16 original 20480 GPU-uuid
python quantiza\importancia.py out_folder\importancia.bin importancia.safetensors <number of tokens>
python quantiza\plano.py pesos\catarata-q4 catarata.plano --importancia importancia.safetensors
```

`ids.txt` holds the token count followed by the ids, separated by spaces. The folder must exist. The weight format is described in [docs/FORMATO.md](docs/FORMATO.md) (Portuguese).

### Or convert an existing 4-bit version

`quantiza\converte.py` converts a version of this model that is already in the `compressed-tensors` W4A16 format used by vLLM: symmetric 4-bit integers in groups of 64. The 4-bit weights are kept as they are, and matrices the source stores in BF16 become 8-bit. The download is about 19 GB instead of 63 GB:

```bat
python quantiza\baixa.py QubridAI/Nemotron-Labs-Cascade-3-30B-A3B-W4A16 d6ba50c0cbfd4cb1d50c30569bb9fe0d29cbcda0 pesos\w4a16
python quantiza\converte.py pesos\w4a16 pesos\catarata-w4a16
```

Then start the server with `--pesos pesos\catarata-w4a16`. The result is further from the original model: KL 0.096 for that version, against 0.022 for the weights made with the steps above. GGUF files and other group sizes are not supported.

## Run

```bat
nvidia-smi -L
python servidor\servidor.py --placa GPU-uuid
```

The API is at `http://127.0.0.1:18070/v1`, model name `cascade-3`. It has no authentication, so keep it on `127.0.0.1`.

## Thinking limit

With tools, this model can think until it runs out of tokens and never act. [Others report it](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/discussions/10) with the original weights too. The server stops the thinking after 8,192 tokens, lets the line end, adds one closing sentence and has the model go on to its answer or tool call. It also cuts exact repetition earlier.

Change it for the server with `--raciocinio N`, or for one request with `reasoning_budget_tokens` (`thinking_token_budget` and `thinking_budget` also work). `0` means no limit.

Measured with the voxel pagoda prompt from that discussion, coding tools, temperature 1:

| | |
|---|---|
| No limit, first action | one run reached 65,536 tokens with no action, the other took 55,639 tokens |
| Limit of 8,192, whole task | 3 of 3 runs wrote a complete page in about 4 minutes; 2 of the 3 pages worked |
| Limit of 4,096, whole task | 3 of 3 runs wrote a complete page in 3 to 5 minutes; 2 of the 3 pages worked |

These are few runs, with a small simulated agent that stops after 14 steps.

How the thinking is closed matters. Seven reasonings that reached the limit on the pagoda prompt, each closed in five ways and sampled 8 times, plus eight simple questions asked with the same tools available:

| Close | No reply at all | Tool call on a simple question |
|---|---|---|
| `</think>` | 31 of 56 | 3 of 64 |
| newline, `</think>` | 31 of 56 | 1 of 16 |
| blank line, `</think>` | 21 of 56 | 1 of 16 |
| `</think>`, newline | 0 of 56 | 51 of 64 |
| sentence, `</think>` (used here) | 0 of 56 | 1 of 64 |

This only shows how the reply starts (64 tokens at most), not whether the work is good. To repeat it, see `testes/compara_fecho.py`.

## Tests

```bat
python testes\testa_separador.py
python testes\testa_limite.py
python testes\testa_servidor.py
python testes\testa_sorteio.py GPU-uuid
python testes\testa_retomada.py GPU-uuid
```

The first two do not use the card. `testa_servidor.py` needs the server running, and the last two need it stopped.

## License

The code is under the [MIT license](LICENSE). The weights belong to NVIDIA and follow the [OpenMDW 1.1 license](https://openmdw.ai/license/1-1/).
