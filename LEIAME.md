# Catarata

Um motor de inferência pequeno, em CUDA, para um modelo em uma placa: o [NVIDIA Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) em uma RTX 3090 de 24 GB.

- Escrito do zero em CUDA C++, e a única biblioteca é a própria CUDA. Sem código do ggml ou do llama.cpp.
- Mamba-2, mistura de especialistas e atenção, com o modelo inteiro na VRAM.
- 1 milhão de tokens de contexto.
- Servidor compatível com a API da OpenAI: resposta ao vivo, raciocínio, ferramentas, sorteio na placa e memória de conversas.
- Formato próprio de pesos em 4/8 bits, com o quantizador que o gera a partir dos arquivos BF16 da NVIDIA.

## Medido

Uma RTX 3090 (PCIe 4.0 x4), Windows 11, CUDA 12.8, variante `oito`.

| | |
|---|---|
| Escrita, sem rascunho especulativo | 220 a 231 tok/s |
| Leitura, 42 mil tokens | cerca de 3.250 tok/s |
| Leitura, 100 mil tokens | cerca de 2.170 tok/s |
| VRAM com 1M de contexto reservado | 21,4 GB |
| Conversa mais longa até agora | 113 mil tokens |

Contra os pesos BF16 originais, em 11.234 tokens que não entraram na calibração: divergência KL 0,022, mesma primeira escolha em 94,3% das vezes, perda 1,414 contra 1,412.

## Limites

- Testado só em uma RTX 3090 no Windows. Ainda não compila no Linux.
- Precisa de uma placa de 24 GB. Os especialistas não vão para a CPU.
- Um pedido por vez; os outros esperam na fila.
- Só texto.
- O modelo pode pensar por muito tempo. O servidor encerra o raciocínio em 8.192 tokens e faz o modelo responder. Mude com `--raciocinio N` ou, em cada pedido, com `reasoning_budget_tokens` (`0` = sem limite). O modelo ainda erra no que escreve.

Como compilar, gerar os pesos, rodar e testar: veja o [README](README.md). O formato dos pesos está em [docs/FORMATO.md](docs/FORMATO.md).

Também dá para converter uma versão de 4 bits que já exista no formato W4A16 do vLLM (19 GB para baixar, em vez de 63), com `quantiza\converte.py`. Fica um pouco menos fiel ao original: KL 0,096 em vez de 0,022. GGUF não serve.

O código está sob a [licença MIT](LICENSE). Os pesos são da NVIDIA e seguem a licença [OpenMDW 1.1](https://openmdw.ai/license/1-1/).
