# Formato de pesos `casc1` (motor Catarata, modelo Cascade 3)

Uma pasta `pesos/<nome>/` com arquivos safetensors escritos por nós. K = colunas = entrada; N = linhas = saída (igual ao `weight` do HF, `[saida, entrada]`).

## Matriz quantizada: `<nome>.q` + `<nome>.s`
- Um peso vale `codigo * escala`. Uma escala por grupo de 64 pesos seguidos na linha (dimensão K). Todo K é múltiplo de 64.
- `.s`: F16 `[N, K/64]`. A escala PODE ser negativa (o motor só multiplica); nunca zero, inf ou nan. Grupo todo zero: escala 1, códigos 0.
- 4 bits: código inteiro de -8 a 7, guardado como `codigo+8` (0..15). `.q`: U8 `[N, K/2]`. Cada 16 pesos ocupam 8 bytes; dentro deles, para t = 0..15:
  `byte = (t>>3)*4 + (t&3)`; metade alta do byte se `t&4`, senão a baixa. (byte0: t0 baixa, t4 alta; byte3: t3, t7; byte4: t8, t12; byte7: t11, t15.)
- 8 bits: código de -127 a 127, `.q`: I8 `[N, K]`, em ordem.
- Conferência da conta: a escala é gravada em F16; o erro deve ser medido com a escala JÁ arredondada para F16.

## Arquivos
`especialistas-LL.safetensors` (LL = camada com 2 dígitos, só camadas E), sempre 4 bits, 128 especialistas empilhados em ordem:
- `eu.q` U8 [128,1856,1344], `eu.s` F16 [128,1856,42] (up_proj); `ed.q` U8 [128,2688,928], `ed.s` F16 [128,2688,29] (down_proj)

`denso-<variante>.safetensors`, prefixo `LL.`:
- todas: `norm` F32 [2688]
- M (Mamba): `in` [10304,2688] e `out` [2688,4096] (8 bits); `cw` F32 [6144,4] (conv1d.weight), `cb` F32 [6144] (conv1d.bias), `dtb` F32 [64], `alog` F32 [64], `D` F32 [64], `gn` F32 [4096] (mixer.norm)
- E: `rt` F16 [128,2688] (gate.weight), `bias` F32 [128] (e_score_correction_bias), `su` [3712,2688] e `sd` [2688,3712] (especialista comum)
- \* (atenção): `qkv` [4608,2688] = q_proj (4096 linhas), k_proj (256), v_proj (256) empilhados nessa ordem; `o` [2688,4096]
- globais, sem prefixo: `emb` BF16 [131072,2688] (igual ao original), `fn` F32 [2688] (norm_f), `head` [131072,2688] (8 bits)

Variantes: `misto` = `su`,`sd`,`qkv`,`o` em 4 bits; `oito` = os mesmos em 8 bits.
Metadados do safetensors: `formato=casc1`, `origem=<repo>@<revisao>`, `variante`, `metodo`.

## Importância (opcional)
`importancia.safetensors`: por matriz, F32 com a média de x² de cada coluna de entrada: `LL.in`,`LL.out`,`LL.su`,`LL.sd`,`LL.qkv`,`LL.o`,`head` `[K]`; `LL.eu` `[128,2688]`, `LL.ed` `[128,1856]`. É gerada pelo motor lendo textos reais com o modelo original. Com ela, o erro minimizado é `soma(imp[j] * (w-q*s)^2)`.
