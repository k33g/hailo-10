# Conversion LLM HuggingFace → Hailo HEF pour Hailo-10H (AI HAT+ Raspberry Pi 5)

> Document d'architecture et plan d'implémentation
> Projet : `baby-whales-pod/hailo-10`
> Date : 2026-05-31
> Statut : Design document v1 — sources : 5 missions de recherche documentaires
> Auteur : Architecte (session `08b0d6b6-eab3-40c9-bab0-b74c8f91a27f`)

---

## TL;DR

- **Le Hailo-10H exécute aujourd'hui des LLM ≤2B paramètres en INT4 à 5–10 tok/s sur Raspberry Pi 5 via des HEF pré-compilés livrés par Hailo** (Qwen2/2.5/3, Llama-3.2, DeepSeek-R1, plus VLM Qwen-VL et Whisper).
- **La compilation `ONNX → HEF` pour un LLM custom n'est PAS publiquement supportée par le Dataflow Compiler (DFC v5.3.0)** — confirmé par la réponse officielle Hailo sur leur forum le 31 mai 2026 : *« For the time being, our Dataflow Compiler supports only non-GenAI models. »* ([thread](https://community.hailo.ai/t/hailo-10-ai-hat-2-converting-onnx-llms-to-hef-ollama-embedding-support/19368)).
- Un pipeline custom HF → HEF est donc **bloqué en aval** (étape `compile`) tant que Hailo n'ouvre pas le support GenAI dans DFC. Toutes les étapes amont (HF → ONNX → HAR parsed → HAR quantized) sont, elles, faisables avec les outils existants pour préparer le terrain.
- **Stratégie recommandée** : architecture en deux couches — (1) une couche d'inférence prête à l'emploi basée sur les HEF pré-compilés Hailo + Hailo-Ollama / HailoRT GenAI ; (2) un pipeline de conversion expérimental jusqu'à HAR (les 80 % d'étapes ouvertes), prêt à brancher l'étape `compile` dès que Hailo l'expose.
- **Pattern à imiter** : RKNN-LLM (Rockchip RK3588) — c'est le NPU SBC le plus proche du Hailo-10H ; il fournit un pipeline HF → format propriétaire avec split prefill/decode, KV-cache extern, quantization PTQ AWQ-like.

---

## Table des matières

1. [Contexte hardware : Hailo-10H sur AI HAT+ Raspberry Pi 5](#1-contexte-hardware)
2. [État de l'art : conversion LLM → NPU embarqué](#2-état-de-lart)
3. [Toolchain Hailo et capacités GenAI](#3-toolchain-hailo)
4. [Pipeline de conversion HF → ONNX → HAR → HEF](#4-pipeline-de-conversion)
5. [Modèles GenAI déjà fournis par Hailo](#5-modèles-hailo-pré-compilés)
6. [Limitations connues et contournements](#6-limitations-et-contournements)
7. [Prérequis : outils, licences, environnement](#7-prérequis)
8. [Plan d'implémentation](#8-plan-dimplémentation)
9. [Risques et décisions ouvertes (ADR-style)](#9-risques-et-décisions-ouvertes)
10. [Annexes : sources et artefacts de recherche](#10-annexes)

---

## 1. Contexte hardware

### 1.1 Plateforme

| Élément | Spécification |
|---|---|
| Carte | Raspberry Pi 5 (BCM2712, Arm Cortex-A76 4 cœurs @ 2.4 GHz, jusqu'à 16 GB LPDDR4X) |
| HAT | Raspberry Pi AI HAT+ 2 (variante 26 TOPS = Hailo-8L, variante **40 TOPS = Hailo-10H** — c'est notre cible) |
| Lien | PCIe Gen3 x1 entre le Pi 5 et le module Hailo |
| Accélérateur | Hailo-10H AI accelerator, **40 TOPS INT4** |

Documentation produit : <https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html>, <https://www.raspberrypi.com/products/ai-hat-plus-2/>

### 1.2 Spécificités du Hailo-10H par rapport au Hailo-8

Le Hailo-10H est explicitement positionné pour la **GenAI / LLM** alors que le Hailo-8 (et le 8L) sont restreints à la vision (détection, classification, segmentation). Les éléments différenciants observés :

- Précision **INT4 native** pour les poids (40 TOPS annoncés en INT4).
- Capacité DRAM embarquée plus importante (les HEF LLM publiés font 1.5 à 3 GB, ce qui implique un budget mémoire accessible directement par le NPU + via le bus PCIe vers la DRAM hôte).
- HailoRT expose une API **GenAI dédiée** (`hailort::genai::LLM`) absente sur Hailo-8.

Conséquence projet : **toute cette doc cible exclusivement Hailo-10H**. Le portage vers Hailo-8/8L n'est pas envisagé pour la GenAI.

### 1.3 Précisions et budget mémoire LLM

Schéma de quantification observé sur **tous les HEF LLM publics** Hailo : **A8W4** (activations INT8, poids INT4), variantes symétrique/asymétrique, granularité `channel-wise` ou `group-wise` (group_size ≈ 128). Pour les VLM, on voit aussi A8W8 (vision encoder) et A16W4 (Qwen3-VL).

Ordre de grandeur empirique d'un HEF LLM :

- 1 B params → ~1.6–1.8 GB HEF (Llama-3.2-1B, Qwen2.5-1.5B)
- 1.5 B params → ~2.4 GB (DeepSeek-R1-Distill-Qwen-1.5B)
- 2 B (VLM) → ~2.2 GB

KV-cache (contexte 2048, 24 heads, head_dim 64, INT8) ≈ **6 MB par séquence** — géré opaquement par HailoRT (host DRAM + SRAM NPU).

### 1.4 Performance mesurée par Hailo (single-stream, ctx=2048)

| Modèle | Quant. | TTFT (prefill) | Throughput decode |
|---|---|---|---|
| Llama-3.2-1B-Instruct | A8W4 | 0.35 s | **9.89 tok/s** |
| Qwen2-1.5B-Instruct | A8W4 ch-wise | 0.32 s | 8.06 tok/s |
| Qwen2.5-Coder-1.5B | A8W4 ch-wise | 0.32 s | 8.13 tok/s |
| Qwen2.5-1.5B-Instruct | A8W4 group-wise | 0.37 s | 7.35 tok/s |
| DeepSeek-R1-Distill-Qwen-1.5B | A8W4 group-wise | 0.73 s | 7.96 tok/s |
| Qwen3-1.7B-Instruct | A8W4 group-wise | 0.62 s | 4.78 tok/s |
| Qwen2-VL-2B-Instruct | A8W4 ch-wise | 1.02 s | 7.04 tok/s |

> Référence CPU-only Pi 5 : TTFT ≈ 2 s, throughput ~1 tok/s → le NPU apporte un **gain ~10×** sur la latence et le débit pour ces tailles de modèle.

---

## 2. État de l'art

### 2.1 Vue d'ensemble : sept écosystèmes comparés

| Écosystème | Cible | Format final | Quantization native | Prefill/Decode split | KV-cache extern | Input HF | Maturité |
|---|---|---|---|---|---|---|---|
| Qualcomm QNN / AI Hub | Snapdragon NPU | `.qnn` | INT8, INT4 custom | ✓ | ✓ (opt) | via ONNX | Production |
| Apple ANE / coremltools / MLX | Apple Neural Engine | Core ML `.mlmodel` | INT4 blockwise, FP16 | hybrid (CPU prefill) | ✓ | via export | Production |
| Intel OpenVINO GenAI | CPU/GPU Intel | OpenVINO IR | INT4 NNCF, INT8 | ✓ (opt) | ✓ | optimum-intel | Production |
| AMD XDNA / RyzenAI | Ryzen AI NPU | `.xef` | INT8, INT4 expérim. | ✓ | ✓ | Limité | Beta |
| **Rockchip RKNN-LLM** | **RK3588 NPU (SBC)** | `.rknn` | INT8, INT4 weight-only | ✓ | ✓ | ✓ | **Production** |
| llama.cpp / GGUF | CPU/GPU mobile | `.gguf` | Q4_0, Q4_1, IQ4_XS | ✗ (séquentiel) | inline | via convert | Production |
| MLC-LLM | Multi-backend (TVM) | TVM module | INT4, INT3, FP4 | ✓ | ✓ | ✓ | Production |

### 2.2 Pattern converge

Tous les pipelines matures convergent vers la même architecture :

1. **Export PyTorch → IR neutre** (ONNX en pratique, sauf Apple coremltools).
2. **Découpe en deux graphes** : *prefill* (full prompt, batch tokens) et *decode* (single token, KV-cache en entrée).
3. **KV-cache exposé en E/S explicite** du graphe (statique en shape, géré côté runtime).
4. **Quantization Post-Training (PTQ)** avec calibration sur 100–1000 samples textuels représentatifs.
5. **Weight-only INT4** pour les poids transformer (poids = 95 % du budget), activations INT8 ou FP16 selon HW.
6. **Op fusion** (LayerNorm + Linear, Bias + activation, MatMul + dequant).
7. **Shapes statiques** à la compilation : `batch=1`, `seq_len` fixé (typiquement 2048).

### 2.3 Techniques de quantization pertinentes

- **AWQ** (Activation-aware Weight Quantization) — INT4 weight-only, < 1 % perplexity loss, ~15 min de calibration. Adoptée par MLC-LLM, GGUF, OpenVINO. **C'est le candidat principal pour préparer un modèle avant Hailo.**
- **GPTQ** — précis mais ~2 h de calibration ; utilisé en référence académique.
- **SmoothQuant** — déplace la difficulté de quantization de l'activation vers le poids ; utile pour activations INT8.
- **SpinQuant / QuaRot** — rotations Hadamard pour outliers ; état de l'art récent, encore peu déployé.

Pour Hailo (cible A8W4) : **AWQ ou un schéma group-wise sym/asym similaire à RKNN-LLM** est l'approche de quantization la plus directement transférable. Hailo applique de toute façon sa propre passe de quantization sur le HAR, mais un modèle préalablement aligné AWQ-style en amont facilite la calibration.

### 2.4 Référence de premier ordre : RKNN-LLM

Rockchip RK3588 (10–20 TOPS INT8, NPU SBC sur cartes Orange Pi 5 / Radxa Rock 5) est techniquement le NPU **le plus proche** du Hailo-10H. Le projet [`rockchip-linux/rknn-llm`](https://github.com/rockchip-linux/rknn-llm) fournit un pipeline public HF → `.rknn` avec split prefill/decode, KV-cache extern, quantization PTQ. C'est la référence méthodologique principale à imiter — la majorité des choix d'architecture qu'on prendra côté Hailo seront analogues (cf. §4 et §8).

---

## 3. Toolchain Hailo

### 3.1 Composants

| Composant | Rôle | I/O |
|---|---|---|
| **Hailo Dataflow Compiler (DFC)** v5.3.0 | Parser + quantizer + compiler bas niveau | ONNX/TF → HAR (parsed/quantized) → HEF |
| **Hailo Model Zoo** (`hailomz`) | Wrapper CLI haut niveau, recettes YAML vision | nom de modèle → HEF |
| **Hailo Model Zoo GenAI** | Catalogue de HEF LLM/VLM pré-compilés (pas d'outil de compile public) | — |
| **HailoRT** v5.3.0 | Runtime d'inférence (C++/Python) ; expose une API `genai::LLM` pour prefill/decode + KV-cache | HEF → tokens |
| **Hailo-Ollama** | Serveur REST compatible Ollama au-dessus de HailoRT GenAI | HTTP → tokens |
| **TAPPAS** | Framework GStreamer (vision) — hors scope GenAI | — |

### 3.2 Format HAR (Hailo Archive)

Représentation intermédiaire propriétaire. Trois étapes pendant la conversion :

```
parsed.har        ← hailo parser onnx   (graphe full-precision)
quantized.har     ← hailo optimize       (poids INT4 / act. INT8 + calibration)
compiled → .hef   ← hailo compiler       (binaire device-specific, ici --hw-arch hailo10h)
```

### 3.3 Format HEF (Hailo Executable Format)

Binaire opaque exécuté par HailoRT sur le NPU. Pour la GenAI, **Hailo livre des HEF par paire** : `<model>_prefill.hef` + `<model>_decode.hef`, chacun avec ses shapes statiques fixés à la compile (batch=1, seq_len=2048, vocab fixe).

### 3.4 Capacité GenAI annoncée vs réelle (mai 2026)

> ⚠️ **Point critique à ne pas confondre.** Les sources Hailo marketing (blog, model zoo GenAI) suggèrent un workflow ouvert. La **réalité opérationnelle** documentée par Hailo eux-mêmes sur leur forum communautaire est :
>
> *« For the time being, our Dataflow Compiler supports only non-GenAI models. »*
> — réponse Hailo, mai 2026, [forum thread](https://community.hailo.ai/t/hailo-10-ai-hat-2-converting-onnx-llms-to-hef-ollama-embedding-support/19368)

Ce qui marche aujourd'hui :

- ✅ **Pipeline vision complet** ONNX → HEF via `hailomz` ou DFC direct.
- ✅ **Inférence LLM** sur n'importe lequel des HEF pré-compilés du Model Zoo GenAI (via HailoRT GenAI C++/Python ou Hailo-Ollama REST).
- ✅ **Étapes amont** d'un pipeline LLM custom : export HF → ONNX, parse ONNX → HAR. Faisables.

Ce qui ne marche **pas** publiquement (aujourd'hui) :

- ❌ Quantization et compilation HAR LLM → HEF en INT4 pour un modèle custom (Qwen2-7B custom, modèle fine-tuné maison, etc.).
- ❌ Endpoint `/api/embeddings` (Hailo-Ollama ne couvre que `/api/chat` et `/api/generate`).
- ❌ Modèles > 2 B paramètres (limite empirique mémoire/perf).

### 3.5 Licensing toolchain

| Élément | Licence | Accès |
|---|---|---|
| DFC | Propriétaire Hailo, gratuit | inscription **Hailo Developer Zone** requise (<https://hailo.ai/developer-zone/>) |
| HailoRT | Propriétaire, gratuit, binaire | Developer Zone + paquets Debian via dépôt Raspberry Pi |
| Hailo Model Zoo (vision) | **MIT** | GitHub public |
| Hailo Model Zoo GenAI | **MIT** repo / HEF sous licence du modèle HF d'origine | GitHub public |
| Hailo-Ollama | Inclus dans HailoRT GenAI | Developer Zone |
| HEF GenAI distribués | Licence du modèle HF source (Apache 2.0 pour Qwen ; Llama Community License pour Llama-3.2 ; MIT pour DeepSeek-R1) | À redistribuer avec les notices d'origine |

---

## 4. Pipeline de conversion

Pipeline cible **complet** (HF → HEF). Statut de chaque étape indiqué.

```
┌────────────────────────────────┐
│ HuggingFace model (PyTorch)    │  ex. Qwen/Qwen2-1.5B-Instruct
└──────────────┬─────────────────┘
               │  optimum-cli export onnx
               │  --task text-generation-with-past
               ▼
┌────────────────────────────────┐
│ ONNX (prefill + decode)        │  ✅ supporté
│ opset ≥ 14, KV-cache exposé    │
└──────────────┬─────────────────┘
               │  hailo parser onnx
               │  --input-shape ... (shapes statiques)
               ▼
┌────────────────────────────────┐
│ HAR parsed                     │  ✅ supporté ops standard
│                                │     (RMSNorm, MatMul, Softmax, RoPE)
└──────────────┬─────────────────┘
               │  hailo optimize
               │  + dataset calibration (300 samples wikitext)
               │  + alls config A8W4
               ▼
┌────────────────────────────────┐
│ HAR quantized (A8W4)           │  ⚠️ NON DOCUMENTÉ pour LLM
└──────────────┬─────────────────┘
               │  hailo compiler --hw-arch hailo10h
               ▼
┌────────────────────────────────┐
│ HEF (prefill.hef + decode.hef) │  ❌ NON SUPPORTÉ publiquement
└──────────────┬─────────────────┘
               │  HailoRT GenAI (C++/Python) ou Hailo-Ollama
               ▼
┌────────────────────────────────┐
│ Inférence sur Hailo-10H        │  ✅ supporté (sur HEF Hailo)
└────────────────────────────────┘
```

### 4.1 Étape 1 — HuggingFace → ONNX

**Outil recommandé :** `optimum-cli export onnx` avec la tâche `text-generation-with-past` (KV-cache exposé en E/S du graphe).

```bash
optimum-cli export onnx \
  --model Qwen/Qwen2-1.5B-Instruct \
  --task text-generation-with-past \
  --opset 14 \
  --device cpu \
  --dtype fp32 \
  --sequence_length 2048 \
  --batch_size 1 \
  --trust-remote-code \
  ./out/qwen2_1.5b_onnx/
```

**Variantes Llama-3.2 / Phi-3 / Mistral** : voir les exemples détaillés dans l'artifact de recherche #2 (`56b905c8-…`).

**Recommandations clefs :**

- `opset ≥ 14` ; **opset 17** préférable pour RoPE et GQA (Llama-3.2, Qwen-3).
- `use_cache=True` impératif → expose `past_key_values` / `present_key_values`.
- Désactiver Flash-Attention 2 (`use_flash_attention_2=False`) — kernel non standard, non parsable.
- Rester `fp32` côté export (Hailo gère la précision plus tard).
- `--no-dynamic-axes` (shapes statiques) si on vise directement le parse Hailo qui exige des shapes fixes.
- Produire **deux ONNX distincts** : un pour le prefill (input full sequence), un pour le decode (single token + past KV) — c'est le pattern observé chez Hailo et chez RKNN-LLM.

**Pièges connus** (pour Llama/Qwen/Phi/Mistral) : RoPE mal exporté en opset < 14, GQA en opset < 16, KV-cache reshape, bf16 sur CPU.

### 4.2 Étape 2 — ONNX → HAR (parsing)

```bash
hailo parser onnx \
  --onnx-model ./out/qwen2_1.5b_onnx/decoder_model_merged.onnx \
  --output ./out/qwen2_1.5b_decode.har \
  --input-shape "input_ids,1,1" \
  --input-shape "attention_mask,1,2048" \
  --input-shape "past_key_values,1,24,2048,64"
```

Le parsing exige des **shapes statiques**. Les dimensions correspondent à : `batch=1`, `num_heads`, `cache_len`, `head_dim`. Une dimension `0` peut être utilisée pour exprimer "len dynamique de KV-cache" si supportée par la version du DFC.

**Vérif des ops** avant parsing (utile pour anticiper les rejets) :

```bash
python3 - <<'PY'
import onnx, collections
m = onnx.load("decoder_model_merged.onnx")
c = collections.Counter(n.op_type for n in m.graph.node)
for op, n in c.most_common(): print(f"{n:5d}  {op}")
PY
```

Ops généralement compatibles : `MatMul`, `Gemm`, `Softmax`, `LayerNorm`, `RMSNorm`, `Mul`, `Add`, `Reshape`, `Transpose`, `Gather`, `RotaryEmbedding` (opset 14+). Ops problématiques : `Trilu` dynamique, custom ops Flash-Attention, slicing dynamique.

### 4.3 Étape 3 — HAR quantize (PTQ A8W4)

```bash
hailo optimize \
  --har        ./out/qwen2_1.5b_decode.har \
  --output     ./out/qwen2_1.5b_decode_q.har \
  --calibration-data ./calibration/wikitext_300.npz \
  --model-script ./alls/qwen2_1.5b_a8w4.alls
```

**Dataset de calibration** : 300–500 séquences `wikitext` (ou corpus métier), tokenisées avec le tokenizer du modèle, format `.npz`. Script type :

```python
import numpy as np, datasets
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-1.5B-Instruct")
ds  = datasets.load_dataset("wikitext", "wikitext-2-raw-v1", split="train").shuffle(seed=0).select(range(300))
ids = np.stack([
    tok(s["text"], padding="max_length", truncation=True,
        max_length=2048, return_tensors="np").input_ids[0]
    for s in ds if s["text"].strip()
])
np.savez("calibration/wikitext_300.npz", input_ids=ids)
```

**Config quantization (.alls)** — schéma cible A8W4 group-wise (analogue à ce que Hailo applique sur ses propres HEF) :

```
quantization_method = symmetric
weights_bits        = 4
weights_granularity = group   # group_size = 128
activations_bits    = 8
activations_method  = kl_divergence
skip_layers         = ["embedding", "lm_head_bias", "*LayerNorm*", "*RMSNorm*"]
```

> ⚠️ Cette étape est **plausible** pour des modèles vision mais **non documentée publiquement pour les LLM**. Elle pourrait échouer sur l'analyse de plages d'activation (attention scores, softmax). Plan B : appliquer un pré-traitement AWQ INT4 côté HF avant export ONNX, puis ne demander à Hailo qu'une quantization activations.

### 4.4 Étape 4 — HAR → HEF (compile)

```bash
hailo compiler \
  --har       ./out/qwen2_1.5b_decode_q.har \
  --output    ./out/qwen2_1.5b_decode.hef \
  --hw-arch   hailo10h \
  --performance
```

> ❌ **Bloqué publiquement** (mai 2026). Hailo réserve cette étape à son équipe interne pour les modèles LLM. Le projet doit donc, pour cette étape :
>
> 1. Documenter l'invocation prévue et la garder en dry-run.
> 2. Maintenir une veille (forum, releases) sur l'arrivée d'un `--genai` ou d'une `genai` recipe dans `hailomz`.
> 3. Solliciter Hailo via le Developer Zone pour un programme early-access (cf. §8 plan d'implémentation).

### 4.5 Étape 5 — Inférence sur device

Deux options :

- **Hailo-Ollama** (le plus simple) : serveur REST sur port 8000, endpoints `/api/chat`, `/api/generate`. Compatible client Ollama / LangChain / Open WebUI.
- **HailoRT GenAI C++** (`hailort::genai::LLM`) : contrôle fin du prefill, decode, sampling (top-p, temperature), gestion du KV-cache opaque. Voir l'extrait pseudocode dans l'artifact `bc558c42-…` §4.

---

## 5. Modèles Hailo pré-compilés

Catalogue `hailo_model_zoo_genai` v5.3.0 (avril 2026). Tous proviennent de HuggingFace, tous en A8W4, tous Hailo-10H exclusivement.

### 5.1 LLM texte

| Modèle | Architecture | Params | HEF | Context | TTFT | TPS |
|---|---|---|---|---|---|---|
| Llama-3.2-1B-Instruct | Llama | 1 B | 1.79 GB | 2048 | 0.35 s | 9.89 |
| Qwen2-1.5B-Instruct | Qwen2 | 1.5 B | 1.56 GB | 2048 | 0.32 s | 8.06 |
| Qwen2-1.5B-Instruct-Function-Calling-v1 | Qwen2 | 1.5 B | 2.99 GB | 2048 | 0.40 s | 6.69 |
| Qwen2.5-1.5B-Instruct | Qwen2.5 | 1.5 B | 1.64 GB | 2048 | 0.37 s | 7.35 |
| Qwen2.5-Coder-1.5B-Instruct | Qwen2.5 | 1.5 B | 1.64 GB | 2048 | 0.32 s | 8.13 |
| Qwen3-1.7B-Instruct | Qwen3 | 1.7 B | 1.79 GB | 2048 | 0.62 s | 4.78 |
| DeepSeek-R1-Distill-Qwen-1.5B | Qwen | 1.5 B | 2.37 GB | 2048 | 0.73 s | 7.96 |

### 5.2 Vision-Language (VLM)

| Modèle | Vision in | Quant. | TTFT | TPS |
|---|---|---|---|---|
| Qwen2-VL-2B-Instruct | 336×336 | A8W4 ch-wise | 1.02 s | 7.04 |
| Qwen3-VL-2B-Instruct | dyn. | A16W4 group-wise | 1.47 s | 4.74 |

Vision encoders fournis séparément (HEF A8W8, 2.8–4.6 FPS), à enchaîner avec le décodeur LLM.

### 5.3 Audio (Whisper)

| Modèle | Params | HEF | Throughput |
|---|---|---|---|
| Whisper-Tiny | 39 M | 78 MB | 48.14 samples/s |
| Whisper-Base | 74 M | 155 MB | 25.32 samples/s |
| Whisper-Small | 244 M | 388 MB | 10.61 samples/s |

### 5.4 Implications

- Le catalogue couvre déjà des cas d'usage assistant texte, code assist, function-calling, VLM léger et STT.
- Les recettes de conversion (DFC scripts, YAML, alls files) ne sont **pas publiées** — la conversion reste un **black box Hailo-interne**.
- **Conséquence stratégie produit** : tant que le DFC n'ouvre pas, **viser les modèles déjà publiés** est la voie pragmatique pour livrer une valeur immédiate.

---

## 6. Limitations et contournements

| # | Limitation | Origine | Contournement |
|---|---|---|---|
| L1 | DFC ne compile pas les LLM custom (ONNX→HEF) | Hailo (forum officiel) | (a) Utiliser HEF pré-compilés. (b) Veille v5.4+. (c) Solliciter early-access Hailo. |
| L2 | Pas d'`/api/embeddings` dans Hailo-Ollama | Hailo-Ollama 5.3 | (a) Embeddings côté CPU (sentence-transformers). (b) HEF vision encoder texte si disponible. |
| L3 | Context length figé à 2048 tokens | HEF pré-compilés | (a) RAG pour mémoire externe. (b) Chunked prompt avec résumé pivot. |
| L4 | Pas de LoRA / adapters runtime | HailoRT GenAI | Fusionner les LoRA dans les poids de base **avant** export, puis recompiler (suppose L1 résolu). |
| L5 | Pas de batched / multi-tenant inference | Hailo-Ollama (1 inflight + 1 queued) | Sérialiser côté reverse proxy ; dimensionner pour mono-utilisateur. |
| L6 | Pas de Flash-Attention, pas de sparse attention | DFC / HW | Forcer attention dense standard à l'export HF. |
| L7 | Pas de modèles > 2 B (en pratique) | Mémoire NPU | Stick à ≤ 2 B params. |
| L8 | RoPE peut nécessiter un fallback CPU selon la version DFC | Op coverage | Tester ; si KO, exporter RoPE pré-calculé en table. |
| L9 | Quantization PTQ Hailo non documentée pour LLM | DFC | Préparer en amont un modèle AWQ INT4 stable (réduit le risque de divergence à la calibration). |
| L10 | Pas de speculative decoding / Medusa / early exit | HailoRT GenAI | Hors scope court terme. |
| L11 | DFC propriétaire (login Developer Zone requis) | Hailo licensing | Procédure documentée dans le repo ; pas de blocage technique mais friction onboarding. |

---

## 7. Prérequis

### 7.1 Compte et licences

- Compte **Hailo Developer Zone** (<https://hailo.ai/developer-zone/>) → accès DFC, HailoRT GenAI, doc User Guide.
- Compte **HuggingFace** avec acceptation des EULA pour Llama-3.2 (Meta Community License) et autres modèles à accès gated.

### 7.2 Stack logicielle (hôte de conversion)

- Ubuntu 22.04 LTS x86_64 (cible officielle DFC). Docker recommandé pour reproductibilité.
- Python 3.10–3.11
- `torch` 2.2+, `transformers` 4.40+, `optimum[onnx]` 1.20+, `onnx` 1.16+, `onnxruntime` 1.18+
- Hailo Dataflow Compiler v5.3.0 (`.whl` + dépendances natives, via Developer Zone)
- Hailo Model Zoo (`pip install -e .` depuis <https://github.com/hailo-ai/hailo_model_zoo>)
- Hailo Model Zoo GenAI (clone <https://github.com/hailo-ai/hailo_model_zoo_genai>)

### 7.3 Stack logicielle (Raspberry Pi 5 + AI HAT+ 2 Hailo-10H)

- Raspberry Pi OS 64-bit (Bookworm) à jour
- Paquets Hailo via dépôt Raspberry Pi : `sudo apt install hailo-all`
- HailoRT ≥ 5.3.0 (inclut le runtime GenAI et Hailo-Ollama)
- Vérification device : `hailortcli fw-control identify`

### 7.4 Données

- Corpus de calibration : 300–1000 séquences `wikitext-2-raw-v1` (ou corpus métier) tokenisées avec le tokenizer cible, format `.npz`.
- Dataset d'évaluation qualité : un sous-ensemble standard (HELM, MMLU lite, HumanEval pour Coder) pour mesurer la perte de qualité après quantization.

---

## 8. Plan d'implémentation

> Approche en deux voies parallèles. Voie A livre immédiatement de la valeur (inférence opérationnelle sur HEF pré-compilés). Voie B prépare le pipeline custom pour le jour où Hailo ouvrira le DFC GenAI.

### Voie A — Couche d'inférence prête à l'emploi (court terme, 2–4 semaines)

| Phase | Objectif | Livrables |
|---|---|---|
| **A1. Bring-up matériel** | Installer Pi 5 + AI HAT+ 2 (Hailo-10H), valider détection `hailortcli`. | Doc d'install, script `scripts/setup-pi.sh`. |
| **A2. Inventaire HEF** | Télécharger 2–3 HEF du Model Zoo GenAI (Qwen2-1.5B, Llama-3.2-1B). Mesurer TTFT / TPS réels vs annoncés. | Rapport bench, table `models.yaml`. |
| **A3. Wrapper Python** | API Python homogène (`generate`, `chat`, `embeddings_fallback_cpu`) au-dessus de Hailo-Ollama et HailoRT GenAI. | Module `hailo_llm/` + tests. |
| **A4. Démo end-to-end** | Démo `chat` CLI + petit front (Open WebUI) qui parlent à Hailo-Ollama. | `examples/chat_cli.py`, docker compose. |
| **A5. Observabilité** | Métriques : TTFT, TPS, temp NPU, occupation PCIe, RAM hôte. | Exporter Prometheus ; tableau Grafana. |

### Voie B — Pipeline de conversion expérimental (moyen terme, 6–10 semaines)

Pipeline 80 % opérationnel **jusqu'à HAR quantized**, dernière étape (HEF) en dry-run prêt à activer.

| Phase | Objectif | Livrables |
|---|---|---|
| **B1. Spike HF → ONNX** | Reproduire l'export `optimum-cli` pour Qwen2-1.5B en deux ONNX (prefill, decode) avec KV-cache statique. Vérifier shapes et ops. | `pipeline/01_export_onnx.py`, ADR-001 (opset, dtype, KV layout). |
| **B2. Audit ops** | Script qui dump les `op_type` et compare à une liste blanche Hailo (à constituer empiriquement). Identifier les ops à réécrire. | `pipeline/02_audit_ops.py`, rapport HTML. |
| **B3. Parse → HAR** | Invocation `hailo parser onnx` avec input-shapes statiques. Itérer sur les erreurs d'ops jusqu'à un HAR parsed valide. | `pipeline/03_parse.sh`, journal d'incidents. |
| **B4. Calibration dataset** | Générateur de `.npz` à partir de wikitext + un corpus métier. Paramétrable taille (100/300/1000). | `pipeline/04_calibrate.py`. |
| **B5. Optimize → HAR quantized** | Tester `hailo optimize` avec `.alls` A8W4. Capturer les erreurs si l'opération n'aboutit pas pour LLM. | `pipeline/05_optimize.sh`, ADR-002 (schéma quantization). |
| **B6. Compile → HEF (dry-run)** | Wrapper qui exécute `hailo compiler --hw-arch hailo10h` ; si erreur "GenAI not supported", journaliser et générer un *expected failure report*. | `pipeline/06_compile.sh`, doc d'attente. |
| **B7. Plan B AWQ amont** | Implémenter une pré-quantization AWQ INT4 côté HF (via `autoawq`) avant l'étape B1, et re-tenter B5/B6 sur le modèle pré-quantifié pour évaluer l'impact. | ADR-003 (AWQ vs quant Hailo). |
| **B8. Veille + early-access** | Ouvrir un thread sur le forum Hailo, contacter le support Developer Zone pour rejoindre un éventuel programme early-access GenAI compile. | Tracker GitHub, état mensuel. |

### Voie C — Fonctionnalités produit (parallèle, dépendantes de A et B)

- **C1. RAG** : embeddings côté CPU (`sentence-transformers/all-MiniLM-L6-v2`) + vector store (sqlite-vec ou Chroma léger) — contourne L2.
- **C2. Voice-to-Action** : Whisper-Tiny HEF en entrée → LLM HEF → handlers Home Assistant / MQTT.
- **C3. Function calling** : exploiter Qwen2-1.5B-Function-Calling-v1 pour exposer des tools.

### 8.1 Découpage en issues GitHub (suggestion)

```
EPIC-1  Voie A — Inference layer ready-to-use
  └─ A1..A5 (5 issues)
EPIC-2  Voie B — Custom HF→HEF conversion pipeline (experimental)
  └─ B1..B8 (8 issues)
EPIC-3  Voie C — Product features (RAG / Voice / Tools)
  └─ C1..C3 (3 issues)
```

Total : ~16 issues + 3 epics. Priorité initiale **EPIC-1 (Voie A)** pour livrer un PoC observable en 2–4 semaines.

### 8.2 Critères de succès

- **MVP (fin Voie A)** : sur Pi 5 + Hailo-10H, le CLI `chat` répond à un prompt de 50 tokens en ≤ 1.5 s TTFT et ≥ 7 tok/s en streaming, avec instrumentation.
- **Phase 2 (Voie B, milestone partiel)** : un Qwen2-1.5B passe les étapes B1→B5 et **bloque proprement** à B6 avec un rapport d'erreur reproductible (preuve que le pipeline amont est prêt).
- **Phase 3** : à l'ouverture du DFC GenAI par Hailo, le seul changement requis est dans `pipeline/06_compile.sh`. Un HEF custom est produit en moins d'une semaine.

---

## 9. Risques et décisions ouvertes

### 9.1 Risques

| # | Risque | Probabilité | Impact | Mitigation |
|---|---|---|---|---|
| R1 | DFC GenAI jamais ouvert publiquement | Moyenne | Élevé | Voie A reste pertinente seule ; envisager RKNN-LLM (RK3588) comme plan C HW. |
| R2 | Quantization PTQ Hailo trop lossy pour modèles custom | Moyenne | Moyen | Pré-quantif AWQ amont (B7) ; benchmark qualité MMLU/HELM. |
| R3 | Performance réelle < specs Hailo (thermique Pi 5, throttling) | Faible-Moyenne | Moyen | Boîtier ventilé ; mesures A5. |
| R4 | License Meta restrictive sur redistribution Llama-3.2 HEF | Confirmé | Faible | Documenter ; ne pas redistribuer le HEF dans le repo, fournir un script de download. |
| R5 | Drift entre versions DFC / HailoRT / HEF pré-compilés | Élevée | Moyen | Pinner les versions ; CI qui rejoue le bench A2 à chaque bump. |

### 9.2 Décisions ouvertes (à trancher avec implementer + reviewer)

- **D1** : Langage du wrapper API (Python only vs Python+C++). Recommandation : **Python d'abord**, descendre en C++ si on a besoin de gestion KV-cache fine non exposée par Hailo-Ollama.
- **D2** : Hailo-Ollama vs HailoRT GenAI direct comme primitive principale. Recommandation : **Hailo-Ollama** pour démarrer (interopérabilité Ollama/LangChain), garder HailoRT GenAI en option pour les cas avancés.
- **D3** : Premier modèle cible. Recommandation : **Qwen2.5-1.5B-Instruct** (équilibre qualité / TPS / taille).
- **D4** : Faut-il maintenir Voie B si Hailo ne bouge pas en 6 mois ? Revue à chaque release Hailo.

---

## 10. Annexes

### 10.1 Artifacts de recherche source

| Mission | Sujet | Artifact ID |
|---|---|---|
| #1 | Toolchain Hailo & capacités LLM | `753494de-952c-4a0f-a312-1b1691488e3c` |
| #2 | Chaîne HF → ONNX → HAR → HEF | `56b905c8-96d9-47bc-ba5e-4e32610416ee` |
| #3 | LLM/VLM/Audio Hailo pré-compilés | `29d37656-3d00-4083-9db2-e0597303b6e5` |
| #5 | Pipelines open-source comparables (RKNN, OpenVINO, ANE, QNN, MLC, llama.cpp) | `e98d0542-8727-4d5e-b00c-13c8dd2d87db` |
| (complément) | Hailo GenAI / autoregressive — contraintes & KV-cache | `bc558c42-0513-4fe8-a84c-4de2a8901303` |
| (complément) | HailoRT API GenAI | `5120254c-9583-4bfe-a912-292157eb2cac` |
| (complément) | Architecture transformer & LLM background | `5a9c59e3-fdd6-452d-8ef9-5263927877f1` |
| (complément) | Format GGUF (référence quantization) | `6aeb6cfb-514c-4322-9518-4947355b202f` |

> Note : la recherche dédiée aux contraintes hardware Hailo-10H (mission #4) n'a pas livré d'artifact distinct ; ses points sont couverts par l'artifact complémentaire `bc558c42-…` (§6 Constraints) et par les sections §1 et §3 de ce document.

### 10.2 Liens externes clefs

- AI HAT+ 2 produit : <https://www.raspberrypi.com/products/ai-hat-plus-2/>
- AI HAT+ doc : <https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html>
- Hailo Developer Zone (login requis) : <https://hailo.ai/developer-zone/>
- Hailo Apps : <https://github.com/hailo-ai/hailo-apps>
- Hailo Model Zoo GenAI : <https://github.com/hailo-ai/hailo_model_zoo_genai>
- Hailo Model Zoo (vision) : <https://github.com/hailo-ai/hailo_model_zoo>
- Forum thread "Converting ONNX LLMs to HEF" : <https://community.hailo.ai/t/hailo-10-ai-hat-2-converting-onnx-llms-to-hef-ollama-embedding-support/19368>
- Rockchip RKNN-LLM (référence méthodologique) : <https://github.com/rockchip-linux/rknn-llm>
- Optimum ONNX export docs : <https://huggingface.co/docs/optimum-onnx/en/onnx/usage_guides/export_a_model>
- AWQ (paper / code) : <https://github.com/mit-han-lab/llm-awq>

### 10.3 Glossaire

- **HEF** — Hailo Executable Format. Binaire device-specific exécuté par HailoRT sur le NPU.
- **HAR** — Hailo Archive. Représentation intermédiaire du DFC (parsed / quantized / compiled).
- **DFC** — Hailo Dataflow Compiler.
- **TTFT** — Time To First Token (latence de prefill).
- **TPS** — Tokens Per Second (débit de decode).
- **A8W4** — Activations 8-bit, Weights 4-bit (schéma de quantization).
- **GQA / MQA / MHA** — Grouped / Multi / Multi-Head Query Attention.
- **PTQ / AWQ / GPTQ** — Post-Training Quantization / variantes.
- **KV-cache** — Cache des K/V de l'attention dans la génération autoregressive.

---

*Fin du document. Version 1.0 — sera révisée à chaque release majeure de la toolchain Hailo (prochaine attendue v5.4).*
