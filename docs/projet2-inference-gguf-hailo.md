# Architecture d'un moteur d'inférence LLM from-scratch pour Hailo-10H (GGUF)

**Cible matérielle :** Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H, 40 TOPS INT4)
**Cible logicielle :** moteur d'inférence LLM (Llama / Qwen / Mistral) en C++ et/ou Python, sans dépendance à llama.cpp, vLLM, TensorRT, etc. Format de poids : **GGUF v3**.
**Runtime bas niveau :** **HailoRT ≥ 5.3.0** (API publique uniquement).
**Document version :** 1.0 — 31 mai 2026
**Auteur :** architect (projet `baby-whales-pod/hailo-10`)

---

## 0. TL;DR

1. Le NPU Hailo-10H est un accélérateur **statique** : il exécute un graphe pré-compilé (HEF) à shapes figées, optimisé pour les MatMul/Conv/élément-wise quantifiés (INT4/INT8). Il **n'exécute pas de contrôle de flux** et ne **dispatch pas de noyau dynamique**.
2. Faire tourner un LLM dessus revient à découper le Transformer en **deux graphes statiques** (`prefill` et `decode`), chacun en plusieurs **buckets** de longueur de séquence, et à orchestrer la boucle autoregressive depuis l'hôte (CPU Pi 5) via **HailoRT**.
3. Aujourd'hui (mai 2026), le **Dataflow Compiler (DFC) de Hailo ne compile pas encore d'ONNX LLM custom** : seuls les HEF officiels de `hailo_model_zoo_genai` sont utilisables tels quels (Llama-3.2-1B, Qwen2-1.5B, Qwen2.5-1.5B, DeepSeek-R1-Distill-Qwen-1.5B…). Notre moteur doit donc être conçu pour **deux modes** :
   - **Mode A — HEF officiel** : on consomme un HEF Hailo + le tokenizer HF associé. C'est le mode déployable immédiatement. Le GGUF n'intervient que pour le **tokenizer** et la **vérification de référence**.
   - **Mode B — HEF custom** : pipeline d'export ONNX → HAR → quantification → HEF que nous documentons pour le jour où le DFC supportera les LLM, ou pour bypasser avec un compilateur communautaire. Le GGUF sert ici de source canonique des poids/quantifications de référence.
4. Le GGUF est donc la **source de vérité** pour : tokenizer (vocab + merges), métadonnées d'architecture (n_layers, n_heads, d_model, rope_theta…), poids quantifiés de référence pour la calibration et la validation numérique du graphe Hailo.
5. La **KV-cache** est exposée par HailoRT GenAI comme un état opaque géré côté runtime (hôte + SRAM NPU). Notre moteur l'enveloppe derrière une interface `Session` propre.
6. La structure cible du dépôt comporte 7 modules : `gguf_loader`, `tokenizer`, `hailo_runtime`, `model_config`, `inference_engine`, `sampler`, `server`. Détails au §6.

---

## 1. Contexte & contraintes matérielles

### 1.1 Hailo-10H sur AI HAT+ 2

| Caractéristique | Valeur |
|---|---|
| Perf. crête | 40 TOPS INT4 / 20 TOPS INT8 |
| Mémoire on-chip | SRAM (taille non publiée, ~quelques MB) |
| Connexion au Pi 5 | PCIe Gen 3 via M.2 (HAT+ 2) |
| Runtime | HailoRT 5.3.0+ (driver kernel + lib user-space) |
| Format exécutable | **HEF** (Hailo Executable Format) — graphe compilé statique |
| Compilateur | **Hailo Dataflow Compiler (DFC)** — ONNX → HAR → HEF, **closed-source** |
| Précisions natives | INT4 (poids), INT8 (activations), pas de FP16/FP32 sur tensor cores |

### 1.2 Conséquences fortes pour un LLM

1. **Shapes statiques obligatoires** : pas de `seq_len` variable dans un HEF. Solution = **bucketisation** (§4).
2. **Pas de softmax FP arbitraire performant** : le softmax row-wise des scores d'attention reste fragile en INT8. Solution = soit fused dans le graphe avec une mise à l'échelle dynamique calibrée, soit délégué CPU (acceptable pour S=1 en decode).
3. **Embeddings (`token_embd.weight`) trop grands pour le NPU** : V×D ≈ 32 000 × 4096 = 256 MB en INT4 → on les laisse **côté CPU** (`embedding lookup` = gather).
4. **Sampling (softmax sur V, top-k, top-p, pénalité de répétition) reste sur CPU.** Pas de gain à le mettre sur NPU et nécessite du contrôle de flux.
5. **KV-cache** : trop volumineuse pour rester intégralement on-chip ; doit être passée en entrée/sortie de chaque appel de decode, stockée en DRAM hôte et transférée par DMA. C'est précisément ce que fait le runtime GenAI de Hailo.

### 1.3 Ce que Hailo supporte officiellement (mai 2026)

D'après `hailo_model_zoo_genai` v5.3.0 :

| Modèle | Params | Quantif. | Ctx | TTFT | TPS |
|---|---|---|---|---|---|
| Llama-3.2-1B-Instruct | 1 B | A8W4 group-wise | 2048 | 0.35 s | 9.89 tok/s |
| Qwen2-1.5B-Instruct | 1.5 B | A8W4 channel-wise | 2048 | 0.32 s | 8.06 tok/s |
| Qwen2.5-1.5B-Instruct | 1.5 B | A8W4 group-wise | 2048 | 0.37 s | 7.35 tok/s |
| Qwen2.5-Coder-1.5B | 1.5 B | A8W4 channel-wise | 2048 | 0.32 s | 8.13 tok/s |
| DeepSeek-R1-Distill-Qwen-1.5B | 1.5 B | A8W4 group-wise | 2048 | 0.73 s | 7.96 tok/s |
| Qwen3-1.7B-Instruct | 1.7 B | A8W4 group-wise | 2048 | 0.62 s | 4.78 tok/s |

> **A8W4** = activations 8 bits, poids 4 bits, quantification symétrique.

**Modèles NON supportés aujourd'hui** : tout >2 B paramètres, tout contexte >2048, tout modèle non publié par Hailo (le DFC n'accepte pas encore d'ONNX LLM custom — voir §10).

---

## 2. Architecture technique globale

### 2.1 Vue d'ensemble

```
                ┌───────────────────────────────────────────────────┐
                │                Application / CLI / Serveur HTTP    │
                └────────────────────────┬──────────────────────────┘
                                         │ generate(prompt, params)
                ┌────────────────────────▼──────────────────────────┐
                │  inference_engine.Session                          │
                │  - prefill(input_ids) → logits, kv_state           │
                │  - decode_step(token, kv_state) → logits, kv_state │
                └─────┬──────────────────┬─────────────────────┬────┘
                      │                  │                     │
                      ▼                  ▼                     ▼
              ┌──────────────┐  ┌────────────────┐    ┌──────────────┐
              │  tokenizer   │  │ hailo_runtime  │    │   sampler    │
              │  (CPU)       │  │ (NPU)          │    │   (CPU)      │
              │  BPE/SPM     │  │ HEF prefill +  │    │  T/top-k/top-p│
              │  ← GGUF      │  │ HEF decode     │    │  + repetition │
              └──────┬───────┘  └──────┬─────────┘    └──────┬───────┘
                     │                 │                     │
                     ▼                 ▼                     ▼
              ┌──────────────┐  ┌────────────────┐    ┌──────────────┐
              │ gguf_loader  │  │ HailoRT C++ /  │    │  RNG + état  │
              │ (parser,     │  │ pyhailort      │    │              │
              │ dequant)     │  │                │    │              │
              └──────┬───────┘  └──────┬─────────┘    └──────────────┘
                     │                 │
                     ▼                 ▼
              ┌──────────────┐  ┌────────────────┐
              │  fichier     │  │  driver hailo  │
              │  *.gguf      │  │  + .hef        │
              └──────────────┘  └────────────────┘
```

### 2.2 Découpage prefill / decode

Le Transformer décodeur Llama-style fait deux choses très différentes :

| Phase | Entrée | Sortie | Caractéristique |
|---|---|---|---|
| **Prefill** | `input_ids[1:S]` (prompt complet) | `logits[1, S, V]` + `kv_cache[2, L, S, Hk, Dh]` | Compute-bound, parallélisable sur la dimension S |
| **Decode** | `input_id[1, 1]` (dernier token) + `kv_cache[2, L, ≤Smax, Hk, Dh]` | `logits[1, 1, V]` + `kv_cache` mise à jour | Memory-bound, séquentielle, latence critique |

Chaque phase = **un graphe statique distinct** = **un HEF distinct**. C'est exactement la conception du `LLM` C++ de `hailort::genai`.

### 2.3 Flux de données

```
   ┌────────┐    tokenize     ┌──────────────┐  ids[1..S]   ┌────────────────┐
   │ prompt │ ───────────────►│  tokenizer   │─────────────►│  Prefill HEF   │
   └────────┘                 └──────────────┘              │ (bucket k)     │
                                                            └────┬───────────┘
                                                                 │ logits[S-1,:]
                                                                 │ kv_state
                                                                 ▼
                                                         ┌─────────────────┐
                                                         │ sampler (CPU)   │
                                                         └────┬────────────┘
                                                              │ next_token
                                                              ▼
                                            ┌──────────────────────────────┐
                                            │       Decode HEF             │◄──┐
                                            │ in: next_token, kv_state     │   │
                                            │ out: logits, kv_state'       │   │
                                            └────┬─────────────────────────┘   │
                                                 │                              │
                                                 ▼                              │
                                            ┌─────────────┐                     │
                                            │  sampler    │── next_token ───────┘
                                            └─────────────┘
                                                 │
                                                 ▼ (EOS ou max_new_tokens)
                                            ┌─────────────┐
                                            │ detokenize  │
                                            └─────────────┘
```

---

## 3. APIs HailoRT utilisées

### 3.1 Hiérarchie d'objets HailoRT (v5.3.0)

```
VDevice          ─── connexion logique au Hailo-10H
  └── HEF        ─── modèle compilé chargé en mémoire (.hef)
        └── ConfiguredInferModel / ConfiguredNetworkGroup
              ├── InputStream  / OutputStream     (vstream API – classique)
              └── AsyncInferJob                   (Async Infer API – nouvelle)
```

### 3.2 Choix d'API : **Async Infer + vstream hybride**

| API | Pour quoi | Pourquoi |
|---|---|---|
| `InferVStreams` (classique) | **prefill** | Buffer plus gros, throughput-oriented ; on tolère ~300–700 ms |
| `ConfiguredInferModel` + `AsyncInferJob` | **decode** | Latence minimale, on overlap CPU sampling et NPU step suivant |

### 3.3 Cycle de vie typique (C++)

```cpp
#include <hailo/hailort.hpp>
#include <hailo/infer_model.hpp>

using namespace hailort;

// 1. Device
auto vdevice = VDevice::create_shared().expect("VDevice");

// 2. Prefill : vstreams API
auto hef_prefill = Hef::create("model_prefill_512.hef").expect("hef");
auto ng_prefill  = vdevice->configure(hef_prefill, {}).expect("cfg")[0];
auto in_vstreams_p  = ng_prefill->create_input_vstreams(...);
auto out_vstreams_p = ng_prefill->create_output_vstreams(...);

// 3. Decode : Async Infer API (recommandé pour token-by-token)
auto infer_model = vdevice->create_infer_model("model_decode.hef").expect("im");
infer_model->input("input_ids")->set_format_type(HAILO_FORMAT_TYPE_UINT32);
// ... configure I/O ...
auto configured_model = infer_model->configure().expect("cim");
auto bindings = configured_model.create_bindings().expect("b");

bindings.input("input_ids")->set_buffer(MemoryView(token_buf));
bindings.output("logits")->set_buffer(MemoryView(logits_buf));
// KV cache : un binding par tenseur d'état
bindings.input ("kv_k_0")->set_buffer(MemoryView(k_buf_layer0));
bindings.output("kv_k_0_new")->set_buffer(MemoryView(k_buf_layer0));   // in-place
// ... idem pour tous les layers ...

auto job = configured_model.run_async(bindings).expect("job");
job.wait(std::chrono::milliseconds(200));
```

### 3.4 Mode service multi-process (HailoRT Service)

Pour un serveur HTTP long-running (Ollama-like), on active `HAILORT_SERVICE` :
- Un seul process tient le `VDevice`.
- Les clients (workers HTTP) communiquent via IPC local.
- Évite la re-config du HEF à chaque requête (le HEF reste résident sur le NPU).

### 3.5 Quantification au niveau buffer

```cpp
// Pour chaque vstream input/output :
hailo_vstream_info_t info;
ng->get_input_vstream_infos()[i].quant_info;  // scale, zero_point
// HailoRT peut dé-quantifier automatiquement les outputs (set_output_format_type)
```

> **Règle** : pour les **logits**, on demande la sortie en **FP32 dequantifiée** (HailoRT fait la dequant). Pour la **KV-cache**, on **garde INT8** (économise 4× la bande passante DMA).

### 3.6 KV-cache via state tensors (Hailo GenAI)

L'API `hailort::genai::LLM` (header `<hailo/genai/llm/llm.hpp>`) encapsule cette mécanique :

```cpp
auto llm = LLM::create(vdevice, "model.hef").expect("LLM");
auto prefill_out = llm.prefill(input_ids).expect("prefill");
for (int i = 0; i < N; i++) {
    auto out = llm.generate_token(prev_token, prefill_out.kv_cache).expect("step");
    // kv_cache muté in-place
    next = sample(out.logits);
}
```

Si on souhaite **ne PAS dépendre** de `hailort::genai` (au-delà du runtime de base), il faut explicitement modéliser la KV-cache comme **entrées/sorties** du HEF (paire `kv_k_layer_i` / `kv_k_layer_i_new`) et les router en in-place via les bindings (cf. §3.3).

**Décision d'architecture** : **on s'appuie sur `hailort::genai::LLM`** dès que disponible (Mode A) ; en Mode B (custom HEF) on prévoit un fallback explicite via bindings de state tensors. Ce choix est isolé derrière l'interface `hailo_runtime::Session`.

---

## 4. Bucketisation des longueurs de séquence

### 4.1 Problème

Le NPU exige des shapes statiques. Un prompt fait entre 1 et 2048 tokens, un decode fait toujours 1.

### 4.2 Stratégie

| Phase | Buckets compilés | Sélection runtime |
|---|---|---|
| Prefill | 64, 128, 256, 512, 1024, 2048 | premier bucket ≥ `len(prompt)` |
| Decode  | 1 (seul) | toujours |

Coût : N HEF prefill à charger / configurer. Sur Hailo-10H avec ~50 MB par HEF, on tient 6 buckets dans le filesystem du Pi sans problème. La configuration peut être différée (lazy load au premier usage de chaque bucket).

### 4.3 Masquage causal + padding

Padding à droite avec un `pad_token_id` ; l'attention mask transmise au HEF est :

```
mask[s] = 1 si s < real_len else 0
score += (1 - mask) * (-1e4)   // appliqué AVANT softmax dans le graphe
```

Le `-1e4` (et non `-inf`) car en INT8/INT16 quantifié on évite l'underflow.

### 4.4 RoPE positions

Les tables `cos`/`sin` sont **précalculées pour la longueur max du bucket** et stockées comme tenseurs constants dans le HEF. Le runtime fournit un index ou un masque indiquant les positions valides.

---

## 5. Format GGUF & loader

### 5.1 Rôle du GGUF dans notre architecture

| Composant GGUF | Utilisation runtime | Utilisation offline |
|---|---|---|
| `tokenizer.ggml.tokens` + `.scores` + `.merges` | **Oui** (reconstruction du tokenizer côté CPU) | — |
| `general.architecture`, `llama.*` (n_layers, head_count…) | **Oui** (sanity check vs HEF metadata) | Config compilation |
| Tenseurs poids (Q4_K_M…) | **Non** en Mode A (les poids sont déjà dans le HEF) | **Oui** en Mode B : source pour calibration & comparaison numérique |

### 5.2 Format binaire (rappel)

```
[Header]
  magic       : u32  ('GGUF' = 0x46554747)
  version     : u32  (= 3)
  tensor_cnt  : u64
  meta_cnt    : u64
[Metadata KV * meta_cnt]
  key         : string  (u64 len + utf8 bytes)
  type        : u32     (enum)
  value       : ...     (selon type)
[Tensor info * tensor_cnt]
  name        : string
  n_dims      : u32
  dims[]      : u64
  ggml_type   : u32
  offset      : u64     (relatif au début du data block)
[Padding zéros jusqu'à general.alignment (default 32)]
[Tensor data]
  Données brutes (blocs Q4_0, Q4_K, F16…)
```

### 5.3 Module `gguf_loader`

API publique :

```python
class GGUFFile:
    metadata: dict[str, Any]                 # toutes les KV
    tensors:  dict[str, TensorInfo]          # nom → info
    def get_tensor(name: str) -> np.ndarray  # dequant à la volée si besoin

class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: GGMLType
    offset: int
    nbytes: int
```

Parsing en deux passes : (1) header + métadonnées, (2) tensor index. Le **data block** est mmap pour éviter toute copie.

### 5.4 Dequantification minimale

Pour `Q4_0` (32 valeurs / bloc, 18 octets) :

```python
def dequant_q4_0(buf: bytes) -> np.ndarray:
    n_blocks = len(buf) // 18
    out = np.empty(n_blocks * 32, dtype=np.float32)
    for b in range(n_blocks):
        block = buf[b*18:(b+1)*18]
        scale = struct.unpack('<f', block[0:4])[0]
        zp    = np.frombuffer(block[4:6], dtype=np.float16)[0]
        nibs  = block[6:22]
        for i in range(32):
            n = (nibs[i // 2] >> (4 * (i % 2))) & 0x0F
            out[b*32 + i] = scale * (n - 8) + zp
    return out
```

Pour `Q4_K_M`, `Q6_K`, `Q8_0` : implémenter en C++ vectorisé (NEON sur ARM64) — voir `research-gguf-format.md` §6 pour les layouts byte-level.

### 5.5 Tokenizer depuis GGUF

```python
class GGUFTokenizer:
    def __init__(self, meta: dict):
        model = meta['tokenizer.ggml.model']      # 'llama' | 'gpt2' | ...
        self.tokens = meta['tokenizer.ggml.tokens']           # list[str]
        self.scores = meta.get('tokenizer.ggml.scores', None) # list[float]
        self.types  = meta.get('tokenizer.ggml.token_type', None)
        self.merges = meta.get('tokenizer.ggml.merges', None)  # list[str] pour BPE
        self.bos    = meta['tokenizer.ggml.bos_token_id']
        self.eos    = meta['tokenizer.ggml.eos_token_id']
        if model == 'llama':
            self._build_spm()
        elif model == 'gpt2':
            self._build_bpe()
        else:
            raise NotImplementedError(model)
```

> Recommandation : pour la fiabilité, **également supporter un `tokenizer.json` HuggingFace** en option ; la bibliothèque `tokenizers` (Rust, bindings Py/C++) couvre tous les cas (BPE, SPM, Unigram) et est ~10× plus rapide qu'une implé maison Python pure.

---

## 6. Structure du code

### 6.1 Arborescence cible

```
hailo-10/
├── src/
│   ├── gguf_loader/                # Parsing GGUF v3 + dequant
│   │   ├── reader.py / reader.cpp
│   │   ├── dequant_q4_0.{cpp,h}
│   │   ├── dequant_q4_k.{cpp,h}
│   │   └── dequant_q6_k.{cpp,h}
│   ├── tokenizer/                  # BPE / SPM depuis GGUF ou HF tokenizer.json
│   │   ├── llama_spm.cpp
│   │   ├── gpt2_bpe.cpp
│   │   └── hf_json_loader.cpp      # bridge optionnel HF
│   ├── model_config/               # Mapping arch → contrats HEF
│   │   ├── llama.py / llama.hpp
│   │   ├── qwen2.py / qwen2.hpp
│   │   └── registry.py
│   ├── hailo_runtime/              # Couche d'abstraction HailoRT
│   │   ├── device.{cpp,hpp}        # VDevice singleton + lazy HEF cache
│   │   ├── hef_pool.{cpp,hpp}      # un HEF par bucket prefill + 1 decode
│   │   ├── session.{cpp,hpp}       # interface stable (cf. §6.2)
│   │   └── kv_cache.{cpp,hpp}      # buffers DMA-friendly
│   ├── inference_engine/           # Orchestration prefill + decode
│   │   ├── engine.{cpp,hpp}
│   │   ├── bucketing.{cpp,hpp}
│   │   └── attention_mask.{cpp,hpp}
│   ├── sampler/                    # Échantillonnage CPU
│   │   ├── greedy.cpp
│   │   ├── nucleus.cpp             # top-p
│   │   ├── topk.cpp
│   │   └── repetition_penalty.cpp
│   ├── server/                     # API HTTP optionnelle (OpenAI/Ollama-like)
│   │   ├── http_server.cpp
│   │   ├── routes.cpp
│   │   └── streaming.cpp           # SSE
│   └── main.cpp                    # CLI
├── tools/
│   ├── compile_llm/                # Mode B : ONNX export + DFC wrapper
│   │   ├── export_to_onnx.py
│   │   ├── calibrate.py
│   │   └── compile_hef.py
│   ├── verify/
│   │   ├── gguf_vs_hef_numerical.py # Validation prefill numérique vs llama.cpp
│   │   └── perplexity.py
│   └── bench/
│       └── bench.cpp
├── tests/
│   ├── unit/
│   └── integration/
├── docs/
│   ├── ARCHITECTURE.md             # ce document
│   ├── ADR-001-hailort-genai-vs-raw.md
│   ├── ADR-002-bucketing-strategy.md
│   └── PLAN.md
├── CMakeLists.txt
├── pyproject.toml
└── README.md
```

### 6.2 Interface stable `Session` (contrat central)

```cpp
namespace hailo10::engine {

struct GenerationParams {
    int   max_new_tokens = 256;
    float temperature    = 0.7f;
    float top_p          = 0.95f;
    int   top_k          = 40;
    float repetition_penalty = 1.1f;
    uint64_t seed        = 0;
    std::vector<int32_t> stop_tokens = {};
};

class Session {
public:
    virtual ~Session() = default;

    // Bloque jusqu'au logits du dernier token du prompt
    virtual void prefill(const std::vector<int32_t>& input_ids) = 0;

    // Génère le prochain token (appelé en boucle par le caller, ou via generate())
    virtual int32_t decode_step() = 0;

    // Helpers haut-niveau
    virtual std::vector<int32_t> generate(
        const std::vector<int32_t>& input_ids,
        const GenerationParams& p,
        std::function<void(int32_t)> on_token = nullptr) = 0;

    // Reset complet de la KV-cache (nouvelle conversation)
    virtual void reset() = 0;

    // Statistiques
    virtual size_t current_position() const = 0;
    virtual size_t max_context()      const = 0;
};

}  // namespace
```

Deux implémentations :
- `GenaiSession`   — backend `hailort::genai::LLM` (Mode A, jour 1).
- `RawHefSession`  — backend bindings HailoRT directs avec state tensors explicites (Mode B, custom HEF).

---

## 7. Modules en détail

### 7.1 `gguf_loader`
- **Responsabilité** : parser un `.gguf`, exposer métadonnées + index tenseur, mmap zéro-copie du data block, dequant des tenseurs critiques (poids LM head et embeddings si on les passe au CPU).
- **Tests clés** : round-trip parse → re-serialize d'un GGUF de référence (TinyLlama 1.1B Q4_0).
- **Performance** : parsing < 500 ms sur Pi 5 ; dequant streaming.

### 7.2 `tokenizer`
- **Responsabilité** : encode str → `vector<int32_t>`, decode inverse, gestion des tokens spéciaux (BOS, EOS, chat templates Llama-3 / Qwen).
- **Stratégie** : SentencePiece BPE pour Llama, byte-level BPE pour Qwen. Pré-tokenisation regex selon arch.
- **Tests** : 100 prompts variés comparés à `transformers.AutoTokenizer`.
- **Performance** : non critique (< 1 ms / prompt).

### 7.3 `model_config`
- **Responsabilité** : pont entre GGUF metadata et noms de tenseurs attendus par le HEF.
- Contient un `registry` qui mappe `(general.architecture, params) → ModelDescriptor`.
- `ModelDescriptor` énumère : noms exacts des inputs/outputs HEF prefill + decode, layout KV-cache, dtypes attendus, table des buckets compilés.

### 7.4 `hailo_runtime`

#### Module `device`
```cpp
class Device {
public:
    static Device& instance();        // singleton
    std::shared_ptr<VDevice> vdevice();
    // ...
};
```
Le `VDevice` est créé une fois, partagé entre prefill et decode. Critique pour le mode service.

#### Module `hef_pool`
Gère le **cache des HEF configurés** : 6 prefill + 1 decode. Lazy-loading au premier usage, eviction LRU si jamais on dépasse la mémoire NPU disponible.

#### Module `session`
Implémentation du contrat §6.2. Orchestre :
1. Sélection du bucket prefill (`pick_bucket(len)`).
2. Préparation buffers d'entrée (padding, attention mask).
3. Appel HailoRT (vstreams pour prefill, AsyncInferJob pour decode).
4. Conservation de la `kv_cache` opaque entre tokens.

#### Module `kv_cache`
Pour le Mode B uniquement. Allocation aligned 64B pour DMA. Layout `[n_layers, 2, n_kv_heads, S_max, head_dim]` en INT8.

### 7.5 `inference_engine`
- Couche au-dessus de `Session` qui implémente la boucle prefill + decode + sampling + stop.
- Gère `attention_mask`, conversion buckets, hooks de streaming.

### 7.6 `sampler`
- 100 % CPU, opère sur `float* logits` de taille `V` (typiquement 32 K à 152 K).
- Pipeline : repetition_penalty → temperature → top_k → top_p → categorical sampling (RNG xoshiro256**).
- ~50 µs sur Pi 5 pour V=32 K, négligeable face au decode step (~100 ms).

### 7.7 `server`
- HTTP/1.1 minimaliste (httplib ou drogon) ; endpoints :
  - `POST /v1/chat/completions` (OpenAI-compatible)
  - `POST /api/generate` (Ollama-compatible)
- Streaming SSE pour `on_token`.
- Backed par une **queue mono-consommateur** (le NPU est mono-inference).

---

## 8. Plan d'implémentation par phases

### Phase 0 — Bootstrap (jalon : "Hello NPU")
**Durée estimée :** 1 semaine
- [ ] Installer HailoRT 5.3+ sur le Pi 5, valider via `hailortcli scan` et un exemple de classification vision (HEF de Hailo Model Zoo).
- [ ] Squelette CMake + pyproject, CI lint/format.
- [ ] Wrapper minimal `hailo_runtime::Device` qui crée un `VDevice` et exécute un HEF jouet.
**Sortie :** binaire `hello_npu` qui charge un HEF de yolov8 et fait 1 inférence.

### Phase 1 — Mode A : un LLM officiel qui répond (jalon : "Hello LLM")
**Durée estimée :** 2 semaines
- [ ] Télécharger les HEF Qwen2-1.5B-Instruct (prefill + decode) depuis `hailo_model_zoo_genai`.
- [ ] Implémenter `tokenizer` (BPE Qwen2) à partir du `tokenizer.json` HF.
- [ ] Implémenter `GenaiSession` au-dessus de `hailort::genai::LLM`.
- [ ] Sampler greedy + temperature/top-k/top-p.
- [ ] CLI : `hailo10-cli "prompt" --max-tokens 100`.
**Sortie :** génération de texte fonctionnelle, ~8 tok/s, vs reference Hailo-Ollama.

### Phase 2 — Loader GGUF + tokenizer GGUF (jalon : "GGUF self-contained")
**Durée estimée :** 1.5 semaines
- [ ] `gguf_loader::reader` complet (header, métadonnées, tensor index, mmap data).
- [ ] Dequant Q4_0 et Q4_K_M (les plus courants) en C++ vectorisé NEON.
- [ ] Tokenizer Llama (SentencePiece) **reconstruit depuis le GGUF seul**.
- [ ] Tests numériques : comparer un forward de l'embedding lookup vs `llama.cpp`.
**Sortie :** on peut tokenizer et inspecter un `.gguf` sans HuggingFace.

### Phase 3 — Outillage de compilation Mode B (jalon : "Mon premier HEF custom")
**Durée estimée :** 3–6 semaines (dépend de l'avancement DFC GenAI de Hailo)
- [ ] Script `tools/compile_llm/export_to_onnx.py` : exporte un modèle HF en deux ONNX (prefill bucketé + decode), KV-cache modélisée explicitement en I/O.
- [ ] Calibration set : 300 prompts de WikiText + tokens des chat templates.
- [ ] Wrapper `compile_hef.py` autour du `hailo_model_optimization` + `hailo_compiler` (subject to DFC GenAI release).
- [ ] Validation numérique : prefill `gguf → llama.cpp logits` vs `gguf → notre engine + HEF` (cosine similarity > 0.98).
**Sortie :** un HEF custom (ex. TinyLlama-1.1B) compilé maison.

> **NB** : si le DFC ne supporte toujours pas la compilation LLM custom à ce stade, on documente la procédure théorique et on continue d'utiliser les HEF officiels. C'est un risque calendaire identifié (§10.1).

### Phase 4 — Mode B runtime (jalon : "RawHefSession")
**Durée estimée :** 2 semaines
- [ ] `RawHefSession` qui pilote directement les state tensors via bindings HailoRT bas niveau.
- [ ] `kv_cache` module avec buffers DMA-aligned.
- [ ] Tests : on doit retrouver les mêmes logits que `GenaiSession` sur les HEF officiels.

### Phase 5 — Serveur HTTP & multi-client (jalon : "Production-ready")
**Durée estimée :** 1.5 semaines
- [ ] Server httplib + SSE streaming.
- [ ] HailoRT Service mode activé.
- [ ] Endpoints `/v1/chat/completions` et `/api/generate`.
- [ ] Métriques Prometheus (TTFT, TPS, tokens générés).

### Phase 6 — Performance & polish (continu)
- [ ] Profiling : nsys/perf trace d'un decode step ; identifier idle GPU.
- [ ] Overlap CPU sampling ↔ NPU decode via `AsyncInferJob`.
- [ ] Quantif. plus agressive du KV-cache (INT4 group-wise) si DFC le permet.

---

## 9. Défis techniques & solutions

| # | Défi | Solution retenue |
|---|---|---|
| 1 | DFC ne compile pas encore LLM custom | **Mode A par défaut** (HEF officiel) ; outillage Mode B prêt mais activé seulement quand DFC le supportera ; Code organisé pour basculer sans refactor. |
| 2 | Shapes statiques NPU vs longueur de prompt variable | **Bucketisation** prefill (6 tailles) + decode = 1. Sélection du bucket en O(1). |
| 3 | KV-cache trop grande pour rester on-chip | Stockée en DRAM hôte, transférée par DMA à chaque step. En INT8 : ~6 MB pour Qwen2-1.5B / ctx 2048. |
| 4 | Embedding table V×D trop volumineuse pour NPU | Gather effectué côté CPU **avant** le HEF prefill ; ce qui entre dans le HEF est `embeddings[input_ids]`, pas les ids bruts. |
| 5 | Softmax row-wise en INT8 instable | Calibration stricte + fused dans le HEF avec FP16 intermédiaire si le DFC le permet ; sinon décomposition `exp → sum → div` avec normalisation pré-max. |
| 6 | Sampling sur V=152K (Qwen3) coûte cher CPU | Implémentation top-k partielle (heap) avant top-p ; ~150 µs sur Pi 5. |
| 7 | Hailo GenAI API n'est pas (encore) en Python | On consomme la lib C++ et on expose un binding pybind11 dans `python/hailo10/_native.so`. |
| 8 | Pas de batching multi-utilisateurs | Acceptable v1 (serveur mono-utilisateur). Queue FIFO côté server ; documenté comme limitation connue. |
| 9 | Variabilité de tokenization entre GGUF et HF | Conformité testée par golden file : 200 phrases, encode → comparaison ID-par-ID avec `transformers`. |
| 10 | Pas de Float16 hardware sur Hailo-10H | Conversion FP16↔INT par HailoRT à la frontière du HEF ; les logits sortent dequantifiés (FP32) directement. |
| 11 | Long-tail latency des AsyncInferJob | Timeout configuré à 3× la médiane mesurée ; fallback retry + log. |
| 12 | Cohérence des HEF prefill ↔ decode | Les deux doivent partager exactement la même quantif. & le même layout KV ; check au boot via comparaison des `quant_info` exposés par HailoRT. |

---

## 10. Risques calendaires et alternatives

### 10.1 Risque principal : maturité du DFC pour LLM
Tant que Hailo n'a pas publié son flow de compilation GenAI, le **Mode B** est bloqué. Mitigation :
- Mode A reste pleinement fonctionnel pour les modèles officiels.
- Notre `compile_llm/` est prêt côté ONNX-export ; on attendra seulement la fin DFC.
- Veille active sur les release notes HailoRT (changelog mensuel) + issues `hailo-ai/hailort`.

### 10.2 Risque secondaire : binding Python `hailort::genai`
Hailo a annoncé un binding Python sans date. Plan :
- Notre wrapper pybind11 maison (~300 lignes) suffit en attendant.

### 10.3 Alternative explorée (et écartée) : porter llama.cpp
Refusée : non couvert par le périmètre "from scratch", et incompatible avec le flux HEF statique. Mention pour traçabilité.

---

## 11. Exemples de code pour les parties critiques

### 11.1 Parser GGUF minimal (Python)

```python
import struct, mmap, os
from dataclasses import dataclass
from enum import IntEnum

GGUF_MAGIC = 0x46554747

class GGMLType(IntEnum):
    F32 = 0; F16 = 1; Q4_0 = 2; Q4_1 = 3
    Q5_0 = 6; Q5_1 = 7; Q8_0 = 8; Q2_K = 10
    Q4_K = 12; Q6_K = 14; BF16 = 30

class MetaType(IntEnum):
    U8=0; I8=1; U16=2; I16=3; U32=4; I32=5
    F32=6; BOOL=7; STRING=8; ARRAY=9
    U64=10; I64=11; F64=12

@dataclass
class TensorInfo:
    name: str
    shape: tuple
    ggml_type: GGMLType
    offset: int

class GGUFFile:
    def __init__(self, path: str):
        self.path = path
        self._fd  = open(path, 'rb')
        self._mm  = mmap.mmap(self._fd.fileno(), 0, prot=mmap.PROT_READ)
        self._p   = 0
        self._parse()

    def _u32(self):
        v = struct.unpack_from('<I', self._mm, self._p)[0]; self._p += 4; return v
    def _u64(self):
        v = struct.unpack_from('<Q', self._mm, self._p)[0]; self._p += 8; return v
    def _f32(self):
        v = struct.unpack_from('<f', self._mm, self._p)[0]; self._p += 4; return v
    def _str(self):
        n = self._u64()
        s = self._mm[self._p:self._p+n].decode('utf-8'); self._p += n; return s

    def _read_value(self, t: int):
        if t == MetaType.STRING: return self._str()
        if t == MetaType.U32:    return self._u32()
        if t == MetaType.U64:    return self._u64()
        if t == MetaType.F32:    return self._f32()
        if t == MetaType.BOOL:   v = self._mm[self._p]; self._p += 1; return bool(v)
        if t == MetaType.ARRAY:
            sub_t = self._u32()
            n     = self._u64()
            return [self._read_value(sub_t) for _ in range(n)]
        raise NotImplementedError(f"meta type {t}")

    def _parse(self):
        assert self._u32() == GGUF_MAGIC, "Not a GGUF file"
        self.version = self._u32()
        n_tensors = self._u64()
        n_meta    = self._u64()
        self.metadata = {}
        for _ in range(n_meta):
            k = self._str(); t = self._u32()
            self.metadata[k] = self._read_value(t)

        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            n_dim = self._u32()
            dims = tuple(self._u64() for _ in range(n_dim))
            dtype = GGMLType(self._u32())
            offset = self._u64()
            self.tensors[name] = TensorInfo(name, dims, dtype, offset)

        align = self.metadata.get('general.alignment', 32)
        pad   = (-self._p) % align
        self._p += pad
        self.data_start = self._p

    def raw_bytes(self, name: str) -> memoryview:
        ti = self.tensors[name]
        # taille = produit des dims * bytes_per_elem(type)
        # (simplifié : retourne la mview à partir de l'offset)
        return memoryview(self._mm)[self.data_start + ti.offset:]
```

### 11.2 Session GenAI (C++)

```cpp
#include <hailo/genai/llm/llm.hpp>
#include <hailo/hailort.hpp>
#include "session.hpp"

namespace hailo10::engine {

class GenaiSession final : public Session {
public:
    GenaiSession(const std::string& prefill_hef,
                 const std::string& decode_hef,
                 size_t max_context)
        : max_context_(max_context)
    {
        vdevice_ = hailort::VDevice::create_shared().expect("VDevice");
        llm_     = hailort::genai::LLM::create(
                     vdevice_, prefill_hef, decode_hef).expect("LLM::create");
    }

    void prefill(const std::vector<int32_t>& ids) override {
        prefill_out_ = llm_->prefill(ids).expect("prefill");
        position_    = ids.size();
        last_token_  = ids.back();
    }

    int32_t decode_step() override {
        auto out = llm_->generate_token(
                     last_token_, prefill_out_->kv_cache).expect("decode");
        last_logits_ = std::move(out.logits);   // float32[V]
        // sampler est appelé par l'inference_engine de plus haut niveau
        return -1;  // logits exposés via accessor
    }

    const float* last_logits() const { return last_logits_.data(); }

    void reset() override {
        position_   = 0;
        last_token_ = -1;
        prefill_out_.reset();
    }

    size_t current_position() const override { return position_; }
    size_t max_context()      const override { return max_context_; }

private:
    std::shared_ptr<hailort::VDevice>            vdevice_;
    std::shared_ptr<hailort::genai::LLM>         llm_;
    std::optional<hailort::genai::PrefillOutput> prefill_out_;
    std::vector<float>                           last_logits_;
    int32_t                                      last_token_  = -1;
    size_t                                       position_    = 0;
    size_t                                       max_context_;
};

}  // namespace
```

### 11.3 Sampler (C++)

```cpp
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

namespace hailo10::sampler {

struct Params {
    float temperature = 0.7f;
    int   top_k       = 40;
    float top_p       = 0.95f;
    float repetition_penalty = 1.1f;
};

int32_t sample(std::vector<float>& logits,
               const std::vector<int32_t>& history,
               const Params& p,
               std::mt19937_64& rng)
{
    const size_t V = logits.size();

    // 1. Repetition penalty
    if (p.repetition_penalty != 1.0f) {
        for (int32_t t : history) {
            float& l = logits[t];
            l = (l > 0) ? l / p.repetition_penalty : l * p.repetition_penalty;
        }
    }

    // 2. Temperature
    if (p.temperature != 1.0f && p.temperature > 0.0f) {
        for (auto& l : logits) l /= p.temperature;
    }

    // 3. Top-K (partial sort)
    std::vector<int> idx(V); std::iota(idx.begin(), idx.end(), 0);
    int k = std::min<int>(p.top_k, (int)V);
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
        [&](int a, int b){ return logits[a] > logits[b]; });
    idx.resize(k);
    std::sort(idx.begin(), idx.end(),
        [&](int a, int b){ return logits[a] > logits[b]; });

    // 4. Softmax + Top-P
    float max_l = logits[idx[0]];
    std::vector<float> probs(k);
    float sum = 0;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(logits[idx[i]] - max_l);
        sum += probs[i];
    }
    for (auto& q : probs) q /= sum;

    float cum = 0;
    int cutoff = k;
    for (int i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= p.top_p) { cutoff = i + 1; break; }
    }

    // 5. Re-normaliser et tirer
    float s = 0; for (int i = 0; i < cutoff; ++i) s += probs[i];
    float r = std::uniform_real_distribution<float>(0.f, s)(rng);
    float acc = 0;
    for (int i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (acc >= r) return idx[i];
    }
    return idx[cutoff - 1];
}

}  // namespace
```

### 11.4 Boucle haut niveau `inference_engine::generate`

```cpp
std::vector<int32_t> Engine::generate(
    const std::string& prompt,
    const GenerationParams& gp,
    std::function<void(int32_t)> on_token)
{
    auto ids = tokenizer_.encode(prompt);
    session_->prefill(ids);

    // logits du dernier token réel du prompt
    auto* logits = session_->last_logits();
    std::vector<float> buf(logits, logits + vocab_size_);

    std::vector<int32_t> generated = ids;
    std::mt19937_64 rng(gp.seed ? gp.seed : std::random_device{}());

    for (int s = 0; s < gp.max_new_tokens; ++s) {
        int32_t next = sampler::sample(buf, generated,
            {gp.temperature, gp.top_k, gp.top_p, gp.repetition_penalty}, rng);

        generated.push_back(next);
        if (on_token) on_token(next);
        if (std::find(gp.stop_tokens.begin(), gp.stop_tokens.end(), next)
                != gp.stop_tokens.end()) break;

        session_->decode_step();  // met à jour last_logits_ et kv_cache
        const float* l = session_->last_logits();
        std::copy(l, l + vocab_size_, buf.begin());
    }
    return generated;
}
```

### 11.5 Bucketing (C++)

```cpp
class BucketPool {
public:
    BucketPool(std::shared_ptr<hailort::VDevice> vdev,
               const std::string& dir,
               const std::vector<size_t>& buckets)
        : vdev_(std::move(vdev)), dir_(dir), buckets_(buckets) {
        std::sort(buckets_.begin(), buckets_.end());
    }

    size_t pick(size_t real_len) const {
        for (auto b : buckets_) if (b >= real_len) return b;
        return buckets_.back();
    }

    hailort::ConfiguredNetworkGroup& get(size_t bucket) {
        auto it = cache_.find(bucket);
        if (it != cache_.end()) return *it->second;
        auto hef = hailort::Hef::create(
            dir_ + "/prefill_" + std::to_string(bucket) + ".hef").expect("hef");
        auto ng = vdev_->configure(hef, {}).expect("cfg")[0];
        cache_[bucket] = ng;
        return *ng;
    }
private:
    std::shared_ptr<hailort::VDevice> vdev_;
    std::string dir_;
    std::vector<size_t> buckets_;
    std::map<size_t, std::shared_ptr<hailort::ConfiguredNetworkGroup>> cache_;
};
```

---

## 12. Tests & validation

| Niveau | Quoi | Comment |
|---|---|---|
| Unit | `gguf_loader` parse correct | Golden file de TinyLlama 1.1B Q4_0 |
| Unit | Dequant Q4_0 / Q4_K | Comparaison bit-exacte vs `llama.cpp` `quantize` |
| Unit | Tokenizer | 200 phrases vs `transformers` |
| Unit | Sampler | Greedy reproductible, top-p distributions vs scipy |
| Integration | Prefill numérique | cosine(logits_hailo, logits_llama_cpp) > 0.98 sur 50 prompts |
| Integration | Génération end-to-end | Réponses sémantiquement équivalentes à Hailo-Ollama sur 30 prompts |
| Perf | TTFT, TPS | Bench sur Qwen2-1.5B, viser ≥ 7 tok/s decode |
| Soak | 1 h de requêtes continues | Pas de memory leak, pas de degradation TPS > 10 % |

---

## 13. Décisions d'architecture clés (résumé)

1. **`hailort::genai::LLM` est notre runtime de référence pour le Mode A.** Notre code l'isole derrière `Session` pour permettre un swap vers une implémentation raw.
2. **Deux HEF par modèle** (prefill bucketé + decode S=1). 6 buckets prefill par défaut.
3. **GGUF est la source du tokenizer et des métadonnées** ; les poids GGUF ne sont consommés qu'en Mode B pour la calibration.
4. **Embedding lookup et sampling restent CPU.** Tout le reste passe sur le NPU.
5. **Pas de batching v1.** Le NPU Hailo-10H est mono-inférence, on assume.
6. **Service HailoRT activé en prod** pour amortir le coût de chargement HEF.
7. **Python + C++** : core en C++, binding pybind11, CLI en C++, scripts d'outillage (compilation, validation) en Python.

---

## 14. Références

- HailoRT API : <https://github.com/hailo-ai/hailort>
- Exemples LLM : <https://github.com/hailo-ai/hailo_model_zoo_genai>
- Apps Hailo : <https://github.com/hailo-ai/hailo-apps>
- Spec GGUF : <https://github.com/ggerganov/ggml/blob/master/docs/gguf.md>
- AI HAT+ 2 : <https://www.raspberrypi.com/products/ai-hat-plus-2/>
- Rapports de recherche internes (artifacts) :
  - `research-hailort-api.md` — API HailoRT bas niveau
  - `research-gguf-format.md` — Format GGUF v3
  - `research-llm-transformer-arch.md` — Transformer & mapping NPU
  - `research-hailo-genai-llm.md` — État de l'art Hailo LLM

---

*Fin du document. Prochaine étape recommandée : valider les ADR (001 : choix `hailort::genai` vs raw bindings ; 002 : stratégie de bucketing) puis lancer la Phase 0 d'implémentation.*
