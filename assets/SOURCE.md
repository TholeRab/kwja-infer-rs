# assets/ 素材来源与版本

**为什么有这个文件**：本仓自带全部素材，代码与构建不引用任何仓外路径，
这样仓库可以独立分发。素材一律放在本仓 `assets/` 下。

## 目录

| 目录 | 内容 | 体积 |
| --- | --- | --- |
| `assets/models/` | ONNX 模型 2 个、cuBLAS 权重包、ckpt 转换的 safetensors 权重与查表 | 2.6 GB |
| `assets/ort/` | onnxruntime-gpu 1.23.2（含 CUDA provider） | 389 MB |
| `assets/tokenizers/` | 两个 HF 模型的 tokenizer 文件 | 3.2 MB |
| `assets/dicts/` | kwja 2.6.0 的 `resource/`（jumandic、读音词表）＋ `jinf` 包的活用表 | 83 MB |
| `assets/cuda/` | CUDA 12 + cuDNN 9 运行库 17 个 DLL（`fetch-assets.py --only cuda` 只拷推理必需的 13 个） | **2.1 GB** |

**合计约 5.2 GB。全部不进 git**（见 `.gitignore`），
分发时随可执行文件一起打包。

## 运行期必需文件

程序在加载阶段逐项读取下表。缺任何一项都会直接报错退出，不静默降级；
`python tools/fetch-assets.py --check` 核对的正是这张表。

| 路径 | 谁在读 | 缺失时 |
| --- | --- | --- |
| `models/char_dynamic.onnx` | 字符阶段（ORT） | 编码后端创建失败 |
| `models/word_encoder7.onnx` | 词阶段编码器（ORT） | 同上 |
| `models/word_heads.safetensors` | 词阶段 13 头权重 | 读该文件失败 |
| `models/word_tables.json` | 词阶段常量表与 id 映射 | 读该文件失败 |
| `models/cublas/{weights.bin,manifest.json}` | 默认头前向（cuBLAS 直调） | 找不到 models/cublas 权重，拒绝启动 |
| `models/heads_fused.onnx`、`models/dep_type.onnx` | `KWJA_BACKEND=ort` 的头前向 | 找不到两张头图，拒绝启动 |
| `dicts/jumandic/{jumandic.db,jumandic_canon.db,grammar.json}` | JUMAN 词典 | CDB 打不开／读 grammar.json 失败 |
| `dicts/jinf.json`、`dicts/e_basic_stem_suffix.json` | 活用形变换（词素 lemma） | 读 jinf.json 失败 |
| `ort/onnxruntime/capi/onnxruntime.dll`、`onnxruntime_providers_cuda.dll` | ORT 运行时（绝对路径加载） | 找不到 onnxruntime.dll／CUDA EP 起不来 |
| `cuda/` 下的 CUDA 与 cuDNN 运行库 | ORT CUDA EP 与 cuBLAS 头 | 预载仅告警，随后落 CPU 或头加载失败 |
| `tokenizers/models--ku-nlp--deberta-v2-base-japanese{,-char-wwm}/snapshots/<hash>/` | word 侧 `tokenizer.json`、char 侧 `vocab.txt` | snapshots 目录不存在或不唯一 |

**★头前向的两组权重至少要有其一**：默认 `cublas` 路线要 `models/cublas/`；
`KWJA_BACKEND=ort` 要 `heads_fused.onnx` ＋ `dep_type.onnx`。两组都在时走前者。

**★可以缺的**（只服务特定路线，或缺了不影响推理）：

| 路径 | 说明 |
| --- | --- |
| `models/word_encoder7.onnx.data` | 当前图不引用外部权重（引用数 0），发行包会删 |
| `models/char_deberta-v2-base-wwm.safetensors`、`word_deberta-v2-base.safetensors` | 只有 `KWJA_BACKEND=candle` 读 |
| `dicts/reading_vocab.txt` | 推理链不读它，仅与上游素材对齐 |

## models/

| 文件 | 大小 | 来源 |
| --- | --- | --- |
| `char_dynamic.onnx` | 438.7 MB | KWJA char 模块导出，batch 固定 1、seq 动态 |
| `word_encoder7.onnx` | 426.6 MB | KWJA word encoder 图（batch/seq 均动态） |
| `word_encoder7.onnx.data` | 426.5 MB | 上者的外部权重 |
| `heads_fused.onnx` | 71.9 MB | word 12 头融合图（由上游导出流程生成；opset 17、batch/token_seq/morph_seq 动态） |
| `dep_type.onnx` | 9.0 MB | 依存类型头（同上脚本；输入 (P,1536) 批量动态） |
| `char_deberta-v2-base-wwm.safetensors` | 404.0 MB | 上游 ckpt 转换的 char 编码器权重（转换脚本未随仓发布） |
| `word_deberta-v2-base.safetensors` | 507.5 MB | 上游 ckpt 转换的 word 编码器权重（同上） |
| `word_heads.safetensors` | 80.9 MB | 上游 ckpt 转换的 word 头权重（同上） |
| `word_tables.json` | 0.2 MB | word 侧查表数据 |
| `cublas/weights.bin` ＋ `cublas/manifest.json` | 275.0 MB | cuBLAS 直调路径的权重包，由本项目打包 |

**★`models/` 现有 11 个文件。** 上游导出目录里另有 `_opt.onnx`、`char_full.onnx`、
`word_encoder.onnx`、`word_static256.onnx` 等实验产物（约 1.5 GB），**未拷**。

## ort/

**版本**：`onnxruntime-gpu 1.23.2`（Python wheel 布局，解包即用）。

**为什么锁 1.23.2**：

1. 它是**已经验过、CUDA provider 可用**的那一份；
2. Rust 侧 `ort` crate 用 `api-23` feature，与它对齐；
3. 本机驱动 621.14（CUDA UMD 13.5）其实跑得动更新的版本，
   **不是「跑不了 1.31」**——只是没必要换。

**★必须走 `load-dynamic`，不能静态链接**：
本机 `C:\Windows\System32\onnxruntime.dll` 是 **1.17.1**，
而 Windows 对静态导入的搜索顺序是 exe 目录 → System32 → PATH，
**System32 永远压过 PATH**，会导致「API version 23 not available」。
运行时用 `ort::init_from(绝对路径)` 显式指路才绕得开。

**导入库（.lib / .def / .exp）已删**：走 load-dynamic 用不上，留着会误导后来者走静态链接。
DLL 只导出 4 个符号（`OrtGetApiBase` ＋ 三个 `OrtSessionOptionsAppendExecutionProvider_*`），
这是 ORT 的 C API 设计，不是残缺。

## cuda/

**17 个 DLL，合计约 2.1 GB**（含 nvrtc 三个：builtins64_126 / nvrtc64_120_0 / alt），来自 torch 2.14.1+cu126 的 `torch/lib/`。

**为什么必须自带**：ORT 的 CUDA EP 在 Rust 进程里做依赖解析时**不走 PATH**。
不预载时 EP 照样注册成功（`active_providers` 含 CUDA），
**但节点全部静默落 CPU** —— 实测 seq=512 单次 char 前向 **~620 ms**，
预载后 **~25 ms**，**差 25 倍且零报错**。

| DLL | 体积 |
| --- | --- |
| `cublasLt64_12.dll` | 507.2 MB |
| `cusparse64_12.dll` | 274.3 MB |
| `cudnn_adv64_9.dll` | 269.4 MB |
| `cufft64_11.dll` | 264.5 MB |
| `cusolver64_11.dll` | 131.9 MB |
| `cudnn_ops64_9.dll` | 120.6 MB |
| `cublas64_12.dll` | 100.0 MB |
| `curand64_10.dll` | 60.3 MB |
| `cudnn_cnn64_9.dll` | 4.4 MB |
| `cudnn_graph64_9.dll` | 2.3 MB |
| `cudart64_12.dll` | 0.5 MB |
| `cudnn64_9.dll` | 0.3 MB |
| `cudnn_heuristic64_9.dll` | 小 |
| `cudnn_engines_*64_9.dll` | 小 |

**★装载顺序不能乱**：`cudnn_ops64_9.dll` 静态依赖 `cudnn_graph64_9.dll`，
graph 必须先于 ops/cnn/adv 装入。顺序写在 `session.rs` 的 `CUDA_DLLS` 数组里。

CUDA 运行库已拷进本仓 `assets/cuda/`，`KWJA_CUDA_DLL_DIR` 可覆盖该路径。

## dicts/

| 文件 | 来源 | 谁在读 |
| --- | --- | --- |
| `jumandic/{jumandic.db,jumandic_canon.db,grammar.json}` | kwja 2.6.0 `resource/jumandic` | `crates/pipeline/src/jumandic.rs` |
| `jinf.json`、`e_basic_stem_suffix.json` | **`jinf` 包的 `data/`**（kwja 的依赖，不是 kwja 包里的文件） | `crates/pipeline/src/jinf.rs`（词素 lemma） |
| `reading_vocab.txt` | kwja 2.6.0 `resource/reading_prediction/vocab.txt` | **无**：当前推理链不读它，留着只为与上游素材对齐 |

**★jinf 两张表不在 kwja 包里**：`fetch-assets.py` 以前只拷 `resource/jumandic`，
克隆仓跑完仍缺 `jinf.json`，词阶段会在加载时报 `读 jinf.json 失败`。
现在 `--only dicts` 会连 jinf 包一起拷。

## tokenizers/

两个 HF 缓存目录，保留 `snapshots/<hash>/` 结构（代码按此结构查找）：

| 目录 | 用于 | 关键文件 |
| --- | --- | --- |
| `models--ku-nlp--deberta-v2-base-japanese-char-wwm` | char 侧 | **只有 `vocab.txt`**（22012 行），无 `tokenizer.json` |
| `models--ku-nlp--deberta-v2-base-japanese` | word 侧 | 有 `tokenizer.json`（vocab 32000） |

**★char 侧没有 `tokenizer.json`** 是个容易踩的坑：
Python 侧 `AutoTokenizer` 返回的是**慢分词器** `BertJapaneseTokenizer`，
Rust 侧是按 transformers 源码逐 id 复刻的（见 `crates/tokenizer/src/char_side.rs`）。

## 更新素材的步骤

```bash
# 1. 重新导出模型（需要 CUDA GPU）
python tools/fetch-assets.py --only models

# 2. 跑一遍全量测试，确认没破坏
cargo test --workspace

# 3. 核对运行期必需文件（只读盘；缺项会逐条列出）
python tools/fetch-assets.py --check
```

★`--only models` 只产出 `char_dynamic.onnx` 与 `word_encoder7.onnx`。
`heads_fused.onnx`、`dep_type.onnx`、`word_heads.safetensors`、`word_tables.json`、
`cublas/{weights.bin,manifest.json}` 与两个 ckpt safetensors 由上游导出流程产出，
**不随仓发布**，更新素材时要单独补上（README「素材装配」有完整清单）。

**★拷完要更新本文件的体积与版本记录。**