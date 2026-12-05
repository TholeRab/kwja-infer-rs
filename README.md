# <a id="zh"></a>kwja-infer-rs

[中文](#zh) | [English](#en)

KWJA 的推理侧 Rust 重实现：输入日文原文本，输出 KNP 格式的形态论与依存分析结果。整个流程编译成一个独立 exe，运行时不依赖 Python；编码器由 ONNX Runtime 在 CUDA 上执行，13 个输出头默认走 cuBLAS 直调，分词用 tokenizers crate。

产出与上游 KWJA（Python 实现）绝大多数情况下一致。与参考产出相比有两处差异，性质不同：

- **数值边界差异（矩阵乘法的累积误差）**：各头的判定由矩阵乘法的输出过 0.5 阈值得到；乘法的累积误差会让 Rust 侧与 Python 参考在极少数恰好骑在 0.5 边界上的样本出现翻转（两侧判定相反）。只影响这些骑线样本，其余绝大多数判定不受影响。
- **超长句降级（有意设计）**：词阶段窗口容量有限（256 个位置，扣除特殊 token）。某一句超长放不进窗口时，程序不对该句做形态论分析，而是原样以 `未定義語` 行保留在产出里——这是刻意保留的降级路径，避免文档里出现一个超长句就丢掉整份文档的输出，不是缺陷。

## 上游项目

本仓是 [KWJA](https://github.com/ku-nlp/kwja)（Kyoto-Waseda Japanese Analyzer）推理侧的重实现。KWJA 由京都大学 ku-nlp 实验室与早稻田大学河原研究室开发，是一个基于预训练语言模型的日语统一分析器，覆盖错字校正、分词、形态论、依存解析、共指与談話関係等任务，输出 [KNP](https://github.com/ku-nlp/knp) 的文節依存格式。

本仓权重转换自 [ku-nlp/kwja-checkpoints](https://huggingface.co/ku-nlp/kwja-checkpoints)（`v2.4`），底座模型为 [ku-nlp/deberta-v2-base-japanese](https://huggingface.co/ku-nlp/deberta-v2-base-japanese)（含 char-wwm 变体）；KNP 输出行为对齐 `kwja==2.6.0`。素材来源与版本逐项记录在 [assets/SOURCE.md](assets/SOURCE.md)。

## 系统要求

- Windows x64（DLL 文件名与打包脚本均按 Windows 口径）。
- Rust 1.85 或更高（代码使用 edition 2024）。
- NVIDIA GPU 与 CUDA 12.x 驱动（不需要装系统级 CUDA Toolkit：运行库随 `assets/` 分发；但 `assets/` 不在 git 里，克隆仓必须先按[素材装配](#素材装配)装好，只有发行包才是开箱即用）。
- 磁盘：`assets/` 约 5.2 GB，另加构建产物。
- 显存需求未做正式实测，欢迎反馈你的运行配置。

## 快速开始

本仓只存代码，`assets/` 不进 git（`.gitignore` 逐目录排除），所以克隆后的第一件事是装配素材，然后构建。

`fetch-assets.py` 能装回大部分素材，但**不是全部**：13 头 ONNX、`word_heads.safetensors`、`word_tables.json`、`cublas/` 权重包与两个 ckpt 转换的 safetensors 必须另行放置。缺一个，程序会在加载阶段直接报错退出（不静默降级）。完整清单与补齐办法见 **[素材装配](#素材装配)**。

```bash
pip install kwja==2.6.0 onnxruntime-gpu==1.23.2 transformers huggingface_hub
pip install torch --index-url https://download.pytorch.org/whl/cu126

python tools/fetch-assets.py           # 装能自动装的部分（导出模型需要 CUDA GPU）
python tools/fetch-assets.py --check   # 核对清单：列出仍缺哪些文件
cargo build --release
```

直连 `huggingface.co` 在部分网络下会被 TLS 拦下（`schannel: CRYPT_E_NO_REVOCATION_CHECK`），可以换镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com python tools/fetch-assets.py --only tokenizers
```

最小运行示例：

```bash
echo '今日は晴れです。' > 输入.txt
target/release/kwja-infer.exe --input 输入.txt > 输出.knp
```

`--device` 可选 `auto`（默认，无 CUDA 时回落 CPU）/ `cuda`（失败即报错，不回落）/ `cpu`；`--model-dir` 可显式指定素材目录（省略时先找当前目录的 `assets/`，再从 exe 所在目录逐级上溯，仍找不到则报错）。

输入是 UTF-8 编码的纯文本。多章输入时每章内容后跟一行单独的 `EOD`，程序分章处理；单章输入可以不加。KNP 结果写 stdout，诊断信息写 stderr。设 `KWJA_TIMING=1` 会在 stderr 打出编码、解码、合并、渲染各段的耗时。

## 素材装配

`assets/` 约 5.2 GB，按目录分五种来源。**发行包里这些文件已经就位；从 git 克隆的仓库里一个都没有**（`.gitignore` 逐目录排除），所以「克隆 → 能跑」中间必须自己装一遍。

### 必需文件

缺任何一个，程序都会在加载阶段报错退出（不静默降级）：

| 文件 | 谁在读 | 缺失时的报错 |
| --- | --- | --- |
| `models/char_dynamic.onnx` | 字符阶段（ORT） | `编码后端创建失败` |
| `models/word_encoder7.onnx` | 词阶段编码器（ORT） | 同上 |
| `models/word_heads.safetensors` | 词阶段 13 头的权重 | `读 …word_heads.safetensors 失败` |
| `models/word_tables.json` | 词阶段常量表与 id 映射 | `读 …word_tables.json 失败` |
| `models/cublas/weights.bin` + `manifest.json` | 默认头前向（cuBLAS 直调） | `找不到 models/cublas 权重，cuBLAS 头无法接线` |
| `models/heads_fused.onnx`、`models/dep_type.onnx` | `KWJA_BACKEND=ort` 时的头前向 | `找不到 heads_fused.onnx / dep_type.onnx` |
| `dicts/jumandic/{jumandic.db,jumandic_canon.db,grammar.json}` | JUMAN 词典 | `读 grammar.json 失败`／CDB 打不开 |
| `dicts/jinf.json`、`dicts/e_basic_stem_suffix.json` | 活用形变换（词素 lemma） | `读 jinf.json 失败` |
| `ort/onnxruntime/capi/onnxruntime.dll`（及同目录的 `onnxruntime_providers_cuda.dll`） | ORT 运行时，按绝对路径加载 | `找不到 onnxruntime.dll` |
| `cuda/` 下的 CUDA 与 cuDNN DLL | ORT CUDA EP 与 cuBLAS 头 | 预载失败只告警，随后 EP 静默落 CPU 或 cuBLAS 头报错 |
| `tokenizers/models--ku-nlp--deberta-v2-base-japanese{,-char-wwm}/snapshots/<hash>/` | word 侧 `tokenizer.json`、char 侧 `vocab.txt` | `char-wwm snapshots 目录不存在`／`不唯一` |

头前向两条路线**至少要有一组权重**：默认 `cublas` 要 `models/cublas/`；`KWJA_BACKEND=ort` 要 `heads_fused.onnx` + `dep_type.onnx`。两组都在时默认走前者。

只有特定路线才用得到、可以缺的：

- `models/word_encoder7.onnx.data` —— 当前图不引用外部权重（实测引用数 0），发行包会删掉它。
- `models/char_deberta-v2-base-wwm.safetensors`、`models/word_deberta-v2-base.safetensors` —— 只有 `KWJA_BACKEND=candle` 读。
- `dicts/reading_vocab.txt` —— 当前没有任何代码读取它，留着只为与上游素材对齐（见 `assets/SOURCE.md`）。

### 三类来源

**一、`fetch-assets.py` 能自动装的**

| 产物 | 步骤 | 前提 |
| --- | --- | --- |
| `tokenizers/`（保留 `snapshots/<hash>/` 结构） | `--only tokenizers` | 能连 HuggingFace，或设 `HF_ENDPOINT` 走镜像 |
| `ort/onnxruntime/capi/` | `--only ort` | 当前环境装了 `onnxruntime-gpu==1.23.2` |
| `cuda/`（推理必需的 13 个 DLL；`assets/` 里另有 4 个推理用不到的，不拷也行） | `--only cuda` | 当前环境的 torch 是 `cu126` 版，DLL 从它的 `torch/lib` 拷 |
| `dicts/jumandic`、`dicts/jinf.json`、`dicts/e_basic_stem_suffix.json`、`dicts/reading_vocab.txt` | `--only dicts` | 装了 `kwja==2.6.0`（jinf 由其依赖带入） |
| `models/char_dynamic.onnx`、`models/word_encoder7.onnx`（含 `.data`） | `--only models` | **必须有 CUDA GPU**：导出走 `torch.onnx.export` 的 dynamo 路径 |

**二、`fetch-assets.py` 不产出，必须另行放置的**

对应的导出脚本没有随仓发布：

- `models/heads_fused.onnx`（约 72 MB）、`models/dep_type.onnx`（约 9 MB）：上游导出流程生成的 12 头融合图与依存类型图，opset 17，batch / token_seq / morph_seq 动态。
- `models/word_heads.safetensors`、`models/word_tables.json`：从上游 word 模块导出的头权重与常量表。
- `models/cublas/weights.bin` + `manifest.json`：由 `heads_fused.onnx` 与 `dep_type.onnx` 的初始化器打包（含 LoRA delta 预折算），与那两张图同源。
- `models/char_deberta-v2-base-wwm.safetensors`、`models/word_deberta-v2-base.safetensors`：ckpt 转换产物，仅 candle 路线需要。

从发行包取得、或由具备 GPU 导出环境的人产出这些文件后，按上表路径直接放进 `assets/` 即可，没有额外的注册或索引步骤。

**三、发行包会精简掉的**

`tools/package-release.cmd` 打完包会跑 `tools/slim-release.py`，删掉约 1.8 GB 发行时用不到的文件：`word_encoder7.onnx.data`、两个 ckpt safetensors、`cufft64_11.dll`、`cusolver64_11.dll`、`curand64_10.dll`、`nvrtc64_120_0.alt.dll`。发行包里缺这些属于正常，不必补。

### 放哪里：运行期的查找顺序

- 素材根目录：`--model-dir` 显式指定 > 当前工作目录的 `assets/` > 从 exe 所在目录逐级上溯的 `assets/`；都没有就报错。
- `onnxruntime.dll`：`KWJA_ORT_DLL` > 仓根上溯的 `assets/ort/onnxruntime/capi/onnxruntime.dll` > exe 上溯的同一相对路径。
- CUDA 运行库：ORT 侧取 `KWJA_CUDA_DLL_DIR` > 上溯的 `assets/cuda`；cuBLAS 头侧取 `KWJA_TORCH_LIB` > `KWJA_CUDA_DLL_DIR` > `<exe 目录>/assets/cuda` > `<模型目录>/../cuda`。两处都要求目录里同时有 `cudart64_12.dll`、`cublas64_12.dll`、`nvrtc64_120_0.dll` 与 `nvrtc-builtins64_126.dll`（NVRTC 编译内核时按裸文件名加载 builtins，见「运行时的 DLL」）。

### 校验

```bash
python tools/fetch-assets.py --check   # 逐个核对上面的必需文件，只读盘、不下载
```

退出码非 0 表示还缺文件，输出会逐条列出缺什么、影响哪一段前向。装配完再 `cargo build --release`，用 `--device cuda` 跑一次最小示例确认 CUDA EP 真起来了：stderr 会打出 `执行设备：GPU（active_providers：[..., "CUDAExecutionProvider", ...]）`。若打出的是 `CPU`，说明 CUDA 运行库或 ORT 的 CUDA provider 没装对，先回头看上面「必需文件」里的 `cuda/` 与 `ort/` 两行。

## 输出示例

对「快速开始」里的最小示例实跑（CPU 档，约 1.4 秒完成），stdout 得到：

```
# S-ID:c-0-1 kwja:2.6.0
* 1D
+ 1D <NE:DATE:今日><体言><時間>
今日 きょう 今日 名詞 6 時相名詞 10 * 0 * 0 "代表表記:今日/きょう カテゴリ:時間" <基本句-主辞>
は は は 助詞 9 副助詞 2 * 0 * 0 "代表表記:は/は"
* -1D
+ -1D <rel type="ガ" target="今日" sid="c-0-1" id="0"/><rel type="時間" target="今日" sid="c-0-1" id="0"/><用言:判><体言><時制:非過去><レベル:C><状態述語><敬語:丁寧表現><節-区切><節-主辞>
晴れ はれ 晴れ 名詞 6 普通名詞 1 * 0 * 0 "代表表記:晴れ/はれv 自他動詞:他:晴らす/はらす 反義:動詞:曇る/くもる 連用形名詞化:晴れる/はれる" <基本句-主辞><用言表記先頭><用言表記末尾>
です です だ 判定詞 4 * 0 判定詞 25 デス列基本形 27 "代表表記:だ/だ"
。 。 。 特殊 1 句点 1 * 0 * 0 "代表表記:。/。"
EOS
```

格式：`# S-ID:` 注释行标示一句及其编号；`*` 行是文節（bunsetsu）依存行，`+` 行是基本句层；词素行给出表层、读音、原形与词性特征；`EOS` 结束一句。

## 仓库结构

workspace 拆多个 crate，不用 `mod.rs`：

| 路径 | 说明 |
| --- | --- |
| `crates/normalize` | NFKC 与字符变换表归一化 |
| `crates/tokenizer` | 字符侧与词侧分词 |
| `crates/encoder` | 神经网络前向的后端抽象（trait `Encoder`） |
| `crates/heads` | 13 个输出头的 logits 计算与 argmax（CPU 实现），以及它们的 GPU 前向 |
| `crates/pipeline` | 流程编排：字符阶段 → Juman++ 文本 → 分窗 → 词阶段 → KNP 文本 |
| `cli/` | 可执行入口（二进制名 `kwja-infer`） |
| `tests/` | 跨 crate 的集成测试 |
| `tools/` | 素材装配、模型图简化、发行打包 |
| `assets/` | 模型、ORT、CUDA 运行库、词典、分词器；约 5.2 GB，不进 git |
| `_bench/` | 基准与实验产物，不进 git，不参与构建与测试 |

## 架构与前向实现

与上游 KWJA 的一个结构性差异：上游以 rhoknp 的对象树（自底向上 Morpheme → BasePhrase → Phrase → Clause → Sentence，外加 Document）承载分析结果；本仓不用 rhoknp，全程纯扁平结构——KNP 文本按章流式渲染直出，中间态是以 sid 索引的扁平表（窗口、行表、归属表），不做对象树建模。

一次完整分析的前向分三层，各层的执行方式不同。

| 层 | 计算内容 | 权重格式 |
| --- | --- | --- |
| 编码器 | DeBERTa 前向，产出词级与 token 级隐状态 | ONNX（`char_dynamic.onnx` / `word_encoder7.onnx`） |
| 13 个头 | 分类、序列标注、依存、共指、談話関係 | 自定义二进制（`models/cublas/`）或 ONNX 融合图 |
| 分词 | 字符与词的切分 | HuggingFace `tokenizer.json` |

ONNX 是模型文件格式，ONNX Runtime（ORT）是执行该格式的推理引擎，cuBLAS 是 NVIDIA 的矩阵运算库。编码器由 ORT 加载 ONNX 模型、在 CUDA 执行；**13 个头的默认路径不经过 ONNX 也不经过 ORT**，它直接调用 cuBLAS 与自写的 CUDA kernel。

### 编码器

编码器实现由 `KWJA_BACKEND` 选择，两种互斥。

| `KWJA_BACKEND` | 实现 | 设备 |
| --- | --- | --- |
| 不设、`cublas`、`ort`，或其它值 | ONNX Runtime（`crates/encoder/src/ort_backend/`） | 由 `--device` 决定，可 GPU |
| `candle`、`rust` | 纯 Rust candle（`crates/encoder/src/candle_backend/`） | 恒 CPU |

`--device` 只对 ORT 后端有意义。candle 后端在代码里固定为 CPU，并行靠统一的 rayon 线程池，不与 ORT 的 CPU EP 争核。

### 13 个头

头前向用哪条实现，取决于编码器落在哪个设备上。

**编码器在 CUDA 时**，头前向由 `KWJA_BACKEND` 的取值决定：

| `KWJA_BACKEND` | 实现 | 权重 | 覆盖的头 |
| --- | --- | --- | --- |
| 不设或 `cublas` | cuBLAS 直调（`crates/heads/src/cublas_heads/`） | `assets/models/cublas/weights.bin` + `manifest.json` | 全部 13 个 |
| `ort` | ORT 融合图（`crates/heads/src/gpu_heads/`） | `heads_fused.onnx` + `dep_type.onnx` | 融合图 12 个，依存类型 1 张独立图 |

默认是第一条。两条路做的都是矩阵乘与逐元素运算，分类结果一致。

**编码器在 CPU 时**，头前向走 `crates/heads/src/forward/` 的纯 Rust 实现，读 safetensors 权重，按头拆成独立任务交给 rayon 并行。这条路径不依赖 ORT，也不需要 CUDA。

**编码器在 GPU、头在 CPU 是不允许的形态**。它不报错、产出也正确，只是慢，容易被忽略，所以程序在该形态下直接报错退出；测试里由 `assert_device_shape()` 拦截。

## 性能

以下为开发机实测（RTX 4060 8GB，batch=4，cuBLAS 头 + ORT CUDA 编码器），测试语料 59 章、9,397 段；具体数值随硬件与驱动而异：

- **整书推理 168～211 秒**（同机不同轮约有两成波动）：同一任务下 Python 参考实现约需 11～12 分钟，约 **3～4 倍**提速。
- **峰值内存约 3.3 GB**：按章流式渲染、即用即释，长文本推理期间内存保持平稳，不随篇幅线性增长。
## 运行时的 DLL

ONNX Runtime 与 CUDA 运行库都在仓内，启动时按绝对路径加载。

`onnxruntime.dll` 由 `ort::init_from(绝对路径)` 显式加载（`load-dynamic` feature），默认指向 `assets/ort/onnxruntime/capi/onnxruntime.dll`，可用 `KWJA_ORT_DLL` 覆盖。

**不能改成链接期导入加 PATH**：Windows 对静态导入的搜索顺序是 exe 目录 → System32 → PATH，系统里若另有旧版 `onnxruntime.dll`，它会压过 PATH 上的版本，所以必须显式走绝对路径。

CUDA 运行库（cudart64_12、cudnn64_9、cublas64_12 等）在 `assets/cuda/`，启动时按依赖序预载，可用 `KWJA_CUDA_DLL_DIR` 覆盖。ORT 在 Rust 进程内解析这些依赖，不走 `PATH`；`onnxruntime_providers_cuda.dll` 与主 DLL 同目录。

预载失败只打警告不中断，代价是**静默落 CPU**：`active_providers` 照样含 CUDA，但节点全在 CPU 上跑（实测 seq=512 单次 char 前向从约 25 ms 变成约 620 ms）。所以跑完看 stderr 的设备行不够，`--device cuda` 会额外断言 provider 名单。

cuBLAS 头前向另有一套装载：`cublas64_12.dll`、`cudart64_12.dll`、`nvrtc64_120_0.dll` 从 `KWJA_TORCH_LIB`（未设则 `KWJA_CUDA_DLL_DIR`，再退到 `<exe 目录>/assets/cuda`、`<模型目录>/../cuda`）按绝对路径加载；`nvrtc-builtins64_126.dll` 必须与 nvrtc 同目录——NVRTC 编译内核时按**裸文件名**再找它，不认绝对路径，所以启动时先把它钉进进程。

## 环境变量

| 变量 | 作用 | 默认 |
| --- | --- | --- |
| `KWJA_BACKEND` | 选择编码器实现；编码器在 CUDA 时同时选择头前向实现。取值见「架构与前向实现」 | `cublas` |
| `KWJA_ORT_DLL` | onnxruntime.dll 路径 | `assets/ort/onnxruntime/capi/onnxruntime.dll` |
| `KWJA_CUDA_DLL_DIR` | CUDA 运行库目录 | `assets/cuda` |
| `KWJA_TORCH_LIB` | cuBLAS 头前向的 CUDA 运行库目录（优先级高于 `KWJA_CUDA_DLL_DIR`） | 未设，按 `KWJA_CUDA_DLL_DIR` 与上溯规则 |
| `KWJA_TIMING` | 设任意值则输出分段计时 | 不输出 |
| `KWJA_HF_HUB` | candle 后端用的 HuggingFace 缓存目录 | candle 路线必填 |
| `KWJA_CHAR_CKPT` / `KWJA_WORD_CKPT` | candle 后端的 char／word 权重 safetensors 路径覆盖 | `assets/models/` 内对应文件 |
| `KWJA_DEVICE` | 测试用：`cuda` / `cpu`，决定断言哪种形态 | `cuda` |
| `KWJA_ONNX_DIR` | 测试用：模型目录 | `assets/models` |

## 测试

```bash
cargo test --workspace                                  # 单元与结构测试，约 20 秒
cargo test --release --test aozora_corpus -- --ignored   # 公版语料全 11 章，约 3 分钟，需 GPU
```

测试语料固定为 `crates/pipeline/tests/corpus-aozora/`（青空文库《吾輩は猫である》11 章，公版，可随仓分发）；如需换语料，改 `tests/aozora_corpus.rs` 里的语料路径。

`tests/aozora_corpus.rs` 验的是整条链路跑通、产出结构合法、设备形态正确；它不验与上游 KWJA（Python 实现）的数值等价——**等价性需要自备参考产出对拍，本仓不含基线**。全 11 章那轮默认不跑（`#[ignore]`），因为验的只是「不崩、字段齐」。

## 素材与第三方组件

本仓只存代码。`assets/` 约 5.2 GB 不进 git，每个目录的来源与版本逐项记录在 [assets/SOURCE.md](assets/SOURCE.md)：

| 目录 | 体积 | 来源 |
| --- | --- | --- |
| `models/` | 2.6 GB | HuggingFace `ku-nlp/kwja-checkpoints` 的 `v2.4`，由本项目导出与转换 |
| `cuda/` | 2.1 GB（17 个 DLL） | torch `cu126` wheel 里的 `torch/lib/` |
| `ort/` | 389 MB | `onnxruntime-gpu==1.23.2` wheel |
| `dicts/` | 83 MB | `kwja` 包自带的 `resource/jumandic` |
| `tokenizers/` | 3.2 MB | HuggingFace `ku-nlp/deberta-v2-base-japanese(-char-wwm)` |

装配步骤、必需文件清单与校验方式见前置的[素材装配](#素材装配)；这里只记来源。两处前提值得重复一遍：`models` 的导出需要 CUDA GPU（`torch.onnx.export` 走 dynamo 路径，且头模块要求参数与缓冲在同一设备上，纯 CPU 导不出来）；`cuda` 拷的是当前 Python 环境里的 `torch/lib`，那个环境必须装 cu126 版，装成 CPU 版会拷到一堆用不上的东西。`models/` 里的 safetensors 权重与 `cublas/weights.bin` 由上游 ckpt 权重转换、打包而来，转换脚本未随仓发布。

## 许可证

本仓代码以 [MIT](LICENSE) 许可证发布。上游 KWJA 同为 MIT（Copyright (c) 2022 Kyoto University）；随包分发的 JUMAN 词典（jumandic）取自 `kwja` 2.6.0 包，沿用其声明。模型权重转换自 [ku-nlp/kwja-checkpoints](https://huggingface.co/ku-nlp/kwja-checkpoints) `v2.4`，其底座模型 [deberta-v2-base-japanese](https://huggingface.co/ku-nlp/deberta-v2-base-japanese)（含 char-wwm）为 CC-BY-SA-4.0，故权重与分词器素材按 CC-BY-SA-4.0 署名共享；kwja-checkpoints 仓库本身未附许可声明，特此说明。第三方组件：ONNX Runtime（MIT）、PyTorch（BSD-3）、CUDA/cuDNN 运行库（NVIDIA 许可条款）。逐条声明见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。

## 致谢与引用

KWJA 由京都大学 ku-nlp 实验室与早稻田大学河原研究室开发。若本仓对您的研究有帮助，请同时引用上游论文：

```bibtex
@InProceedings{Ueda2023a,
  author    = {Nobuhiro Ueda and Kazumasa Omura and Takashi Kodama and Hirokazu Kiyomaru and Yugo Murawaki and Daisuke Kawahara and Sadao Kurohashi},
  title     = {KWJA: A Unified Japanese Analyzer Based on Foundation Models},
  booktitle = {Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics: System Demonstrations},
  year      = {2023},
  address   = {Toronto, Canada},
}
```

---

# <a id="en"></a>kwja-infer-rs

[中文](#zh) | [English](#en)

A Rust reimplementation of the inference side of KWJA: it takes raw Japanese text as input and outputs morphological analysis and dependency parsing results in the KNP format. The whole pipeline compiles into a standalone executable with no Python dependency at runtime; the encoder runs on CUDA via ONNX Runtime, the 13 output heads default to direct cuBLAS calls, and tokenization uses the tokenizers crate.

Output agrees with upstream KWJA (the Python implementation) in the vast majority of cases. There are two differences from the reference output, of different nature:

- **Numerical boundary differences (accumulated error of matrix multiplication)**: each head decides by thresholding its matrix-multiplication output at 0.5; the accumulated error of that multiplication can flip the decision on the rare samples sitting exactly on the boundary, so the Rust side and the Python reference may disagree there. Only such borderline samples are affected; the vast majority of decisions are unaffected.
- **Overlong-sentence fallback (intentional design)**: the word stage has a limited window (256 positions minus special tokens). When a sentence is too long to fit, the program does not morphologically analyze it and instead keeps it verbatim as an `未定義語` line — a deliberate fallback so that one overlong sentence in a document cannot cost the output of the whole document. This is by design, not a defect.

## Upstream project

This repository is a reimplementation of the inference side of [KWJA](https://github.com/ku-nlp/kwja) (Kyoto-Waseda Japanese Analyzer). KWJA is developed by the ku-nlp laboratory at Kyoto University together with the Kawahara laboratory at Waseda University. It is a unified Japanese analyzer built on pre-trained language models, covering typo correction, word segmentation, morphological analysis, dependency parsing, coreference resolution and discourse relation analysis, and it outputs the bunsetsu dependency format of [KNP](https://github.com/ku-nlp/knp).

The weights in this repository are converted from [ku-nlp/kwja-checkpoints](https://huggingface.co/ku-nlp/kwja-checkpoints) (`v2.4`), whose base model is [ku-nlp/deberta-v2-base-japanese](https://huggingface.co/ku-nlp/deberta-v2-base-japanese) (including the char-wwm variant); KNP output behavior is aligned with `kwja==2.6.0`. Provenance and versions of all assets are recorded in [assets/SOURCE.md](assets/SOURCE.md).

## System requirements

- Windows x64 (DLL names and packaging scripts assume Windows).
- Rust 1.85 or newer (the code uses edition 2024).
- An NVIDIA GPU with CUDA 12.x drivers (no system-wide CUDA Toolkit: the runtime libraries ship with `assets/`; but `assets/` is not in git, so a git clone has to run [Provisioning assets](#provisioning-assets) first — only a release package works out of the box).
- Disk: about 5.2 GB for `assets/`, plus build artifacts.
- VRAM requirements have not been formally measured; feedback about your setup is welcome.

## Quick start

This repository contains code only, and `assets/` is not in git (each directory is listed in `.gitignore`), so the first step after cloning is to provision assets, then build.

`fetch-assets.py` brings back most of it but **not all**: the 13-head ONNX files, `word_heads.safetensors`, `word_tables.json`, the `cublas/` weight pack and the two ckpt-converted safetensors must be placed separately. If any of them is missing the program aborts at load time instead of degrading silently — see **[Provisioning assets](#provisioning-assets)** for the full checklist.

```bash
pip install kwja==2.6.0 onnxruntime-gpu==1.23.2 transformers huggingface_hub
pip install torch --index-url https://download.pytorch.org/whl/cu126

python tools/fetch-assets.py           # provisions what it can (model export needs a CUDA GPU)
python tools/fetch-assets.py --check   # verify the checklist and list whatever is still missing
cargo build --release
```

On some networks, direct access to `huggingface.co` is blocked by TLS inspection (`schannel: CRYPT_E_NO_REVOCATION_CHECK`); a mirror can be used instead:

```bash
HF_ENDPOINT=https://hf-mirror.com python tools/fetch-assets.py --only tokenizers
```

Minimal run example:

```bash
echo '今日は晴れです。' > 输入.txt
target/release/kwja-infer.exe --input 输入.txt > 输出.knp
```

`--device` accepts `auto` (default; falls back to CPU when CUDA is unavailable) / `cuda` (fails loudly, never silently falls back) / `cpu`; `--model-dir` points at an assets directory explicitly (when omitted, the program looks for `assets/` in the current directory, then walks up from the executable directory, and finally errors out).

Input is UTF-8 plain text. For multi-chapter input, append a line containing only `EOD` after each chapter; a single chapter needs no marker. KNP results go to stdout, diagnostics to stderr. Setting `KWJA_TIMING=1` prints per-stage timings (encode, decode, merge, render) to stderr.

## Provisioning assets

`assets/` totals about 5.2 GB and comes from five kinds of sources. **A release package ships these files ready to use; a git clone has none of them** (each directory is listed in `.gitignore`), so everything between *clone* and *runs* has to be provisioned by hand.

### Required files

Missing any one of these aborts at load time (no silent degradation):

| File | Consumed by | Error when missing |
| --- | --- | --- |
| `models/char_dynamic.onnx` | char stage (ORT) | `编码后端创建失败` |
| `models/word_encoder7.onnx` | word-stage encoder (ORT) | same |
| `models/word_heads.safetensors` | weights of the 13 word-stage heads | `读 …word_heads.safetensors 失败` |
| `models/word_tables.json` | word-stage constant tables and id maps | `读 …word_tables.json 失败` |
| `models/cublas/weights.bin` + `manifest.json` | default head forward (direct cuBLAS) | `找不到 models/cublas 权重，cuBLAS 头无法接线` |
| `models/heads_fused.onnx`, `models/dep_type.onnx` | head forward under `KWJA_BACKEND=ort` | `找不到 heads_fused.onnx / dep_type.onnx` |
| `dicts/jumandic/{jumandic.db,jumandic_canon.db,grammar.json}` | JUMAN dictionary | `读 grammar.json 失败` / CDB fails to open |
| `dicts/jinf.json`, `dicts/e_basic_stem_suffix.json` | inflection conversion (morpheme lemma) | `读 jinf.json 失败` |
| `ort/onnxruntime/capi/onnxruntime.dll` (plus `onnxruntime_providers_cuda.dll` beside it) | ORT runtime, loaded by absolute path | `找不到 onnxruntime.dll` |
| the CUDA and cuDNN DLLs under `cuda/` | ORT CUDA EP and the cuBLAS heads | preload only warns, then the EP silently falls back to CPU or the cuBLAS heads fail |
| `tokenizers/models--ku-nlp--deberta-v2-base-japanese{,-char-wwm}/snapshots/<hash>/` | word-side `tokenizer.json`, char-side `vocab.txt` | `char-wwm snapshots 目录不存在` / `不唯一` |

The head forward needs **at least one** of the two weight sets: the default `cublas` route needs `models/cublas/`, while `KWJA_BACKEND=ort` needs `heads_fused.onnx` + `dep_type.onnx`. When both are present the former is used.

Optional — needed only by a specific route, safe to leave out:

- `models/word_encoder7.onnx.data` — the current graph references no external weights (measured: 0 references), and the release package deletes it.
- `models/char_deberta-v2-base-wwm.safetensors`, `models/word_deberta-v2-base.safetensors` — read only by `KWJA_BACKEND=candle`.
- `dicts/reading_vocab.txt` — no code reads it today; it is kept only to stay aligned with the upstream asset set (see `assets/SOURCE.md`).

### Three kinds of source

**1. What `fetch-assets.py` provisions automatically**

| Output | Step | Prerequisite |
| --- | --- | --- |
| `tokenizers/` (keeps the `snapshots/<hash>/` layout) | `--only tokenizers` | HuggingFace reachable, or `HF_ENDPOINT` pointing at a mirror |
| `ort/onnxruntime/capi/` | `--only ort` | `onnxruntime-gpu==1.23.2` installed in the current environment |
| `cuda/` (the 13 DLLs inference needs; the other 4 in `assets/` are unused and may be absent) | `--only cuda` | the current environment's torch is the `cu126` build; DLLs are copied from its `torch/lib` |
| `dicts/jumandic`, `dicts/jinf.json`, `dicts/e_basic_stem_suffix.json`, `dicts/reading_vocab.txt` | `--only dicts` | `kwja==2.6.0` installed (jinf arrives as its dependency) |
| `models/char_dynamic.onnx`, `models/word_encoder7.onnx` (with `.data`) | `--only models` | **a CUDA GPU is mandatory**: export goes through the `torch.onnx.export` dynamo path |

**2. What `fetch-assets.py` does not produce — place these yourself**

The export scripts behind them are not part of this repository:

- `models/heads_fused.onnx` (~72 MB) and `models/dep_type.onnx` (~9 MB): the 12-head fused graph and the dependency-type graph produced by the upstream export flow, opset 17, dynamic batch / token_seq / morph_seq.
- `models/word_heads.safetensors`, `models/word_tables.json`: head weights and constant tables exported from the upstream word module.
- `models/cublas/weights.bin` + `manifest.json`: packed from the initializers of `heads_fused.onnx` and `dep_type.onnx` (with LoRA deltas pre-folded), so it is tied to exactly those two graphs.
- `models/char_deberta-v2-base-wwm.safetensors`, `models/word_deberta-v2-base.safetensors`: ckpt conversions, needed only by the candle route.

Whether they come from a release package or from someone with a GPU export environment, dropping them at the paths above is all that is required — there is no registration or index step.

**3. What the release package trims**

`tools/package-release.cmd` runs `tools/slim-release.py` after copying, removing about 1.8 GB that inference never uses: `word_encoder7.onnx.data`, the two ckpt safetensors, `cufft64_11.dll`, `cusolver64_11.dll`, `curand64_10.dll`, `nvrtc64_120_0.alt.dll`. Their absence from a release package is expected and needs no repair.

### Where to put it: lookup order at runtime

- Asset root: explicit `--model-dir` > `assets/` in the current working directory > `assets/` walking up from the executable's directory; if none exists, the program errors out.
- `onnxruntime.dll`: `KWJA_ORT_DLL` > `assets/ort/onnxruntime/capi/onnxruntime.dll` walking up from the repo root > the same relative path walking up from the executable.
- CUDA runtime: the ORT side takes `KWJA_CUDA_DLL_DIR` > `assets/cuda` walking up; the cuBLAS head side takes `KWJA_TORCH_LIB` > `KWJA_CUDA_DLL_DIR` > `<exe dir>/assets/cuda` > `<models dir>/../cuda`. Both require `cudart64_12.dll`, `cublas64_12.dll`, `nvrtc64_120_0.dll` and `nvrtc-builtins64_126.dll` in that directory (NVRTC loads the builtins by bare file name when compiling kernels — see *Runtime DLLs*).

### Verification

```bash
python tools/fetch-assets.py --check   # checks the required files above; reads the disk only, downloads nothing
```

A non-zero exit code means files are still missing; the output lists each one together with the forward pass it affects. Then `cargo build --release` and run the minimal example once with `--device cuda` to confirm the CUDA EP really comes up: stderr prints `执行设备：GPU（active_providers：[..., "CUDAExecutionProvider", ...]）`. If it prints `CPU` instead, the CUDA runtime or ORT's CUDA provider is not wired correctly — revisit the `cuda/` and `ort/` rows under *Required files*.

## Output example

Running the minimal example from *Quick start* (CPU shape, about 1.4 s) prints the following to stdout:

```
# S-ID:c-0-1 kwja:2.6.0
* 1D
+ 1D <NE:DATE:今日><体言><時間>
今日 きょう 今日 名詞 6 時相名詞 10 * 0 * 0 "代表表記:今日/きょう カテゴリ:時間" <基本句-主辞>
は は は 助詞 9 副助詞 2 * 0 * 0 "代表表記:は/は"
* -1D
+ -1D <rel type="ガ" target="今日" sid="c-0-1" id="0"/><rel type="時間" target="今日" sid="c-0-1" id="0"/><用言:判><体言><時制:非過去><レベル:C><状態述語><敬語:丁寧表現><節-区切><節-主辞>
晴れ はれ 晴れ 名詞 6 普通名詞 1 * 0 * 0 "代表表記:晴れ/はれv 自他動詞:他:晴らす/はらす 反義:動詞:曇る/くもる 連用形名詞化:晴れる/はれる" <基本句-主辞><用言表記先頭><用言表記末尾>
です です だ 判定詞 4 * 0 判定詞 25 デス列基本形 27 "代表表記:だ/だ"
。 。 。 特殊 1 句点 1 * 0 * 0 "代表表記:。/。"
EOS
```

Format: the `# S-ID:` comment line marks a sentence and its id; `*` lines carry bunsetsu dependencies and `+` lines the base-phrase layer; morpheme lines list surface form, reading, lemma and features; `EOS` ends a sentence.

## Repository layout

The workspace is split into several crates without `mod.rs`:

| Path | Purpose |
| --- | --- |
| `crates/normalize` | NFKC and character-mapping normalization |
| `crates/tokenizer` | character-side and word-side tokenization |
| `crates/encoder` | backend abstraction for the neural forward (trait `Encoder`) |
| `crates/heads` | logits computation and argmax for the 13 output heads (CPU implementation), plus their GPU forward |
| `crates/pipeline` | orchestration: character stage → Juman++ text → windowing → word stage → KNP text |
| `cli/` | executable entry point (binary name `kwja-infer`) |
| `tests/` | cross-crate integration tests |
| `tools/` | asset provisioning, model-graph simplification, release packaging |
| `assets/` | models, ORT, CUDA runtime, dictionaries, tokenizers; about 5.2 GB, not in git |
| `_bench/` | benchmarks and experiment artifacts; not in git, excluded from build and tests |

## Architecture and forward pass

One structural difference from upstream: KWJA carries its analysis results in the object tree of rhoknp (bottom-up Morpheme → BasePhrase → Phrase → Clause → Sentence, plus Document), while this repository does without rhoknp and stays flat end to end — the KNP text is streamed out per chapter, and intermediate state lives in flat tables keyed by sid (windows, row tables, owner maps) with no object-tree modeling.

One full analysis runs the forward pass in three layers, executed differently.

| Layer | Computation | Weight format |
| --- | --- | --- |
| Encoder | DeBERTa forward, producing token- and word-level hidden states | ONNX (`char_dynamic.onnx` / `word_encoder7.onnx`) |
| 13 heads | classification, sequence labeling, dependency, coreference, discourse relations | custom binary (`models/cublas/`) or fused ONNX graphs |
| Tokenization | character and word segmentation | HuggingFace `tokenizer.json` |

ONNX is a model file format; ONNX Runtime (ORT) is the inference engine that executes it; cuBLAS is the matrix-math library from NVIDIA. The encoder loads the ONNX models via ORT and runs on CUDA; **the default path for the 13 heads goes through neither ONNX nor ORT** — it calls cuBLAS and hand-written CUDA kernels directly.

### Encoder

The encoder implementation is selected by `KWJA_BACKEND`; the two options are mutually exclusive.

| `KWJA_BACKEND` | Implementation | Device |
| --- | --- | --- |
| unset, `cublas`, `ort`, or anything else | ONNX Runtime (`crates/encoder/src/ort_backend/`) | decided by `--device`, GPU possible |
| `candle`, `rust` | pure-Rust candle (`crates/encoder/src/candle_backend/`) | CPU only |

`--device` only matters for the ORT backend. The candle backend is hard-wired to CPU in code; parallelism uses a shared rayon thread pool and does not fight the CPU EP of ORT for cores.

### The 13 heads

Which head implementation is used depends on where the encoder runs.

**Encoder on CUDA** — the head forward is decided by `KWJA_BACKEND`:

| `KWJA_BACKEND` | Implementation | Weights | Heads covered |
| --- | --- | --- | --- |
| unset or `cublas` | direct cuBLAS calls (`crates/heads/src/cublas_heads/`) | `assets/models/cublas/weights.bin` + `manifest.json` | all 13 |
| `ort` | ORT fused graphs (`crates/heads/src/gpu_heads/`) | `heads_fused.onnx` + `dep_type.onnx` | 12 heads fused, dependency types as a separate graph |

The first one is the default. Both paths do the same matrix multiplications and element-wise operations, and their classifications agree.

**Encoder on CPU** — heads run through the pure-Rust implementation in `crates/heads/src/forward/`, reading safetensors weights and splitting per-head tasks across rayon. This path needs neither ORT nor CUDA.

**Encoder on GPU with heads on CPU is not an allowed shape.** It does not error and the output is correct, only slow — easy to miss, so the program exits with an error in that shape; tests enforce it via `assert_device_shape()`.

## Performance

The figures below were measured on the development machine (RTX 4060 8GB, batch=4, cuBLAS heads + ORT CUDA encoder) on a test corpus of 59 chapters / 9,397 segments; expect variation with hardware and drivers:

- **Whole-book inference in 168–211 s** (round-to-round variation of about 20% on the same machine) — the Python reference implementation needs roughly 11–12 minutes for the same task, about a **3–4×** speedup.
- **Peak memory ~3.3 GB** — chapters are rendered and released in a streaming fashion, so memory stays flat during long runs instead of growing with text length.
## Runtime DLLs

Both ONNX Runtime and the CUDA runtime ship inside the repository and are loaded by absolute path at startup.

`onnxruntime.dll` is loaded explicitly via `ort::init_from(absolute path)` (the `load-dynamic` feature); it defaults to `assets/ort/onnxruntime/capi/onnxruntime.dll` and can be overridden with `KWJA_ORT_DLL`.

**Do not switch to import-time linking plus PATH**: Windows searches static imports in the order exe directory → System32 → PATH, so any older `onnxruntime.dll` in System32 would win over PATH; the absolute path is mandatory.

The CUDA runtime libraries (cudart64_12, cudnn64_9, cublas64_12, …) live in `assets/cuda/` and are preloaded in dependency order at startup; override with `KWJA_CUDA_DLL_DIR`. ORT resolves these dependencies inside the Rust process, not via `PATH`; `onnxruntime_providers_cuda.dll` sits next to the main DLL.

A failed preload only warns and does not abort — the price is a **silent fall back to CPU**: `active_providers` still lists CUDA while every node runs on the CPU (measured: a single char forward at seq=512 goes from about 25 ms to about 620 ms). Reading the device line on stderr is therefore not enough; `--device cuda` additionally asserts the provider list.

The cuBLAS head forward loads its own set: `cublas64_12.dll`, `cudart64_12.dll` and `nvrtc64_120_0.dll` from `KWJA_TORCH_LIB` (else `KWJA_CUDA_DLL_DIR`, else `<exe dir>/assets/cuda`, else `<models dir>/../cuda`), by absolute path. `nvrtc-builtins64_126.dll` must sit in the same directory — NVRTC looks it up by **bare file name** when compiling kernels and ignores the absolute path, so it is pinned into the process first.

## Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `KWJA_BACKEND` | selects the encoder implementation; when the encoder runs on CUDA it also selects the head forward. Values: see *Architecture and forward pass* | `cublas` |
| `KWJA_ORT_DLL` | path to onnxruntime.dll | `assets/ort/onnxruntime/capi/onnxruntime.dll` |
| `KWJA_CUDA_DLL_DIR` | CUDA runtime directory | `assets/cuda` |
| `KWJA_TORCH_LIB` | CUDA runtime directory for the cuBLAS head forward (takes precedence over `KWJA_CUDA_DLL_DIR`) | unset; follows `KWJA_CUDA_DLL_DIR` and the walk-up rules |
| `KWJA_TIMING` | if set to any value, prints per-stage timings | off |
| `KWJA_HF_HUB` | HuggingFace cache directory for the candle backend | required for the candle route |
| `KWJA_CHAR_CKPT` / `KWJA_WORD_CKPT` | override paths of the char/word safetensors weights for the candle backend | corresponding files in `assets/models/` |
| `KWJA_DEVICE` | tests only: `cuda` / `cpu`, selects which shape is asserted | `cuda` |
| `KWJA_ONNX_DIR` | tests only: model directory | `assets/models` |

## Testing

```bash
cargo test --workspace                                  # unit and structural tests, ~20 s
cargo test --release --test aozora_corpus -- --ignored   # public-domain corpus, 11 chapters, ~3 min, GPU required
```

The test corpus is fixed at `crates/pipeline/tests/corpus-aozora/` (11 chapters of *I Am a Cat* from Aozora Bunko — public domain, so it can ship with the repo); to swap the corpus, change the corpus path in `tests/aozora_corpus.rs`.

`tests/aozora_corpus.rs` checks that the whole pipeline runs, that the output structure is legal, and that device shapes are correct. It does not check numerical equivalence with upstream KWJA (the Python implementation) — **equivalence requires reference output you provide yourself; this repository ships no baseline**. The 11-chapter round is `#[ignore]`d by default because it only proves that nothing crashes and all fields are present.

## Assets and third-party components

This repository contains code only. `assets/` totals about 5.2 GB and is not in git; provenance and versions are recorded per directory in [assets/SOURCE.md](assets/SOURCE.md):

| Directory | Size | Source |
| --- | --- | --- |
| `models/` | 2.6 GB | exported and converted by this project from HuggingFace `ku-nlp/kwja-checkpoints` `v2.4` |
| `cuda/` | 2.1 GB (17 DLLs) | `torch/lib/` from the torch `cu126` wheel |
| `ort/` | 389 MB | `onnxruntime-gpu==1.23.2` wheel |
| `dicts/` | 83 MB | `resource/jumandic` bundled with the `kwja` package |
| `tokenizers/` | 3.2 MB | HuggingFace `ku-nlp/deberta-v2-base-japanese(-char-wwm)` |

Provisioning steps, the required-file checklist and the verification command live in [Provisioning assets](#provisioning-assets) above; this section records provenance only. Two prerequisites bear repeating: exporting `models` needs a CUDA GPU (`torch.onnx.export` uses the dynamo path, and the head modules require parameters and buffers on the same device, so pure-CPU export does not work), and `cuda` copies `torch/lib` from the current Python environment, which must be the cu126 build — a CPU-only torch would copy a pile of unusable files. The safetensors weights and `cublas/weights.bin` in `models/` are converted and packed from upstream ckpt weights; the conversion scripts are not part of this repository.

## License

The code of this repository is released under the [MIT](LICENSE) license. Upstream KWJA is likewise MIT (Copyright (c) 2022 Kyoto University); the JUMAN dictionary (jumandic) distributed with the package comes from the `kwja` 2.6.0 package under the same notice. Model weights are converted from [ku-nlp/kwja-checkpoints](https://huggingface.co/ku-nlp/kwja-checkpoints) `v2.4`, whose base model [deberta-v2-base-japanese](https://huggingface.co/ku-nlp/deberta-v2-base-japanese) (including char-wwm) is CC-BY-SA-4.0, so the weights and tokenizer assets are shared with attribution under CC-BY-SA-4.0; the kwja-checkpoints repository itself carries no license declaration. Third-party components: ONNX Runtime (MIT), PyTorch (BSD-3), CUDA/cuDNN runtime libraries (NVIDIA license terms). See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for the itemized notices.

## Acknowledgements and citation

KWJA is developed by the ku-nlp laboratory at Kyoto University and the Kawahara laboratory at Waseda University. If this repository helps your research, please also cite the upstream paper:

```bibtex
@InProceedings{Ueda2023a,
  author    = {Nobuhiro Ueda and Kazumasa Omura and Takashi Kodama and Hirokazu Kiyomaru and Yugo Murawaki and Daisuke Kawahara and Sadao Kurohashi},
  title     = {KWJA: A Unified Japanese Analyzer Based on Foundation Models},
  booktitle = {Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics: System Demonstrations},
  year      = {2023},
  address   = {Toronto, Canada},
}
```
