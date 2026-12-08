# Google TPU 与华为昇腾的 vLLM 路线及仓库

核对日期为 2026-12-08。产品定位和发布版本采用官方文档、仓库及 Release。源码行号对应下方列出的固定版本。权威章节对应 [TPU 131–135](../../20260903-vllm-ai-infra-research/13-tpu/) 和 [Ascend 101–105](../../20260903-vllm-ai-infra-research/10-ascend/)。

## 路线与仓库

星级表示在公开交付路径中的侧重程度。本次验证基于官方发布资料与静态源码。两条 TPU 路线各自面向一种模型前端，Google Cloud 以模型框架区分官方入口。[Google Cloud 推理栈](https://docs.cloud.google.com/tpu/docs/tpu-inference#choose_an_inference_stack)

| 平台与路线 | vLLM 插件仓库 | 执行与编译仓库 | 公开定位 |
| --- | --- | --- | --- |
| Google TPU · JAX | [vllm-project/tpu-inference](https://github.com/vllm-project/tpu-inference) 持有当前源码、Issue 和 PR。[vllm-project/vllm-jax](https://github.com/vllm-project/vllm-jax) 是迁移目标 | [jax-ml/jax](https://github.com/jax-ml/jax) → [openxla/xla](https://github.com/openxla/xla) / PJRT → `libtpu` | ★★★★★。JAX 模型入口，按输入形状分桶、预编译并复用 XLA executable。 |
| Google TPU · 原生 PyTorch | [vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu) | [google-pytorch/torch_tpu](https://github.com/google-pytorch/torch_tpu) → [openxla/xla](https://github.com/openxla/xla) / PJRT → `libtpu` | ★★★★★。PyTorch 模型推荐入口，复用 vLLM 的 PyTorch 模型实现，通过 `torch.compile(backend="tpu")` 接入 TorchTPU。部分定制算子采用 JAX/Pallas。 |
| 华为昇腾 · PyTorch + ACLGraph | [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | [Ascend/pytorch](https://github.com/Ascend/pytorch) 提供 `torch_npu` 和 `NPUGraph`，[Ascend/op-plugin](https://gitcode.com/Ascend/op-plugin) 提供算子适配，[cann/runtime](https://gitcode.com/cann/runtime) 和 [cann/driver](https://gitcode.com/cann/driver) 提供运行时与驱动。[Ascend/torchair](https://gitcode.com/Ascend/torchair) 含 `npugraph_ex`。 | ★★★★★。默认图执行主线，ACLGraph 在运行时捕获和重放。支持的编译配置可在捕获前做 FX 优化。关闭图后也可采用 Eager。 |
| 华为昇腾 · XliteGraph | [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) 的 `vllm_ascend/xlite/` | [openeuler/GVirt](https://atomgit.com/openeuler/GVirt) 的 `xlite/`，分发包为 [`xlite`](https://pypi.org/project/xlite/) | ★★☆☆☆。部分模型的可选图路径。超出 Xlite 预分配 token 预算的批次回到原生可调用对象，由 ACLGraph 执行。 |
| 华为昇腾 · MindSpore 生态 | [mindspore/vllm-mindspore](https://atomgit.com/mindspore/vllm-mindspore) | [MindSpore](https://github.com/mindspore-ai/mindspore) + [MindSpore Transformers](https://atomgit.com/mindspore/mindformers) + CANN | ★★☆☆☆。独立生态插件，遵循 MindSpore 发布的模型和版本组合。[官方安装与配套](https://www.mindspore.cn/vllm_mindspore/docs/en/master/getting_started/installation/installation.html) |

共用的 Serving、调度与插件契约入口为 [vllm-project/vllm](https://github.com/vllm-project/vllm)。Google 的旧版 `tpu-inference` 仍有通过 TorchAX 桥接 PyTorch 模型的实现。新部署的 PyTorch 入口是 `vllm-torchtpu`。[vLLM JAX 迁移说明](https://github.com/vllm-project/vllm-jax#readme) · [vLLM TorchTPU 架构](https://vllm.ai/blog/2026-10-20-vllm-torchtpu)

## PyTorch 设备后端

两边都用 PyTorch Dispatcher 的 `PrivateUse1` 扩展点。vLLM 插件负责接入 Serving 引擎，设备后端负责把 PyTorch 张量与算子接到硬件。

| 维度 | Google TPU | 华为昇腾 |
| --- | --- | --- |
| PyTorch 设备后端 | [TorchTPU](https://github.com/google-pytorch/torch_tpu)，包 `torch_tpu`，设备 `torch.device("tpu")` | [TorchNPU](https://github.com/Ascend/pytorch)，包 `torch_npu`，设备 `torch.device("npu")` |
| 固定源码注册入口 | `torch_tpu@d7a3c1cc` 的 `_loader.py:L256` 重命名 `PrivateUse1`，`L400` 用 `tpu` 初始化。[注册源码](https://github.com/google-pytorch/torch_tpu/blob/d7a3c1cc73a115376a058c7664986f5e34ca8362/src/torch_tpu/_loader.py#L251-L262) | `torch_npu@b262bae2` 的 `torch_npu/_init/registry/backend.py:L46-L49` 重命名 `PrivateUse1` 并注册 `torch.npu`。[注册源码](https://github.com/Ascend/pytorch/blob/b262bae21efdcccc31c28fbb96ed85c6020df943/torch_npu/_init/registry/backend.py#L46-L49) |
| 执行方式 | 默认 eager 逐算子异步调度。算子形成 `DeferredOp`，经 StableHLO / XLA 编译或命中缓存后交给 PJRT。`torch.compile(backend="tpu")` 接收 FX 图并编译执行。[执行模型](https://github.com/google-pytorch/torch_tpu/blob/d7a3c1cc73a115376a058c7664986f5e34ca8362/docs/torchtpu_execution_model.md) | Eager 的 ATen 算子经 `torch_npu` 和 OpPlugin 派发到 CANN 算子接口。vLLM 默认图路径通过 `torch.npu.NPUGraph` 捕获与重放，支持的编译配置使用 `npugraph_ex` 优化 FX 图。[OpPlugin](https://gitcode.com/Ascend/op-plugin) · [图模式指南](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/user_guide/feature_guide/graph_mode.html) |

Google 已用 TorchTPU 取代旧的 PyTorch/XLA（`torch_xla`）。OpenXLA 继续作为 TorchTPU 的底层编译器。[PyTorch/XLA 仓库](https://github.com/pytorch/xla) · [Google Cloud 官方说明](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu)

## 核对到的发布版本

| 插件 | 官方发布记录 | 配套依据 |
| --- | --- | --- |
| `tpu-inference` / vLLM JAX | [`v0.34.0`](https://github.com/vllm-project/tpu-inference/releases/tag/v0.34.0)，tag commit `6c818712b` | Release 列出的已验证 vLLM commit 为 `5ec99956ad`。 |
| `vllm-torchtpu` | [`v0.34.0`](https://github.com/vllm-project/vllm-torchtpu/releases/tag/v0.34.0)，tag commit `e2d75710b` | Release 配套 vLLM `v0.34.0`。 |
| `vllm-ascend` | 稳定版 [`v0.30.0.post1`](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post1)，tag commit `dd74d99`。候选版 [`v0.34.0rc1`](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1)，tag commit `f76408c` | 稳定版配套 vLLM `v0.30.0`，A2、A3、310P 和常规 A5 镜像使用 CANN `9.2.1`，A5 UBX 和 A5 PCIe 镜像另有配套。RC 配套 vLLM `v0.34.0` / CANN `9.3.0_20261128161700`，并迁移到 Model Runner V2。 |

## 固定源码与执行链路

- **JAX TPU**。本地 `tpu-inference@fd33800041510b957cd2da6199742cce2b5fd113`，`tpu_inference/models/common/model_loader.py:L645-L688` 分派 Flax NNX 和旧 TorchAX 模型路径。`tpu_inference/runner/compilation_manager.py:L165-L197` 用 `lower().compile()` 预编译，特定 lowering 失败时可延到 warmup。链路为 vLLM → TPU runner → JAX lowering / XLA → PJRT / `libtpu`。[模型入口](https://github.com/vllm-project/tpu-inference/blob/fd33800041510b957cd2da6199742cce2b5fd113/tpu_inference/models/common/model_loader.py#L645-L688) · [预编译实现](https://github.com/vllm-project/tpu-inference/blob/fd33800041510b957cd2da6199742cce2b5fd113/tpu_inference/runner/compilation_manager.py#L165-L197)
- **原生 PyTorch TPU**。插件按上游 `v0.34.0` 确认。底层本地 `torch_tpu@d7a3c1cc73a115376a058c7664986f5e34ca8362` 在 `src/torch_tpu/_internal/compile/__init__.py:L31` 注册 `tpu` 编译后端，`src/torch_tpu/_internal/compile/_backend.py:L721-L781` 定义 `TpuBackend` 及其调用入口。链路为 vLLM PyTorch 模型 → `vllm-torchtpu` → `torch_tpu` → XLA / PJRT → TPU。[插件版本](https://github.com/vllm-project/vllm-torchtpu/releases/tag/v0.34.0) · [后端注册](https://github.com/google-pytorch/torch_tpu/blob/d7a3c1cc73a115376a058c7664986f5e34ca8362/src/torch_tpu/_internal/compile/__init__.py#L31)
- **昇腾 ACLGraph**。本地 `vllm-ascend@3546357838389aa7201d9b44e234f831e98b2fd4` 在 `vllm_ascend/compilation/acl_graph.py:L187` 调 `torch.npu.graph` 捕获，`L266` 调 `replay()`。本地 `torch_npu@b262bae21efdcccc31c28fbb96ed85c6020df943` 在 `torch_npu/csrc/core/npu/NPUGraph.cpp:L392-L404` 通过 `AclmdlRIExecuteAsync` 提交。固定插件的 `vllm_ascend/compilation/compiler_interface.py:L149-L220` 优先导入 `npugraph_ex`，保留 TorchAir 兼容分支。官方 RC 图指南也分别说明 FX 优化和运行时重放的职责。[捕获与重放](https://github.com/vllm-project/vllm-ascend/blob/3546357838389aa7201d9b44e234f831e98b2fd4/vllm_ascend/compilation/acl_graph.py#L187-L266) · [RC 图模式指南](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/user_guide/feature_guide/graph_mode.html)
- **昇腾 XliteGraph**。固定插件在 `vllm_ascend/xlite/xlite.py:L716-L756` 构造 `xlite` runtime 和张量池，`L784-L868` 展示 forward 分流。当前官方文档以预分配 token 预算说明分流，具体条件随版本演进。[固定插件的分流实现](https://github.com/vllm-project/vllm-ascend/blob/3546357838389aa7201d9b44e234f831e98b2fd4/vllm_ascend/xlite/xlite.py#L784-L868) · [Xlite 源码目录](https://gitcode.com/openeuler/GVirt/blob/master/xlite/README.md) · [当前使用指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html#using-xlitegraph)

TPU `libtpu` 的内部调度，以及公开 CANN Runtime / Driver 源码之外的固件内部实现，标记为 `UNKNOWN`。图模式可用性受模型、Attention 后端、设备与发行版本约束。本次证据范围为 `SOURCE_IMPLEMENTED × STATIC_REVIEWED` 和官方 `RELEASE_CONTRACT`，物理卡数值与吞吐未测。
