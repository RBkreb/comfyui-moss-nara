# comfyui-moss-nara

**MOSS-Image** 适配器推理节点：NaRA + SORA

loha / lokr / lora × DoRA × SORA 组合的自动识别加载。


## 安装
```bash
cd Comfyui/custom_nodes
git clone https://github.com/RBkreb/comfyui-moss-nara.git
```
重启comfyui
## 节点

| 节点 | 作用 |
|------|------|
| **Adapter Loader (MOSS-Image, NaRA auto)** | 自动识别适配器类型：含 `nara_hyper.*` **或** SORA 权重为动态路径；其余普通 lora/loha/lokr 为 ComfyUI 原生加载路径 |
| **NaRA KSampler (MOSS-Image)** | 原生标准 KSampler 的等价物。上游模型含 NaRA 时以每步 sigma 计算超网络；不含 NaRA 时行为与原生 KSampler 一致 |
| **NaRA KSampler Advanced (MOSS-Image)** | 原生高级 KSampler 的等价物。上游模型含 NaRA 时以每步 sigma 计算超网络；不含 NaRA 时行为与原生 KSamplerAdvanced 一致 |
| **Fast Mode (MOSS-Image, fused epilogue)** | 采样加速开关：DoRA/NaRA 的 delta 通过 `addmm` 累加进层输出。adapter 额外开销约减半；精度损失约 bf16 ulp 级 |
| **Adapter Bake (MOSS-Image, fixed sigma)** |  固定 NaRA sigma 制成普通适配器：核心折入 up 因子，DoRA 幅度换算为 ComfyUI 的归一化语义。**SORA 无法兼容**，会逐层告警并丢弃 SORA 分量 |

用法：`Moss Loader -> Adapter Loader -> NaRA KSampler`；需要提速时在 Adapter Loader 与采样器之间插入 `Fast Mode`。

## 环境
- **ComfyUI ≥ v0.42.0**

## 说明

- `strength_model` 与 LoRA strength 一致；DoRA 的 multiplier 插值与 trainer 相同。
- **FLowRA 混合秩**：超网络按最大秩重建；每层及 fused qkv 切片读取核心的前 r×r 子块；DoRA 范数按逐层 `alpha/rank` 缩放。
- **SORA 参数**（`sora_C` / `sora_D` / `sora_diag` / `sora_s_p0`）与 factor 张量分开解析。文件带 SORA 但无 `nara_hyper.*`走动态路径，此时 C(σ)=I：Pre-Diag / Post-Ortho 只读 base 输出与 rank 因子。
- **Fast Mode** 只影响 NaRA bypass 适配器路径；SORA 与 LoHa/LoKr 变体无影响。

## 量化底座（int8 / fp8 / nvfp4）

使用 Adapter Loader 的 `mode` 来控制动态路径：

| mode | 做法 | 何时用 |
|------|------|--------|
| `patch` | `add_patches`，ComfyUI 每次 cast 重算 `W'` | 量化底座 |
| `bypass` | 替换层 forward，delta 位于层输出 | 原精度底座；SORA |
| `auto` | 量化底座 → `patch`；否则 → `bypass`；带 SORA → `bypass` | 默认 |

分辨率本身较高时（如 在8GB 卡使用 12MP 二采）无论如何都会显存溢出，建议不使用或降低分辨率。

## 自检脚本

| 脚本 | 检查 |
|------|------|
| `scripts/check_plugin_sora.py` | SORA 公式对 fp64 参考实现（Post-Ortho / Pre-Diag / 组合 / m=0 / s_p0 上界 / 键分离） |
| `scripts/check_plugin_file.py [file]` | 真实导出文件的解析：超网络重建、变体识别、SORA 键无泄漏 |
| `scripts/check_plugin_vs_trainer.py` | 插件 bypass 路径对 **trainer 前向**逐层比对 |
| `scripts/check_plugin_lora_prediag.py` | 纯 LoRA + Pre-Diag（无超网络，C(σ)=I）对 trainer 前向比对，并验证 Pre-Diag 未被静默丢弃 |
| `scripts/check_weight_patch_math.py` | 权重补丁路线对 bypass 尾项的 fp64 参考（lora/loha/lokr × 超网络 × DoRA 两条轴，含 comfy prefetch 的重建契约） |
| `scripts/check_mixed_rank.py` | FLowRA 混合秩：spec 重建取最大秩；bypass / 权重补丁 / bake 在 fused 异秩切片上对 fp64 参考 |
| `scripts/check_loader_end_to_end.py [file]` |  Loader 的路由 + 一次 bypass 前向；确认 `sora_diag` 全部保留 |
| `scripts/check_loader_device.py` | **需要 GPU**：底座位于 cuda、SORA 张量位于 CPU 进行单次 bypass 前向 |

## 示例
[DoRA+NaRA](https://huggingface.co/RBXLSP/TextureLux-DoRAN)
[Pre-diag](https://huggingface.co/RBXLSP/RigidFrontier-SORA)
[MossTrainer](https://github.com/RBkreb/KohakuMossTrainer)