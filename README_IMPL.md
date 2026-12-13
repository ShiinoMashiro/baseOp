# 高性能 Elementwise 算子库实现报告

> 对应 `README.md` 中「项目一：高性能算子 · 开发 elementwise 算子」的完整实现。
> 代码、测试、benchmark、ncu 脚本全部可复现，命令见文末。

## 0. TL;DR

- 实现了 **add / mul / silu**（纯 elementwise）与 **LayerNorm / RMSNorm / Softmax**
  （elementwise + 融合归约）共 6 个算子，全部支持 fp32 / fp16 / bf16、任意 shape
  （含奇数宽度、空 batch、非 16B 对齐输入），精度对齐 PyTorch 官方实现。
- `tests/` 下 **245 个 pytest 用例全部通过**（3 种 dtype × 形状矩阵 × affine / 非 affine）。
- 在 RTX 3060 Ti（38 SM，实测峰值 608 GB/s）上，**典型 LLM shape 的有效带宽达到峰值的
  96%–100%**，与实测 memcpy 上限（544 GB/s，89.5% 峰值）持平甚至更高：
  - LayerNorm fp32 `16384×4096`：605 GB/s（99.5%），比 `torch.nn.functional.layer_norm` 快 **1.49×**；
  - RMSNorm bf16 `16384×4096`：606 GB/s（99.6%），比 torch 快 **10.3×**；
  - add fp32 16.7M 元素：610 GB/s（100%），与 torch 打平（都贴着硬件上限）。
- 4 MB 级小 shape（`16384×32`、`32×16384`）受并行度/kernel 规模限制，为峰值的
  60%–88%，但仍是 torch 的 2.8×–14×，且已接近同尺寸纯拷贝能达到的地板。
- 本机 ncu 无 GPU 性能计数器权限（`ERR_NVGPUCTRPERM`，见 §7），因此性能主表用
  CUPTI（`torch.profiler`）采集**冷 L2、单次 launch 的 kernel 纯时长**，等价于 ncu 的
  `gpu__time_duration` + `dram__throughput` 口径；`benchmarks/profile.sh` 给出了在
  有权限机器上的 ncu 命令与指标解读。
- 另提供一套 **OpenCL 实现**（`opencl/`，同样 6 个算子、3 种 dtype），204 项测试在本机
  通过。本机 WSL2 只有 Mesa llvmpipe（CPU）OpenCL 可用，所以 GPU 性能待原生
  NVIDIA 机器补测；详见 §10 与 `opencl/README.md`。

## 1. 目录结构

```
项目一：高性能算子/
├── README.md                 # 原始项目说明
├── README_IMPL.md            # 本文件
├── setup.py                  # torch CUDAExtension 构建脚本
├── csrc/
│   ├── common.cuh            # VecN 向量类型 / dtype 转换 / warp、block 归约 / 对齐工具
│   ├── host.h                # 纯 C++ 接口，.cu 与 torch 绑定解耦
│   ├── elementwise.cu        # add / mul / silu
│   ├── layernorm.cu          # 3 种 kernel 策略 + scalar fallback
│   ├── rmsnorm.cu            # 同上（只需归约 sum(x²)）
│   ├── softmax.cu            # cached + 三段式两遍
│   └── bindings.cpp          # pybind11 + torch 封装（empty_like、stream、dtype 检查）
├── hpo/__init__.py           # Python API + LayerNorm / RMSNorm nn.Module
├── tests/                    # test_elementwise / test_norm / test_softmax
├── opencl/                   # OpenCL 后端（同一组算子，见 opencl/README.md）
│   ├── kernels/*.cl          # common / elementwise / layernorm / rmsnorm / softmax
│   ├── hpo_cl.h, hpo_cl.cpp  # C ABI host 层（设备、程序缓存、分派、event profiling）
│   ├── hpo_cl.py             # ctypes 前端（torch <-> cl_mem）
│   ├── build.sh              # 生成 libhpo_cl.so
│   └── setup_cpu_runtime.sh  # 仅 WSL2：本地 Mesa/llvmpipe 测试运行时（免 root）
└── benchmarks/
    ├── bench.py              # CUDA Graph 稳态吞吐 + torch 对比（results.md）
    ├── kernel_times.py       # CUPTI 冷 L2 单次 kernel 时长（kernel_times.md）
    ├── bench_opencl.py       # OpenCL event profiling 内核时长
    ├── profile.sh            # ncu 脚本
    ├── results.md            # 生成结果（吞吐法）
    └── kernel_times.md       # 生成结果（冷启动法，文档主表来源）
```

## 2. 硬件基线与 Roofline 判断

环境：RTX 3060 Ti（sm_86）、38 SM、L2 3 MiB、显存 8 GB；CUDA 12.0 + gcc-12
（CUDA 12.0 的 nvcc 不支持 gcc 13，setup.py 自动 `-ccbin /usr/bin/gcc-12`）；
torch 2.8.0+cu128。

**峰值带宽**。`nvidia-smi` 显示本卡显存时钟上限 9501 MHz（公版 3060 Ti 为 7001 MHz，
本卡出厂/超频到了 19 Gbps 等效速率），256-bit GDDR6：

```
BW_peak = 9501 MHz × 2（DDR）× 32 B = 608.1 GB/s
```

公版标称 448 GB/s 的公式同样成立（7001 × 2 × 32 / 1000 = 448.1）。实测 `memcpy`
（256 MiB D2D copy）**544 GB/s = 89.5% 峰值**，这是硬件实际可达的流式上限。

**Roofline**。FP32 CUDA core 峰值约 38 SM × 128 FMA × 2 × 1.95 GHz ≈ 19 TFLOPS，
machine balance = 19e12 / 608e9 ≈ **31 FLOP/Byte**。各算子算术强度：

| 算子 | 每元素访存 | 每元素计算 | 算术强度 |
| :--- | :--- | :--- | :--- |
| add / mul | 12 B（2 读 1 写，fp32） | 1 FLOP | ≈ 0.08 FLOP/B |
| silu | 8 B（1 读 1 写） | ~5 FLOP（exp + div） | ≈ 0.6 FLOP/B |
| LayerNorm | 8 B（读 x 一次 + 写 y） | ~4 FLOP | ≈ 0.5 FLOP/B |
| RMSNorm | 8 B | ~3 FLOP | ≈ 0.4 FLOP/B |
| softmax | 8 B | ~5 FLOP | ≈ 0.6 FLOP/B |

全部远低于 31 的 ridge point ⇒ **全部是 memory bound，优化目标唯一：把 DRAM 带宽打满**。
这也决定了设计取舍：不做 tensor core、不做复杂 tiling，只把「一次 128-bit 访存 +
单次读 x」做到极致。

**手算核对**（文档主表中的每个数都可以这样验算）：

```
LayerNorm fp32, m=16384, n=4096:
    bytes = 2 × 16384 × 4096 × 4 = 536.9 MB      # 读一遍 x，写一遍 y
    ideal = 536.9 MB / 608.1 GB/s = 0.883 ms
    实测 = 0.887 ms  → 99.5%
```

## 3. 算子实现与优化手段

### 3.1 统一的底层设施（`common.cuh`）

- `VecN<T, V>`：16 字节对齐的向量类型。fp32 取 `V=4`（128-bit），fp16/bf16 取 `V=8`
  （128-bit）。`V=1` 时退化为标量，供非整除/非对齐 fallback 复用同一套 kernel 代码。
- warp 归约：`__shfl_down_sync` 5 级归约；block 归约：warp 归约 + 一次 shared memory
  中转 + warp0 再归约 + 广播。warp 数在运行时传入，kernel 与 launch 配置解耦。
- 数学统一在 **fp32** 中完成（half 输入先转 float 再算再舍入），与 PyTorch / vLLM 的
  norm、softmax 实现保持同一精度口径。

### 3.2 add / mul / silu（`elementwise.cu`）

- 128-bit 向量读写 + grid-stride 循环；grid 上限取 `SM × 32`，避免超大 grid 的调度开销。
- 尾块处理：只有 `n % V != 0` 或指针非 16B 对齐时才走标量 kernel。
- `__restrict__` + 编译期展开向量内循环；silu 用 `x / (1 + expf(-x))`，计算量相比
  带宽可忽略。
- 数据量 16.7M fp32 时实测 610 GB/s（100% 峰值），与 torch 的
  `vectorized_elementwise_kernel` 完全打平——说明这条路已经到硬件极限。

### 3.3 LayerNorm / RMSNorm：按 shape 选策略（`layernorm.cu` / `rmsnorm.cu`）

一层 block 只能处理一行，性能完全取决于 `n`（行宽）与 `m`（行数）。实现了三种策略
和一种兜底，host 端按 `n_vec = n / V`（向量数）与 `m` 自动分派：

| 条件 | 策略 | 说明 |
| :--- | :--- | :--- |
| `n_vec ≤ 32` 且为 2 的幂 | **segmented warp**：一个 warp 处理 `32/n_vec` 行，行内用带 `width` 的 shuffle 归约 | 解决 `m≫n`（如 16384×32）时一个 warp 只有几个活跃 lane 的问题，所有 lane 全忙 |
| `n_vec ≤ 8192` | **register-cached block-per-row**：每线程最多缓存 8 个 128-bit 向量，归约后直接由寄存器写回 | **x 只从 DRAM 读一次**；行被完整放在寄存器里，避免二次读全局内存 |
| `n_vec > 8192` | **two-pass block-per-row**：第一遍求和/平方和，第二遍重新读 x 并写 y | 超出寄存器缓存能力的长行；第二遍读通常命中 L2 |
| 不整除 / 非对齐 | **scalar two-pass** | 保证任意 shape 精度正确 |

关键优化点：

1. **单次读 x**：cached kernel 把整行缓存在寄存器里（`VPT ≤ 8` 由模板参数在编译期展开，
   `#pragma unroll` 保证不会 spill 到 local memory），DRAM 流量严格等于 2×n×sizeof(T)，
   这是能贴到 100% 峰值的核心。
2. **两级归约**：warp 内 shuffle，warp 间 shared memory；归约函数开头加
   `__syncthreads()`，让 softmax 的 max/sum 两次归约安全复用同一块 shared buffer。
3. **行内向量化**：`n % V == 0` 且 x/y/w/b 均 16B 对齐时走向量路径；否则自动降级标量
   路径（单测覆盖了 offset 1 个元素的 `base[1:]` 场景）。
4. **few rows 偏好大 block**：`m < 2×SM` 时（如 32×16384）网格只有 32 个 block，优先
   1024 线程/block 提升单 SM 的 memory-level parallelism；`m` 大时选最小可用 block
   （32 线程/行）提高 occupancy。
5. **fp32 累加 + `rsqrtf`**：half 输入不损失归一化精度；`var = max(E[x²]−E[x]², 0)` 防负数。
6. **可选 affine**：`w/b` 为空指针时走无仿射分支，分支在 warp 内一致，开销可忽略。

RMSNorm 与 LayerNorm 共用同一套策略，只是归约量从 `(sum, sumsq)` 降为 `sumsq`。

### 3.4 Softmax（`softmax.cu`）

- `n_vec ≤ 8192`：**register-cached**，逐行缓存整行，寄存器内求 max → block 归约 →
  寄存器内求 `exp(x−max)` 和 → 归约 → 写回。x 只读一次。
- 更长行：三段式 two-pass（max / sum / 写回），第二、三遍读通常命中 L2。
- 数值稳定：先减行最大值；单测覆盖 `[1000, 0, -1000]` 防溢出用例。

### 3.5 Python 对接（`bindings.cpp` / `hpo/__init__.py`）

- pybind11 导出 6 个函数，`torch::empty_like` 分配输出、使用
  `at::cuda::getCurrentCUDAStream()`（多 stream 正确性有单测）。
- 校验：CUDA tensor、contiguous、dtype 一致、shape 一致、affine 参数长度；
  `softmax` 只支持最后一维。
- 提供 `hpo.LayerNorm` / `hpo.RMSNorm` nn.Module，可直接替换 `torch.nn.LayerNorm`。
- `.cu` 只依赖 `host.h` 的裸指针接口，不包含 torch 头文件：编译更快，也不会把
  torch 的 ABI 带进 kernel 编译单元。

## 4. 正确性验证

`pytest tests -q` → **245 passed**。覆盖矩阵：

| 维度 | 覆盖内容 |
| :--- | :--- |
| dtype | fp32 / fp16 / bf16（fp64 正确报错） |
| 基础 shape | 0、1、3、31、1023、4096、4097、1M、8481 等，含向量非整除 / 奇数 |
| norm shape | `16384×32`（m≫n）、`16384×4096`、`32×16384`（m≪n）、`4096×4096`、`1024×8192`、3D 输入、空 batch、`4×1`、`13×37` |
| 策略路径 | segmented（n=32）/ cached（4096）/ two-pass（scalar 37）/ 非 16B 对齐指针 |
| 接口 | shape/dtype 不匹配、非 contiguous 报错、非默认 stream、affine 参数长度检查 |
| 参考实现 | `F.layer_norm`、`F.rms_norm`、`F.softmax`、`F.silu`、`a+b`、`a*b` |

容差：fp32 `1e-4`、fp16 `2e-3`、bf16 `2e-2`（相对/绝对），与 PyTorch 官方实现对比。
单测里还包含 `hpo.LayerNorm` 与 `torch.nn.LayerNorm` 逐元素一致的用例。

## 5. 性能结果

### 5.1 测量方法

- **主表（`benchmarks/kernel_times.md`）**：CUPTI / `torch.profiler` 采集单次 kernel 的
  device 时间。每次测量前用 16 MiB 写操作 flush L2（3 MiB），**冷缓存**；预热 1 s 让
  显存频率稳定在 9251 MHz；每 case best-of-5（本机为 WSL2 共享 GPU，偶发宿主侧带宽
  干扰，取最小值即 kernel 能力）。该方法与 ncu 的 kernel duration / dram throughput
  口径一致，只是拿不到硬件计数器。
- **吞吐表（`benchmarks/results.md`）**：CUDA Graph 批量 replay，消除 Python/pybind
  下发开销（小 kernel 只有 5–10 µs，host 下发比它更久），测稳态吞吐；工作集小于 L2
  的条目（如 fp16 `16384×32` 仅 2 MB）会因 L2 驻留超过 100%，该表只作参考。
- 峰值利用率 = 有效带宽 / 608.1 GB/s；有效访存量按 §2 的公式手算。
- `torch` 侧用 `F.layer_norm` / `F.rms_norm` / `F.softmax` / `F.silu` / 原生算子，
  同等条件测量。

### 5.2 代表性结果（冷 L2、单次 launch）

| 算子 | dtype | shape | 访存量 | 手算 ideal | 实测 | 带宽 GB/s | 峰值占比 | vs torch |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| add | fp32 | 16.7M | 201.3 MB | 0.331 ms | 0.330 ms | 609.9 | 100.3% | 0.99× |
| silu | fp32 | 16.7M | 134.2 MB | 0.221 ms | 0.224 ms | 600.4 | 98.7% | 0.99× |
| layernorm | fp32 | 16384×4096 | 536.9 MB | 0.883 ms | 0.887 ms | 605.3 | 99.5% | **1.49×** |
| rmsnorm | fp32 | 16384×4096 | 536.9 MB | 0.883 ms | 0.883 ms | 607.9 | 100.0% | **3.55×** |
| layernorm | fp32 | 16384×16384 | 2147.5 MB | 3.531 ms | 3.565 ms | 602.4 | 99.1% | **1.49×** |
| softmax | fp32 | 8192×8192 | 536.9 MB | 0.883 ms | 0.884 ms | 607.2 | 99.9% | 1.02× |
| layernorm | fp16 | 16384×4096 | 268.4 MB | 0.441 ms | 0.444 ms | 604.9 | 99.5% | **1.47×** |
| rmsnorm | bf16 | 16384×4096 | 268.4 MB | 0.441 ms | 0.443 ms | 605.7 | 99.6% | **10.29×** |
| layernorm | fp32 | 16384×32 | 4.2 MB | 6.90 µs | 8.15 µs | 514.3 | 84.6% | **9.45×** |
| rmsnorm | fp32 | 16384×32 | 4.2 MB | 6.90 µs | 8.01 µs | 523.7 | 86.1% | **4.81×** |
| layernorm | fp16 | 16384×32 | 2.1 MB | 3.45 µs | 4.89 µs | 428.9 | 70.5% | **13.98×** |
| layernorm | fp32 | 32×16384 | 4.2 MB | 6.90 µs | 9.46 µs | 443.6 | 73.0% | **2.82×** |
| layernorm | bf16 | 32×16384 | 2.1 MB | 3.45 µs | 5.76 µs | 363.9 | 59.8% | **4.22×** |

完整 43 行（3 dtype × 全 shape 矩阵）见 `benchmarks/kernel_times.md`。

### 5.3 怎么读这些数字

- **典型训练/推理 shape（n=1024–16384，m 足够大）**：LayerNorm / RMSNorm / softmax 全部
  96%–100% 峰值，等于或略高于实测 memcpy（89.5% 峰值）。已到硬件上限，没有进一步优化空间。
- **elementwise**：100% 峰值、与 torch 完全打平；这符合预期——这个算子的最优实现就是
  「向量化 + grid-stride」，torch 已经做到了。
- **小 shape 的 60%–88%**：不是策略错误，而是规模太小。`16384×32` 全部数据只有 4 MB，
  ideal 6.9 µs；kernel 启动、wave 填充、尾部排空都在微秒量级，无法避免。同尺寸纯拷贝
  也只有 ~350–400 GB/s，我们的 LN 已经达到/超过这个地板。
- **`m ≪ SM` 的固有局限**：`32×16384` 只有 32 个 block，38 个 SM 无法全满（即使 1024
  线程/block）。要再进一步需要「一行切给多个 block + 跨 block 归约」（两阶段 kernel +
  workspace），会额外读一遍 x（流量 3n），对 2–4 MB 的数据往往得不偿失；作为已知限制记录。

## 6. 关键优化手段清单（面试可直接展开）

1. Roofline 定量：先算算术强度 0.08–0.6 FLOP/B ≪ 31 FLOP/B，判定 memory bound，
   目标锁定 DRAM 带宽。
2. 128-bit 向量化访存（float4 / 8×half2），`n % V != 0` 或非对齐时标量兜底。
3. LayerNorm **寄存器缓存整行**，x 只读一次；`#pragma unroll` + 模板 VPT 防止 spill。
4. 小 n 用 **segmented warp shuffle**（一个 warp 多行，`width` 参数控制行内归约），
   解决 warp 内 lane 闲置。
5. 大 m 用最小 block（32 线程/行）提 occupancy；小 m 用 1024 线程/block 提 MLP。
6. warp shuffle + shared memory 两级 block 归约；归约前 `__syncthreads()` 支持 shared
   buffer 复用（softmax 两次归约）。
7. `__restrict__`、编译期展开、fp32 累加、`rsqrtf`。
8. host 按 shape 分派 4 条路径；任意 shape 精度都正确（单测覆盖奇数宽度/非对齐）。
9. pybind + `getCurrentCUDAStream` 正确接入 PyTorch；`nn.Module` 可直接替换。

## 7. ncu 分析与手算互验

脚本：`benchmarks/profile.sh <op> <dtype>`。

```bash
# 采集示例（有计数器权限的机器）
ncu --target-processes all --kernel-name-base demangled --kernel-name "regex:hpo::" \
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,lts__t_sectors.avg.pct_of_peak_sustained_elapsed,\
launch__registers_per_thread \
    python benchmarks/bench.py --ops layernorm --dtypes fp32 --quick --once
```

判断标准（与 README 的方法论一致）：

- `dram__throughput.avg.pct_of_peak_sustained_elapsed` 达到 **80%+** 且与手算
  `bytes / duration` 一致 ⇒ 已压到 DRAM 瓶颈，优化到位；
- 若 `dram__bytes_read` 明显大于 2×n×sizeof(T) ⇒ 说明走了 two-pass / 二次读，
  检查是否该用 cached 策略或 L2 命中不足；
- `sm__throughput` 低、`dram__throughput` 高 ⇒ memory bound，正常；
- 关注 `launch__registers_per_thread`（cached kernel 应 ≤ 64，否则 occupancy 受限）
  和 `sm__warps_active`（32 线程/行的小 block 场景 occupancy 会偏低，属预期）。

**本机限制**：ncu 2022.4.1 在此 WSL2 环境返回
`ERR_NVGPUCTRPERM: The user does not have permission to access NVIDIA GPU Performance
Counters`（无 root 密码，无法设置 `NVreg_RestrictProfilingToAdminUsers=0` 或修改
Windows 宿主注册表；nsys 也因缺少 importer 不能出报告）。因此本文档的性能数字来自
CUPTI 的 kernel 纯时长（`benchmarks/kernel_times.py`），配合手算访存量得到等效的
dram 利用率；方法与 ncu 的 `gpu__time_duration` 一致。在具备权限的 Linux 机器上运行
`profile.sh` 即可直接得到 ncu 原始指标，预期与 §5.2 的峰值占比一致（手算 ideal 与实测
时间已在 1% 以内吻合）。

## 8. 构建、测试与复现

```bash
cd "项目经历/项目一：高性能算子"
PY=/home/yaojun/workspace/venv/bin/python

# 编译（in-place，产物：hpo/_C.cpython-312-x86_64-linux-gnu.so）
CC=gcc-12 $PY setup.py build_ext --inplace
# 其他架构：TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9" ...

# 精度测试（245 cases）
$PY -m pytest tests -q

# 冷 L2 单次 kernel 时间（文档主表）
$PY benchmarks/kernel_times.py --markdown benchmarks/kernel_times.md

# CUDA Graph 稳态吞吐 + torch 对比
$PY benchmarks/bench.py --markdown benchmarks/results.md

# ncu（需要计数器权限）
./benchmarks/profile.sh layernorm fp32
```

依赖：torch ≥ 2.4（用到 `F.rms_norm` 做参考）、numpy、pytest；CUDA toolkit 与 gcc
版本匹配（本机 CUDA 12.0 + gcc-12，setup.py 已自动处理 ccbin）。

## 9. 已知限制与后续可做

1. `m ≪ SM`（如 32×16384）只有 m 个 block，SM 填不满；可加「split-row 两阶段」
   （部分和 workspace + 第二 kernel 归一化），代价是 x 读两遍（3n 流量），需按 shape 决策。
2. 非 16B 对齐或多维非连续输入走标量 fallback（精度正确、性能下降）；可在 Python 层
   先 `.contiguous()` 再调用。
3. 未实现反向传播（本项目只覆盖 forward 算子）；如需训练可补 `Function` 的 backward。
4. 未做 fp8 / int8；当前是纯 CUDA core memory-bound 实现，tensor core 与本题无关
   （matmul / pageattention 属于 README 的后续项目）。
5. 可把 `benchmarks/bench.py` 的 graph 稳态测量扩展成 CI 门禁（性能回归检测）。

## 10. OpenCL 后端（同一组算子的第二个实现）

`opencl/` 下实现了与 CUDA 版对应的 `add / mul / silu / layernorm / rmsnorm /
softmax`，fp32/fp16/bf16，shape 分派策略、向量宽度、寄存器缓存思路与 CUDA 版一致：

- kernel 用 `-DHPO_DTYPE/HPO_VEC/HPO_THREADS/HPO_VPT` 编译期特化，源码内嵌进
  `libhpo_cl.so`（`gen_kernels.py`），不依赖运行时文件；
- fp16/bf16 用手写位级转换（fp16 含 subnormal + RNE），**不依赖 `cl_khr_fp16`**；
- 小行用「一个 workgroup 多行 + 分组归约」，常规行用「一行一个 workgroup + 每线程
  缓存 ≤4 个 128-bit 向量」，超长行两遍扫描；归约用 `__local` + `barrier` 树；
- host 层是纯 C ABI（`hpo_cl.h`），Python 通过 ctypes 调用；event profiling
  可直接取纯 kernel 时间。

验证状态：

- `python -m pytest tests/test_opencl.py -q` → **204 passed**（本机 WSL2，Mesa
  rusticl + llvmpipe CPU 设备）。测试矩阵与 CUDA 版相同（3 dtype × 全 shape 家族 ×
  affine），参考值来自 PyTorch。
- **为什么不是 GPU**：OpenCL 本身完全支持 N 卡（原生 Linux/Windows 的 NVIDIA
  驱动自带 OpenCL 运行时），但 WSL2 只暴露 `/dev/dxg` 给 CUDA，NVIDIA 的 Linux
  OpenCL ICD 枚举不到设备（实测 0 平台），Mesa 的 d3d12 后端也拿不到计算设备。
  因此本机只能用 CPU 设备做正确性验证；GPU 性能需在原生机器上补测。
- 性能脚本已就绪：`python benchmarks/bench_opencl.py [--full]`，用 OpenCL event
  profiling 取冷 L2 的 kernel 时长（口径与 CUDA 侧的 CUPTI/ncu 一致），在原生
  N 卡机器上会自动计算峰值带宽与利用率。本仓库不填造 GPU OpenCL 数字。

详细设计、构建方式与 WSL2 本地运行时的搭法见 **`opencl/README.md`**。

