# 编译选项

BiShengIR编译器通过一系列命令行编译选项控制编译流程、功能开关、优化策略与目标硬件适配，下文分类说明各选项具体配置规则与参数含义。

## BiShengIR功能控制选项

**适用产品**：

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2系列产品</term>
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>
<!-- end id3 -->

| 选项名 | 描述 | 类型 | 默认值 |
|--------|------|------|--------|
| --enable-triton-kernel-compile | 启用Triton内核编译功能 | bool | false |
| --enable-torch-compile | 启用Torch-MLIR编译功能（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false（仅在定义`BISHENGIR_ENABLE_TORCH_CONVERSIONS`编译宏时提供该选项） |
| --enable-hivm-compile | 启用BiShengHIR HIVM编译功能 | bool | true |
| --use-pipeline-version | 选择 HIVM 编译流水线：`0` 使用目标平台的默认版本，`1` 选择 V1，`2` 选择 V2。V2 仅支持 Ascend 960 系列设备。在 Ascend 950 系列设备上，请省略此选项以使用目标平台的默认版本。 | int | 0 |
| --enable-bin-relocation | 在 Ascend 950 上，设为 `false` 可生成供后续链接的可重定位设备目标文件。默认执行最终设备链接。 | bool | true |
| --enable-hfusion-compile | 启用BiShengHIR HFusion编译功能 | bool | false |
| --enable-symbol-analysis | 启用符号分析功能（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false |
| --enable-multi-kernel | 关闭时计算图必须融合为单个内核；开启时支持外提生成多个内核（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false |
| --enable-manage-host-resources | 启用主机函数的资源管理功能（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false |
| --ensure-no-implicit-broadcast | 是否确保不存在隐式广播语义。若存在动态维度到动态维度的广播，将触发运行时错误（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false（仅在定义`BISHENGIR_ENABLE_TORCH_CONVERSIONS`编译宏时提供该选项） |
| --enable-hivm-graph-sync-solver | 使用HIVM计算图同步求解器替代同步注入机制 | bool | true |
| --disable-auto-cv-work-space-manage | 需与`disableAutoInjectBlockSync`选项搭配使用（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false |
| --disable-hivm-auto-inject-sync | 禁用核内自动注入同步操作 | bool | false |
| --disable-hivm-tensor-compile | 禁用BiShengHIR HIVM张量编译功能（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false |

## BiShengIR通用优化选项

**适用产品**：

<!-- npu="950" id4 -->
- <term>Ascend 950PR&950DT系列产品</term>
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2系列产品</term>
<!-- end id5 -->
<!-- npu="A3" id6 -->
- <term>Atlas A3系列产品</term>
<!-- end id6 -->

| 选项名 | 描述 | 类型 | 默认值 |
|--------|------|------|--------|
| --enable-auto-multi-buffer | 自动多缓冲优化总开关，详见[多缓冲](../developer_guide/features/multi_buffer.md) | bool | true |
| --enable-tuning-mode | 启用调优模式，内存规划失败时不会重试多次编译 | bool | false |
| --block-dim=\<uint> | 指定使用的块数量 | unsigned | 1 |
| --limit-auto-multi-buffer-only-for-local-buffer | **已废弃，将在BiShengIR 1.4.0移除**。开启自动多缓冲后，限定该优化仅对片上本地缓冲区（UB、L1、L0C）生效，即跳过GM Workspace的多缓冲；等价于将`--multibuffer-mode`的`gm`置为1。仅对核类型为MIX的函数生效 | bool | false |

## BiShengIR HFusion优化选项

**适用产品**：

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>
<!-- end id7 -->
<!-- npu="910b" id8 -->
- <term>Atlas A2系列产品</term>
<!-- end id8 -->
<!-- npu="A3" id9 -->
- <term>Atlas A3系列产品</term>
<!-- end id9 -->

| 选项名 | 描述 | 类型 | 默认值 |
|--------|------|------|--------|
| --enable-deterministic-computing | 开启时计算结果具备确定性；关闭时将启用额外优化以提升性能（例如将规约操作绑定到多个核心执行），但计算结果将不具备确定性（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | true |
| --enable-ops-reorder | 在优化流水线中启用算子重排优化 | bool | true |
| --hfusion-max-horizontal-fusion-size=\<int> | 水平融合的最大尝试次数（默认无限制）（仅支持Atlas A2系列产品、Atlas A3系列产品） | int32_t | -1 |
| --hfusion-max-buffer-count-tuning=\<long> | HFusion自动调度中的最大缓冲区数量调优阈值（仅支持Atlas A2系列产品、Atlas A3系列产品） | int64_t | 0 |
| --cube-tiling-tuning=\<long> | HFusion自动调度中的Cube分块尺寸调优参数（仅支持Atlas A2系列产品、Atlas A3系列产品） | list int64_t | "" |
| --enable-hfusion-count-buffer-dma-opt | 开启后，DMA操作使用的缓冲区不会被向量运算复用（仅支持Atlas A2系列产品、Atlas A3系列产品） | bool | false |

## BiShengIR HIVM优化选项

**适用产品**：

<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>
<!-- end id10 -->
<!-- npu="910b" id11 -->
- <term>Atlas A2系列产品</term>
<!-- end id11 -->
<!-- npu="A3" id12 -->
- <term>Atlas A3系列产品</term>
<!-- end id12 -->

| 选项名 | 描述 | 类型 | 默认值 |
|--------|------|------|--------|
| --multibuffer-mode=\<value> | 按内存层次指定多缓冲数量。语法为`[(gm, N), (l1, N), (l0c, N), (ub, N)]`：`N>1`表示该层开启多缓冲并以N为物理槽位数，`N=1`表示该层关闭多缓冲，`N=0`为非法配置、编译报错；四个层次必须齐全，层次名大小写不敏感。非空时覆盖全部三个`limit`类选项；其中`gm>1`还会覆盖`--set-workspace-multibuffer` | std::string | 空（沿用旧`limit`逻辑与平台默认值：Ascend 950PR&950DT系列产品为`[(gm, 2), (l1, 2), (l0c, 1), (ub, 2)]`；Atlas A3系列产品、Atlas A2系列产品为`[(gm, 4), (l1, 2), (l0c, 1), (ub, 1)]`） |
| --set-workspace-multibuffer=\<uint> | 指定GM Workspace的多缓冲数量；显式指定`--multibuffer-mode`且`gm>1`时，该值被`--multibuffer-mode`的`gm`覆盖 | unsigned | Ascend 950PR&950DT系列产品为2；Atlas A3系列产品、Atlas A2系列产品为4 |
| --limit-auto-multi-buffer-of-local-buffer=\<value> | **已废弃，将在BiShengIR 1.4.0移除**。开启自动多缓冲后，限定本地缓冲区的多缓冲范围。`no-l0c`等价于`--multibuffer-mode`的`l0c=1`；`no-limit`等价于`l0c>1` | enum | no-l0c |
| --limit-auto-multi-buffer-buffer=\<value> | **已废弃，将在BiShengIR 1.4.0移除**。开启自动多缓冲后，限定MIX算子中多缓冲的作用侧。`only-cube`等价于`--multibuffer-mode`的`ub=1`；`only-vector`等价于`l1=1`且`l0c=1`；`no-limit`表示不做限制 | enum | Ascend 950PR&950DT系列产品为`no-limit`；Atlas A3系列产品、Atlas A2系列产品为`only-cube` |

## BiShengIR目标平台选项

编译选项格式为`--target=Ascend<Name>`，用于指定MLIR编译的目标硬件平台。其中`<Name>`为占位符，需根据实际AI处理器型号，通过对应的查询命令获取具体取值。

AI处理器型号及对应查询方式如下：

<!-- npu="950,A3,910b" id13 -->
**方式一：通过`npu-smi info -t board -i <id> -c <chip_id>`命令查询**

**适用产品**：

- <term>Ascend 950PR&950DT系列产品</term>
- <term>Atlas A2系列产品</term>
- <term>Atlas A3系列产品</term>

在安装AI处理器的服务器上执行该命令，获取**Chip Name**和**NPU Name**信息，实际配置值为`<Chip Name>_<NPU Name>`。示例：若Chip Name为`Ascendxxx`、NPU Name为`yyy`，则配置值为`Ascendxxx_yyy`。

命令参数说明：

- `id`：设备ID，通过`npu-smi info -l`命令查询得到的NPU ID即为设备ID。
- `chip_id`：芯片ID，通过`npu-smi info -m`命令查询得到的Chip ID即为芯片ID。
<!-- end id13 -->

<!-- npu="910b" id14 -->
**方式二：通过`npu-smi info`命令查询**

**适用产品**：

- <term>Atlas A2系列产品</term>

在安装AI处理器的服务器上执行该命令，查询得到`<Name>`的对应取值，完整配置值为`Ascend<Name>`。示例：若`<Name>`取值为`xxx`，则配置值为`Ascendxxx`。
<!-- end id14 -->
