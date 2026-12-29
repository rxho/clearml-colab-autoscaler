# 原生 TPU

Colab TPU v5e 和 v6e 运行时是独立层级：`V5E1` 和 `V6E1`。它们有独立的队列、独立的 worker-id 资源和独立的上限，不与 GPU 层级共用队列。

## 队列

```yaml
pools:
  - name: gpu-high
    queues: [gpu-high-p0, gpu-high-p1]
    tiers: [G4, A100, H100]
  - name: gpu-low
    queues: [gpu-low-p0, gpu-low-p1]
    tiers: [L4, T4]
  - name: tpu
    queues: [tpu-p0, tpu-p1]
    tiers: [V5E1]          # 或 [V6E1]
colab:
  max_account_tpu: 1
```

TPU pool 就是档位为 TPU 档位的 pool。`validate()` 会拒绝以下配置：同一个 pool 混用 GPU 档位和 TPU 档位、`extra_queues` 指向另一系列的 pool，或升级路径跨系列。worker 的队列列表由所属 pool 生成，所以 TPU runtime 绝不会监听 GPU 队列。

## TPU 运行时的创建过程

1. 调用 `colab new --tpu`，超时为 `create_request_timeout_seconds`（默认 300）；冷 TPU 分配耗时会超过 CLI 默认的 HTTP 超时。
2. 使用 `clearml-agent --cpu-only`，因为 VM 上没有 CUDA 设备，同时导出 `PJRT_DEVICE=TPU`。
3. Worker id 为 `cml-colab:tpu:V5E1:<session>`：用 `tpu_resource_name` 代替 `gpu` 标签。
4. `max_account_tpu`（默认 1）统计该账号上所有活跃的 TPU 会话。

TPU 层级不使用 `--high-mem`；VM 上没有 NVIDIA NVML，所以它们不会出现在 GPU 利用率或功率序列中。

## 实战笔记：Colab TPU v5e 与 TorchTPU

### 是 `TorchTPU`，不是 `torch_xla`

Colab 的 TPU v5e 镜像自带 PyTorch 原生的 `TorchTPU` 后端（即 `PrivateUse1` 设备）。没有任何地方导入 `torch_xla`，也不会调用 `xm.*`。

### 就绪判断与同步

```python
import torch

torch.accelerator.is_available()  # True on a TPU runtime
torch.accelerator.current_accelerator().type == "tpu"  # the check to gate on
torch.accelerator.synchronize()  # instead of torch.tpu.synchronize()
```

不要使用 `torch.tpu.is_available()` 或 `torch.tpu.synchronize()`：原生后端注册在 `torch.accelerator` 下，而那两个入口并非在每个构建中都存在。

### 芯片由单个进程独占

导入 `torch` 时会通过 `PjRtCApiClient` 打开 `/dev/vfio/0`，并对 TPU 加**排他锁**。第二个导入 `torch` 的进程连不上芯片。在 ClearML 场景下这意味着：

- **在进程内**运行训练。不要编写一个包装任务，再由它派生子 Python 进程去跑真正的训练脚本。
- 保持 `DataLoader(num_workers=0)`；每个 worker 进程都会导入 `torch`。
- 不要通过 shell 调用会导入 `torch` 的 Python 辅助程序。

### 示例

[`examples/tpu_v5e_torch`](https://github.com/rxho/clearml-colab-autoscaler/tree/main/examples/tpu_v5e_torch) 向 `tpu-p1` 提交了一个进程内训练循环。

## 故障排查

参见[故障排查](../reference/troubleshooting.md#cold-tpu-timeouts)：`create_request_timeout_seconds` 超时以及延迟执行的 `[?]` 孤儿清理。

### 实战笔记：TPU 分配时出现 HTTP 502

生产环境里遇到过两种原因：

1. **全新的 Colab 账号从未在浏览器中打开过 Colab。** 在用该账号打开 `https://colab.research.google.com/` 并接受服务条款之前，首次分配会以 `502` 失败。`auth login` 会打印一条提醒；每个新账号做一次即可。
2. **后端 TPU 容量在约 240 秒时超时。** GPU 层级可能几秒内就分配完成，而 TPU 资源池会在 Colab 的前端网关超时：`V6E1` 普遍如此，`V5E1` 则在美国高峰时段出现。

把 `V5E1` 作为主力 TPU 层级。如果 502 持续出现，先用一次快速的 GPU 探测（分配一次 `T4`）确认账号已激活，再重试 TPU。
