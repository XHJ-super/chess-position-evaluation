# CUDA 环境安装记录（cuda_env.md）

> 用途：给本项目的 PyTorch 装上 CUDA 版（cu126），跑在独立 venv 中，不触碰原环境。
> 记录时间：2026-11-18

## 1. 执行时间与结论

- 执行日期：2026-11-18（约 17:16 开始，23:15 完成；含大量环境排障时间）
- 结论：**安装成功，CUDA 验收三道闸全部通过。**

## 2. GPU 与驱动

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| 显存 | 8 GB |
| 驱动 | 566.26（支持到 CUDA 12.7） |

## 3. torch 版本与 CUDA build

| 项 | 值 |
|---|---|
| torch | **2.14.1+cu126** |
| torchvision | 0.29.1+cu126 |
| torch.version.cuda | 12.6 |
| Python | 3.13.9（venv，隔离于 E:\anaconda） |

> 说明：cu126 索引当前最新为 2.14.1（任务预期 2.11.0 是原 CPU 环境里的版本号；cu126/cp313/win_amd64 轮子均存在）。

## 4. 验收结果

### 第 3 步 — CUDA 三道闸（全部通过）

| 闸门 | 要求 | 实测 | 结果 |
|---|---:|---:|---|
| a) torch.cuda.is_available() | True | True | ✅ |
| b) samples/s | > 3000 | **166220** | ✅ |
| c) epoch(min) | < 3 | **0.07** | ✅ |

设备名：`NVIDIA GeForce RTX 4060 Laptop GPU`

### 第 4 步 — 数据形状冒烟（通过）

- `train_X.npy[:2048]` → `X[:, :768].reshape(-1, 12, 8, 8)`
- shape = **(2048, 12, 8, 8)**，dtype = uint8
- 每张平面之和范围 **0 ~ 8**（≤ 32，符合合法局面各类棋子上限）✅

### 第 5 步 — 无回归测试（通过）

- `E:\anaconda\python.exe -m pytest -q` → **75 passed in 10.14s**
- 与原环境一致，原 CPU 环境未被改动。

## 5. venv 路径与磁盘占用

| 项 | 值 |
|---|---|
| venv 路径 | `F:\Experiment\国际象棋局面评估\.venv-cnn` |
| Python | `F:\Experiment\国际象棋局面评估\.venv-cnn\Scripts\python.exe` |
| 磁盘占用 | 约 **4.48 GB** |

## 6. 安装前后 torch 相关行

### 安装前（原环境，CPU 版，未改动）

位于用户目录 `C:\Users\<your-username>\AppData\Roaming\Python\Python313\site-packages`：

```
torch       2.11.0        # 纯 CPU 版
torchvision 0.26.0
torchaudio  2.11.0
torchdata   0.11.0
```

### 安装后（隔离 venv，CUDA 版）

位于 `F:\Experiment\国际象棋局面评估\.venv-cnn\Lib\site-packages`：

```
torch       2.14.1+cu126
torchvision 0.29.1+cu126
```

> 两个环境完全隔离；原 CPU 版 torch 与全部依赖均未卸载、未改动。

## 7. 回退方法

删除 `.venv-cnn` 目录即可，项目回到原状：

```powershell
Remove-Item -Recurse -Force "F:\Experiment\国际象棋局面评估\.venv-cnn"
```

原 CPU 版 torch 与 75 条测试完全不受影响（本次未做任何卸载/重装）。

## 8. 日常使用方法

```powershell
# 直接用 venv 的 python
& "F:\Experiment\国际象棋局面评估\.venv-cnn\Scripts\python.exe" your_script.py

# 或先激活
& "F:\Experiment\国际象棋局面评估\.venv-cnn\Scripts\Activate.ps1"
python your_script.py
```

## 9. 安装过程备注（本次遇到的障碍与处理）

1. **沙箱文件权限**：DSH 沙箱（workspace-write）下，Python `tempfile.mkdtemp()` 创建的 0o700 目录与受限令牌不匹配，pip 无法写临时目录 → 安装命令以「完全权限」执行。
2. **pip 依赖解析回溯**：`--index-url https://download.pytorch.org/whl/cu126` 实为 PyPI 全量镜像，解析 torch 依赖树时 resolvelib 回溯死循环 → 改为「直下 cu126 轮子 + `--no-deps` 安装 + 依赖从国内镜像分组安装」。
3. **网络**：download-r2 源大文件下载挂起，workspace-write 沙箱限速 → 用 SJTU 镜像直下 2.42 GB torch 轮子（sha256 校验通过）；依赖走阿里云/清华镜像。
4. **chess 包**：纯 Python 包本次只提供源码包，pip 构建时写 wheel 缓存被拒 → 手动解包源码至 site-packages（`import chess` 验证通过）。

> 以上均为本机环境叠加障碍，与 CUDA/torch 本身无关；正常机器上等价安装约 15–30 分钟。
