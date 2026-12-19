# EMVD-AT 训练、推理与帧率测试

## 帧率测试

使用服务器 Bash，在 GPU 空闲时执行。默认按顺序遍历 RMFAT Dynamic 验证集。每个视频内分别执行三份权重，每段轮换权重顺序，防止总让同一权重先读取文件。

```bash
cd /data/workspace/projects/emvd-at-fps
GPU=3 bash docker.sh benchmark.py --root /save/E3-YTwBAUtq/run --out /save/fps-$(date +%Y%m%d-%H%M%S)
```

可追加 --limit 3 做快速检查。默认读 last.pt、best_psnr.pt、best_ssim.pt。先对每份模型预热 50 帧。正式计时为单卡单帧 FP32，每个视频第一帧从空状态开始。每隔 30 段打印累计帧率，每个视频在 videos.csv 记录实际分辨率、源帧率及两种推理速度。结束时生成 summary.csv。总帧率 = 全部帧数 / 累计秒数，平均毫秒每帧 = 1000 / 总帧率。P50 与 P95 仅针对前向延迟。

- forward 使用 CUDA 事件对 model.step 计时，含递归状态更新和首帧，不含 CPU 解码、数据传输及后处理。每帧同步，表示单流串行处理速度。
- pipeline 从打开 MP4 开始，到解码、RGB 转换、归一化、上传 GPU、递归推理、输出转 uint8 RGB 并回传 CPU、关闭视频为止。包含同步与计时开销，不含权重加载、质量指标、PNG 写盘或编码。
- train.py 每轮在日志步及末步打印并追加 training_speed.csv，累计真实批量 × 序列帧数，包含取数、前向、反向和优化器更新。单位是训练帧吞吐量，毫秒每帧是摊销值。每轮重新计时，排除验证与保存。
- inference.py 与训练内验证共用计时。frames.csv 记录每帧宽高与前向速度，speed.csv 每 20 段及末段保存累计前向及验证流程速度，metrics.json 保存整体汇总和分辨率。验证流程包含 GT、质量指标、CSV 及启用的 LPIPS 或 PNG，未排除初次调用开销。
- prepare.py 和 alignment.py 的速度按每秒处理的成对帧计，分别输出 prepare_speed.csv 和 /save/alignment_speed.csv。模型、损失函数等共用模块由调用入口统一计时。

2026-12-16。由用户提供的 EMVD-main（非官方 PyTorch 实现）的 structure.py 适配。目标是 RMFAT Dynamic 配对 RGB 恢复。原工程、CRVD 和 RMFAT 视频保留原位。本目录独立使用，不载入 RAW 或 RMFAT 模型权重。

## 训练

在服务器 Bash 中进入 /data/workspace/projects/emvd-at-fps。下列两条启动命令按实验需要选一条。先做原始 L1 基线 E0，再单独运行其他实验。同一块卡建议顺序运行。

```bash
GPU=3 bash start.sh E0
GPU=3 bash start.sh E3
```

start.sh 创建唯一结果目录，打印日志跟踪命令。默认开启 LPIPS，PyTorch 对 torchvision 的 pretrained 参数会输出弃用提示。可追加 --batch_size 1 --num_workers 4 --num_frames 10 --patch_size 256 --epochs 100 --lr 0.0001 --variance fixed。可选 --variance proxy 使用低频时序差的局部平方均值，不能把其解释成物理湍流强度。固定值默认 0.001。首次运行应从头训练，不使用 check-* 中的验收权重。

训练结果根目录为 /data/workspace/results/emvd-at-20261216，对应容器 /save。将启动输出中的实际实验目录名赋给 RUN。下方用交互读取避免误用示例名称。恢复训练使用同一组参数，包括最初追加的非默认选项。每轮保存 last.pt，每 5 轮及最后一轮验证，分别保存 best_psnr.pt、best_ssim.pt。恢复从已保存轮次的下一轮开始。

```bash
read -r -p "Experiment directory name: " RUN
GPU=3 bash docker.sh train.py --exp "${RUN%%-*}" --out "/save/$RUN/run" --lpips --resume
```

单独评估最佳 PSNR 权重，按视频保存全部 RGB PNG。去掉 --save-images 可只输出指标。每次使用新目录。

```bash
read -r -p "Experiment directory name: " RUN
GPU=3 bash docker.sh inference.py --checkpoint "/save/$RUN/run/best_psnr.pt" --lpips --save-images --out "/save/$RUN/test-$(date +%s)"
```

用 docker ps 查看目标容器并核实命令与挂载，必要时用 docker stop 加上对应容器 ID。停在一个 epoch 中间时，该轮进度不会保存。仅执行一次 start.sh 启动一个实验。每次重新调用都会创建新实验。

## 模型与实验

三尺度 EMVD 保留 16 通道隐藏层，3 通道学习颜色变换、可学习分解与重建滤波器、粗至细 Fusion 和 Denoising 及 Refinement。递归状态为中间融合图，整个片段保留梯度，视频边界清零。无光流、检测器和 RAW ISP。E0 用 L1，E1 换成 Charbonnier，E2 增加一级固定 Haar DWT，E3 再增加相对 GT 帧间差的 Charbonnier。全部包含颜色和频率逆变换约束。默认 DWT 和时序系数各 0.05。训练日志记录加权项及裁剪前总梯度范数。Adam，5 轮线性预热至 1e-4，余弦衰减，FP32，梯度裁剪 1.0。每轮每个视频取一个随机连续片段，配对同步裁剪、旋转与翻转。验证逐视频完整展开，RGB 数值裁至 [0,1]，PSNR 和 SSIM 按帧均值，SSIM 使用 11×11 高斯有效区域。时序误差为恢复与 GT 帧差的平均绝对偏差，跳过序列首帧。边缘误差为水平垂直一阶差分误差均值。帧明细和汇总见 frames.csv 和 metrics.json。

## 数据和环境

原数据目录 /data/workspace/projects/rmfat-20261209T130540Z-a2f37a10/RMFAT-main/Code/dynamic 挂载为只读 /data。使用 traindyn 和 valdyn 的 turb、gt 同名 MP4，忽略 blur。服务器仅发现 Dynamic，未做 Static、混合训练和 NX 测速。prepare.py 已运行，不需要再执行。重建到新位置可运行 bash docker.sh prepare.py --out /save/index-new，并在训练和评估时传 --index /save/index-new/manifest.json。预览为 index/train-pairs.png 和 index/val-pairs.png，左侧湍流、右侧 GT，各取第一段视频首中末三帧。

复用现有 ARM64 镜像 rmfat-arm64:20261209t130540z-a2f37a10-ready，ID sha256:801ef0a77ff4927cb55b515d1bc488af3bf10070a3c40cc545d0f13a38ce22b9。每次创建独立离线容器，代码、原数据与 AlexNet 缓存只读，结果持久化。PyTorch 2.10.0+cu126、torchvision 0.25.0+cu126、OpenCV 4.11.0、NumPy 1.26.4、LPIPS 0.1.4。无需安装依赖。

## 实际验收

- 配对逐帧解码，1761 训练、441 验证，每段 50 帧，256×256。排除 0，序列 ID 和三帧 GT 指纹跨集重复 0。无法仅凭文件名证明源视频绝无重叠。
- 各抽 12 个视频，将 GT 错开 5 帧后比较低分辨率平均绝对误差。训练由 0.03259 增至 0.08079，验证由 0.02932 增至 0.06436。未在本地人工查看服务器图像。
- test_model.py 在本地 CPU 和服务器容器通过，覆盖变换重建、状态分离、跨帧反传、非整倍尺寸及 proxy。
- GPU 3 上每个实验分别跑 1 步、验证 1 个完整视频，E0 至 E3 损失 0.1895285、0.1895356、0.2038957、0.2045490。E3 重载得到相同验证指标并写出 50 帧。无正式长训练，不能据此判断模型优劣。启动脚本用 bash -n 检查，验收通过 docker.sh 直接执行。未做长时断点恢复测试。
- 服务器结果根目录的 prepare.log、alignment.log、checks.log、check-e3.log 记录各步骤。check-E0、check-E1、check-E2、check-e3、check-infer 专用于验收。程序没有改动现有工程、系统或 Conda 配置。
