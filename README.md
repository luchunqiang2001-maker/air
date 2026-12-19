# Air · 大气湍流复原与视频去噪

本仓库汇集四份研究代码。研究湍流视频复原和 E0–E3 消融实验时，建议从 [EMVD-AT 帧率版](projects/emvd-at-fps) 开始。目录名保留原有版本标识，方便核对脚本中的相对位置。

| 方向 | 项目 | 入口与用途 |
| --- | --- | --- |
| 湍流复原 | [RMFAT](projects/rmfat-20261209T130540Z-a2f37a10/RMFAT-main) | Code/recursive_train.py 用于训练，recursive_train_ddp.py 用于分布式训练，test_single_video.py 用于单视频测试 |
| RAW 视频去噪 | [EMVD](projects/emvd-20261214T033851Z-3b5d5aff/EMVD-main) | config.py 配置 CRVD 路径，train.py 训练，inference.py 推理 |
| RGB 湍流复原 | [EMVD-AT](projects/emvd-at-20261216) | prepare.py 配对视频，train.py 训练，inference.py 验证 |
| 性能评估 | [EMVD-AT FPS](projects/emvd-at-fps) | 添加 speed.py 和 benchmark.py，区分训练吞吐、验证全流程、纯前向与独立推理流程 |

## 实验设计

E0 使用 L1，E1 改用 Charbonnier，E2 在 E1 上增加 Haar 小波损失，E3 在 E2 上增加时序损失。各组均保留逆变换约束。比较时按同一验证集和相同计时范围统计。

## 运行前准备

1. 参照[数据集说明](DATASETS.md)准备外部数据。模型权重、训练结果、缓存、图片和演示视频未收录，原项目网页的部分媒体引用因此不可用。
2. 在各项目目录阅读 README 和参数定义。公开副本将服务器工作根目录统一替换为 `/data/workspace`。请按实际环境核对挂载、输出目录、镜像、设备编号和调度规则。
3. EMVD-AT 新环境需先生成索引。docker.sh 预检默认索引存在，首次建索引时可在已配置依赖的环境中直接运行 `python prepare.py --help` 查看数据根目录与输出选项，再将生成的 manifest.json 挂载到训练入口指定的位置。
4. 子项目说明保留对应版本的历史验收记录。实际运行依赖、权重与第三方代码使用条件以各原项目为准。
