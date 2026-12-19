# 数据集来源与目录约定

以下链接来自各项目随附 README，未重新下载或核验远端链接。仓库仅记录数据组织方式。

## RMFAT Dynamic

[Dynamic 下载入口](https://drive.google.com/file/d/1RZeK-e-MfPt56feIUsowtr_oKVLFqH3J/view?usp=drive_link) · [RMFAT 原说明](projects/rmfat-20261209T130540Z-a2f37a10/RMFAT-main/README.md)

以 RMFAT-main/Code 为基准，原始布局如下。

```text
dynamic/
  traindyn/
    turb/<id>.mp4
    gt/<id>.mp4
    blur/<id>.mp4
  valdyn/
    turb/<id>.mp4
    gt/<id>.mp4
    blur/<id>.mp4
```

EMVD-AT 的 E0–E3 将 dynamic 挂载为 /data。turb 为湍流输入，gt 为清晰参考，两者按同名 ID 配对。blur 不参与这些实验。prepare.py 建立索引，alignment.py 检查时间对齐。

本次记录含训练 1,761 对、验证 441 对，每段 50 帧，分辨率 256 × 256。每轮训练每段取 10 个连续帧。完整验证共 22,050 帧，排除每段首帧后有 21,609 对相邻帧用于时序评价。

RMFAT 另提供 [Static 下载入口](https://drive.google.com/file/d/1JZCslKDHqjTHnUowgYlFja_ewejMtZfJ/view?usp=drive_link)，本次工作区未见该子集。

## CRVD 室内 RAW

[数据来源与获取说明 · RViDeNet](https://github.com/cao-cong/RViDeNet) · [EMVD 原说明](projects/emvd-20261214T033851Z-3b5d5aff/EMVD-main/README.md)

以 EMVD-main 为基准，按场景、ISO 和帧编号组织。

```text
CRVD_dataset/
  indoor_raw_gt/indoor_raw_gt_scene<S>/scene<S>/ISO<I>/frame<F>_clean_and_slightly_denoised.tiff
  indoor_raw_noisy/indoor_raw_noisy_scene<S>/scene<S>/ISO<I>/frame<F>_noisy<N>.tiff
```

S、I、F 分别表示场景号、感光度与帧号，N 为同帧的噪声样本编号。按 S、I、F 将带噪观测匹配至参考帧。读取逻辑见 load_data.py，路径设置见 config.py。该集供原版 RAW 去噪工程使用，E0–E3 使用上面的 Dynamic。

请遵守原作者的数据许可与引用要求，保留原始划分。
