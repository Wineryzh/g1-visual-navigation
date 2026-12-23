# Unitree G1 视觉语言导航

毕设项目。使用 ZED Mini 采集图像，NaVIDA 根据图像和导航目标生成动作建议，SONIC 执行运动。MuJoCo 用于验证 L 形走廊里的分段导航和停车。

## 当前进展

- ZED Mini 左目 RGB 已接通 NaVIDA 单图推理，可离线查看模型输出。
- MuJoCo 已跑通走到盆栽前、左转、在闭合办公室门前停车的路线。最近一次完成时停在距门约 0.82 米处。路线里的转弯由流程预设，连续跟踪仍需重复验证。
- G1 已完成短距离行走验证。真机视觉闭环、距离控制和丢失状态反馈时的行为仍在验证。

## 目录

- `integrations/` 包含 ZED 采图、NaVIDA 推理、动作接口、SONIC 与 MuJoCo 的集成代码。
- `tests/` 包含命令解析和运动接口的离线测试。
- `patches/sonic-integration.patch` 记录本项目对 SONIC 源码的修改。
- [`experiments/hallway_yaw_20261223/`](experiments/hallway_yaw_20261223/) 保存 15 次走廊仿真起始朝向对照实验的报告、数据和关键帧。

## 依赖与复现

推理需要下载 [NaVIDA 模型权重](https://huggingface.co/waynechu/NaVIDA)，并将 `NAVIDA_MODEL_DIR` 指向权重目录。仿真中的目标检测还需要 [OWLv2 权重](https://huggingface.co/google/owlv2-base-patch16-ensemble)，通过 `NAVIDA_DETECTOR_DIR` 指定。采集 ZED 图像的 Python 环境需要 ZED SDK 对应的 `pyzed` 和 OpenCV。模型环境需要 PyTorch、Transformers、Accelerate 和 Pillow。

SONIC 依赖及 MuJoCo 环境请参考上游文档。将与补丁匹配的 SONIC 源码放在 `GR00T-WholeBodyControl-main/`，再从仓库根目录应用补丁：

```bash
patch --dry-run -p1 -d GR00T-WholeBodyControl-main -i "$PWD/patches/sonic-integration.patch"
patch -p1 -d GR00T-WholeBodyControl-main -i "$PWD/patches/sonic-integration.patch"
```

现有仿真脚本使用 `GR00T-WholeBodyControl-main/.venv_sim_host`、预先构建的 SONIC 控制器以及 `.venv_navida_infer`。部署脚本内的 CUDA、TensorRT 和运行环境路径需按本机配置核对。

离线测试可从仓库根目录运行，无需连接 G1：

```bash
python3 -m unittest discover -s tests -v
```

上游项目 [NaVIDA](https://github.com/waynechu1021/NAVIDA) 和 [NVIDIA GR00T WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) 各自保留其署名及许可条款。
