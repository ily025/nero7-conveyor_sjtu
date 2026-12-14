# 来源与许可说明

本仓库从 NERO7 传送带分拣项目中整理了独立运行的算法、测试和实验材料。公开训练入口采用 Transformers 实现，使用本地预训练模型。Built with DINOv3。模型下载和使用请参阅 [DINOv3 项目及许可](https://github.com/facebookresearch/dinov3)。

- 腕部照片是实体工件采集图，按原始训练与留出分组裁剪。实验截图、视频和统计结果来自项目实验记录。
- 视频与仿真实验使用 [T-LESS](https://cmp.felk.cvut.cz/t-less/) 工件。Tomáš Hodaň 等，*T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*，WACV 2017。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 仿真演示使用 [AgileX NERO](https://github.com/agilexrobotics/agx_arm_urdf) 与 [MuJoCo Menagerie UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e) 的模型素材。仓库不含机器人网格与现场站点配置。

原项目未指定统一的软件许可证。本仓库没有为应用代码、照片或实验媒体另行授予开源许可，第三方组件的许可证仅适用于对应组件。
