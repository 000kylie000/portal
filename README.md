# KYL 可视化工作台

一个地址进入 kyl 现有的可视化页面。各页面仍由原来的服务进程提供，portal 只做首页和反向代理。`projects/` 里是这些页面的目录链接，数据没有搬动。

```bash
bash portal.sh up
```

打开 `http://127.0.0.1:5730/`。

首次启动可先安装依赖，并仅启动入口页面。项目后端、参考数据与视频可按表中目录放在 portal 旁边。

```bash
python3 -m pip install -r requirements.txt
bash portal.sh start
```

设置 `PORTAL_TEMP_MIRROR` 可读取已有的视频镜像；`PORTAL_BENCH_INPUT` 和 `PORTAL_SYN4K_OUTPUT` 可指定输入和结果目录。可选的 checkpoint 同步需要在 Python 环境中提供站点自己的 `nfs_ckpt` 模块，并配置 `PORTAL_CHECKPOINT_HOST` 或 `PORTAL_TEMP_HOST`、`PORTAL_TEMP_EXPORT`。FFmpeg 可通过 PATH 或 `FFMPEG` 指定。

需要发布 Dev Tunnel 时，先配置自己的 CLI 登录目录，再运行 `python3 -u forward.py`。可通过 `VIS_CODE_CLI` 和 `VIS_CLI_DATA_DIR` 指定 CLI 与配置目录。

`bash portal.sh status` 查看哪些项目在线。`bash portal.sh stop` 停掉 portal 和由它拉起的项目进程。`bash portal.sh start` 只启动入口，不启动各项目。

| 入口 | 页面 | 原目录 | 端口 |
| --- | --- | --- | --- |
| `/camera/` | H3 运镜结果 | `h3_camera_test/visualize` | 5691 |
| `/vidscan/` | Vidscan 核对 | `vidscan_visualize` | 5681 |
| `/idm/` | D2E IDM overlay | `d2e/vis_web` | 5680 |
| `/d2e/` | D2E Predict / GT | `d2e` | 5700 |
| `/wdm/` | WDM-VPT Demo | `wdm_vpt/demo` | 5686 |
| `/wdm-sync/` | WDM 同步播放 | `wdm_vpt/demo_server` | 5690 |
| `/whitebox/` | Three.js 白膜运镜 | `h3_camera_test/threejs_h3data` | 5687 |
| `/wan-compare/` | Wan few-step 20 条对比 | `wan_fewstep/output/test20_compare` | portal 直接提供 |
| `/causal-ode/` | Causal ODE / CD checkpoint 对比 | `MiniMax-H3-Post-training-ref2va_tf/output/causalode_*` 和 `causalcd_*` | portal 直接提供 |
| `/arpika6/` | AR + Pika 6 步 i2va | `h3_add_pika_6steplora/output/arpika6_general` | portal 直接提供 |
