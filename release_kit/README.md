# FallPose 封装系统（release_kit）

本目录是一套**独立于旧 `packaging/` 的全新封装工具**。旧目录及其产物保留仅为历史追溯；正式发布一律以本目录为准。这样设计是为了防止重新打包时误用已被替换的旧模型（`bilstm_seed44`）。

## 文件

| 文件 | 作用 |
|---|---|
| `FallPose.spec` | PyInstaller 规范，白名单列出运行时资源，指向新模型 `main_attention/best_attention_v2.pt` |
| `entry.py` | 冻结程序入口，含默认启动、`--self-test`、`--ui-test` 自检模式 |
| `build_release.py` | 一键构建：预检 → PyInstaller → 白名单暂存 → 哈希校验 → 打包 ZIP |
| `export_github.py` | 白名单导出隐私安全的 GitHub 源码树 |
| `verify_frozen.py` | 校验冻结 EXE 自检结果是否与发布清单一致 |
| `README.open_source.md` | 开源 README 模板 |

## 一键构建便携版

在本机 `output/` 目录下运行：

```powershell
.venv\Scripts\python.exe release_kit\build_release.py
```

脚本会：

1. **预检**：确认部署模型为 `main_attention`、阈值与模型一致、阈值仅用验证集标定；
2. **构建**：用 `FallPose.spec` 生成 onedir 程序（含新界面与新模型）；旧发布目录会被重命名为 `FallPose_legacy_<时间戳>` 归档，不做批量删除；
3. **轻量化暂存**：发布目录只包含运行必需的代码、资源、新模型、技术使用说明和依赖声明——**不含数据集、论文草稿、答辩材料、历史实验权重、`.venv` 与事件日志**；
4. **校验**：逐个比对打包资源与源文件的 SHA-256，确认无遗漏、无替换；
5. **压缩**：生成 `releases/FallPose-Windows-x64-portable.zip`。

产物：

```text
releases/FallPose-Windows-x64-portable.zip 唯一保留的分发物（283 MB）
```

构建过程中会短暂生成 `releases/FallPose/` 暂存目录（含 `FallPose.exe`、`release_manifest.json`、`dependency_notices.json`、精简源码快照），ZIP 压缩并校验通过后即可删除——它不是第二份交付物，只是打包用的中间产物，随时可用上面的命令重建。

加载到其他电脑：解压 ZIP 到任意目录（含中文路径亦可），双击 `FallPose.exe`。事件截图与日志写入当前用户的 `LOCALAPPDATA/FallPose/`，无需管理员权限。

## 为什么交付物与封装系统要分开保留

`release_kit/`（52 KB）是**构建时的配方**，只在装有 Python 与依赖的开发机上运行；ZIP（283 MB）是**运行时的成品**，自带 Python、Qt、torch、MediaPipe 与模型，给别人的只有它。两者职责不同，不能互相替代：只留 ZIP 会丧失重建与修复能力，只留封装系统则别人电脑仍需装环境。真正做到冗余的是暂存目录与旧版备份，已按此原则清理。

## 跨机器兼容要点

- **无本机绝对路径**：资源统一通过 `runtime_paths.resource_root()` 定位到 `_MEIPASS/output`；可写数据写入 `LOCALAPPDATA/FallPose/`。
- **中文路径**：MediaPipe 的 C++ 层要求 ASCII 路径，`data_pipeline/mediapipe_runtime.py` 会为含中文的安装路径建立 ASCII 别名（优先用 8.3 短路径，回退到系统盘根目录）。
- **模型与阈值一致**：阈值 `0.45` 由验证集针对新模型重新标定，与权重绑定在清单中。

## 冻结态自检（不打开界面）

先把 ZIP 解压到任意目录，再在该目录运行：

```powershell
FallPose.exe --self-test %TEMP%\fallpose_selftest.json
FallPose.exe --ui-test %TEMP%\fallpose_ui.json --source <视频路径> --stop-after-ms 8000
```

`--self-test` 校验模型加载、单次推理概率、资源根目录与用户数据目录；`--ui-test` 会真正打开窗口并回放视频，输出帧数、报警数、事件行数与截图。自检结束后请确认没有遗留 `FallPose.exe` 进程，否则会锁住解压目录中的文件。

## 导出 GitHub 源码

```powershell
.venv\Scripts\python.exe release_kit\export_github.py
```

生成 `github_export/FallPose/`，只含可公开的源码、配置、部署模型、技术文档、三层实验报告与封装工具。**论文草稿、开题报告、答辩 PPT、数据集、缓存、`.venv`、历史实验权重全部排除**，并附带 `.gitignore`、`LICENSE` 和开源 README。把该目录作为仓库根 `git init` 后即可推送。
