# Game QA Agent — 零侵入纯黑盒 Android 手游 QA 自动化框架

> **核心定位**：零游戏源码依赖、零客户端 SDK 侵入、零外部重依赖（仅 Python 标准库 + Pillow + 可选 PyMySQL/openpyxl）。框架引擎与具体游戏项目包完全物理隔离，可快速复用于任何 Android 手游项目的真机黑盒自动化验收。

---

## 一、框架与项目包分层

- **本仓库（框架，个人）**：`device/`、`brain/`、`engine/`、`report/`、`hooks/safe_db_hook.py`、`run_agent.py`、`step_cli.py`、`design_cases.py`、`build_report.py`。代码中不写死任何具体项目路径或包名。
- **项目包（独立目录/仓库，归属具体项目）**：包含 `project.json`、`rules/`、`recipes/`、`assets/icons/`、`runs/`（示例见 `examples/project.example.json`）。
- **指向方式（按优先级）**：
  1. 命令行 `--project <项目包目录>`
  2. 环境变量 `QA_PROJECT_DIR`
  3. 本机 `config.json` 中的 `"project_dir"`（相对路径按框架根目录解析）
  - 三处均未配置时直接报错退出，不做隐式兜底。

---

## 二、核心能力矩阵

| 能力 | 模块位置 | 亮点与速度 |
| :--- | :--- | :--- |
| **项目包加载器** | `engine/project.py` | 统一解析 `project.json`（包名、知识库、规则、配方、图标目录、产物目录、安全白名单、Logcat 忽略词），支持 `{framework}`/`{project}`/`{recipes}`/`{rules}` Hook 占位符 |
| **极速取帧与混采策略** | `device/adb_driver.py` + `device/fast_capture.py` | 导航用 `scrcpy` 视频流（~1.4ms 取帧 + 本地 OCR 合计 ~123ms），断言与终审图自动切 **ADB Raw 无损帧**；支持 `--adb-port` 独立端口隔离、无线设备高危命令硬拦截、`motionevent` 长按原语与原生 `screenrecord` 录屏 |
| **防断流日志与防死循环** | `device/logcat_watcher.py` + `engine/recovery.py` | 自动 `logcat -G 16M` 扩缓冲 + `-v threadtime` 断流/App 重启 `-T` 增量续连重绑 PID；纯黑盒低基数页面震荡检测器（捕获 `A→B→A→B` 死循环且 45s 内不误判加载态） |
| **两阶段录屏动效审片** | `brain/video_auditor.py` | 本地 `ffmpeg` 抽帧 + 免费像素哨兵扫全片 → 仅用 **1 张拼接多宫格总览图** 送 VLM 定位疑似闪黑/穿模/闪窗时间戳 → 仅对标疑帧做高清复核（省 6~24 倍 Token） |
| **配置驱动动态黑盒断言** | `engine/config_provider.py` + `engine/assertions.py` | `assert_screen` 支持 `from_config` 实时读最新 Excel 配置真值并在真机画面 OCR 核对（附锚点局部 2× 放大重识），策划改表用例零改码 |
| **异常指纹基线 + 自动分流** | `engine/issue_baseline.py` + `engine/triage.py` | 自动剥离时间戳/PID 算异常指纹，区分「🔥本次新增」与「📎历史已知基线（自动折叠）」；`--triage` 一键按前端/后端/配置/环境分流并吐出 Teambition 提单草稿 |
| **海外版多语言 LQA 专项** | `brain/visual_auditor.py` | `--lqa-lang en/ja/th/zh-tw` 联动本地 0 Token 裸 Key/漏翻汉字哨兵 + VLM 爆框截断专项审查 |
| **纯黑盒动态找字** | `brain/local_ocr.py` + `brain/win_ocr_worker.ps1` | 调用 Windows 原生简体中文 OCR（`~0.2s/帧`），支持倾斜角回正、彩底白字补识、2× 局部增强、同行锚点消歧 |
| **纯黑盒动态找图** | `brain/icon_matcher.py` | 纯 Pillow 两级粗搜+NCC 多尺度模板匹配（`~0.2s/帧`），运行时加载项目包的 `icons_dir` |
| **手点一遍自动录制** | `scripts/record_playbook.py` | 监听手机手指点击，自动翻译成 `tap_text` / `tap_icon` 纯黑盒规则并保存到项目包 `rules/` |
| **锚点零坐标断言** | `engine/assertions.py` + `docs/assertion_schema.md` | 按「需求单号 + 用例编号 + 界面锚点 + 断言」组织，禁止绝对坐标；「元素不存在」强制先验锚点命中并同帧强截图，锚点缺失判 `BLOCKED` 杜绝假过 |
| **分层自愈 + 并发审图** | `engine/playbook_runner.py` | L1 本地极速定位 → L2 弹窗自愈（图标列表由 `project.json` 配置）→ 跑完后多线程并发审 Bug |
| **安全测试库造数** | `hooks/safe_db_hook.py` | 6 重硬锁：`.env.local` 密码隔离、内网库+专属测试号白名单、SQL 防火墙、改前 JSON 自动备份、事务 `max_rows` 熔断、默认 `--dry-run` |
| **外包 6 维用例发散** | `design_cases.py` | 自动读取项目包 `kb_dir` 与 `checklist`，调用 `.env.local` 配置的 LLM 端点输出 `case_matrix.json` / `case_matrix.md` |
| **外包审片 + 验收报告** | `build_report.py` | 并发批量视觉审片 + 融合用例/实机证据/Logcat 自动产出 `acceptance_report.md`、`report_data.json` 与 HTML 终审台 |
| **离线可视化终审报告** | `report/html_reporter.py` | 生成单文件可转发 `report_share.html`（含 P0/P1/P2 分级、内存/帧率/温度红线、一键复制提单文案） |

---

## 三、快速上手

### 0. 首次初始化
1. 复制 `config.example.json` 为 `config.json`，把 `"project_dir"` 指向你的项目包目录（例如 `"../my-qa-project"`）。
2. 复制 `.env.local.example` 为 `.env.local`，填写 OpenAI 兼容模型端点与可选测试库凭据（也可放在项目包的 `.env.local`，项目包优先于框架，均不覆盖系统环境变量）。

### 1. 日常常用命令
```powershell
# 阶段一：加载项目知识库做 6 维深度用例发散
py design_cases.py --ticket TICKET-101 --req-file path\to\spec.md

# 阶段二：规则解析干跑（不连真机，校验包名/图标目录/Hook展开）
py run_agent.py --rule my_rule.json --dry-run

# 阶段二：手点录制纯黑盒规则（自动保存到项目包 rules/）
py scripts/record_playbook.py --name my_activity

# 阶段二：真机快跑规则（支持写短名，自动到项目包 rules/ 查找）
py run_agent.py --rule my_rule.json --no-vlm-audit

# 安全测试库造数（默认 dry-run 只读预览，加 --apply 才真正写入）
py hooks/safe_db_hook.py --recipe my_recipe.json --uid test001 --days-ago 1

# 阶段三：并发审片 + 自动撰写验收报告与 HTML 终审台
py build_report.py --run-dir <项目包runs目录>\rule_xxx --cases <项目包runs目录>\cases_xxx\case_matrix.json

# 动效/闪黑两阶段视频审片（真机录屏 10 秒并自动审片，或离线审任意 MP4）
py run_agent.py --record-audit 10 --focus "重点检查转场黑屏、3D模型穿模与弹窗闪现"
py run_agent.py --audit-video path\to\capture.mp4 --video-max-frames 24 --video-max-zoom 4
```

---

## 四、安全红线
- **绝不提交/外传**：`.env.local`、`config.json`、`runs/` 均已在 `.gitignore` 中排除；所有具体游戏业务资产留在项目包仓库内。
- **绝不依赖游戏源码**：所有自动化定位均基于手机屏幕画面（`tap_text` / `tap_icon` / VLM），与任何游戏工程物理隔离。
