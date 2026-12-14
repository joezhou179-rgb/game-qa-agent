# 锚点驱动零坐标断言协议（Schema v2.0）

本文档为 `game-qa-agent` 断言格式的唯一规范，校验与执行实现位于 `engine/assertions.py`。

---

## 1. 核心原则（代码强约束）

1. **四要素组织**：所有断言步骤统一按 **`ticket`（需求单号）+ `case_id`（用例编号）+ `anchor`（界面锚点）+ `checks`（断言列表）** 组织，结构化写入 `summary.json` 的 `assertion_results[]` 并透传至 `build_report.py`。
2. **零绝对坐标**：
   - `assert_screen` 及其 `anchor`、`checks` 中**禁止**任何绝对坐标或像素区域字段（`x`、`y`、`x2`、`y2`、`region`、`bbox`、`coords`）。
   - 声明 `"schema_version": "2.0"` 的规则，整份规则（含导航步）默认禁止 `tap` / `tap_sequence` 及任何坐标字段；改 UI 后不依赖像素位置，仅依赖语义文字/图标锚点。
   - 位置类断言一律基于锚点写语义相对关系：`above`、`below`、`left_of`、`right_of`、`same_row`、`near`。
3. **「不存在」断言双重硬锁**：
   - **静态门禁**：`text_not_exists` / `icon_not_exists` 必须声明非空 `anchor`，否则 `--dry-run` 与运行前直接报错拒跑。
   - **运行时原子门禁**：引擎先在同一帧上确认 `anchor` 存在；若锚点未命中，直接判 **`BLOCKED (ANCHOR_MISSING)`**（绝不假过 `PASS`），并且**无论是否写 `capture: false`，一律强制保存判定帧原图**作为证据。

---

## 2. 规则顶层结构

```json
{
  "schema_version": "2.0",
  "ticket": "TICKET-101",
  "name": "规则名称",
  "stages": [
    {
      "id": "stage_id",
      "name": "阶段名称",
      "steps": [ ... ]
    }
  ]
}
```

- `schema_version`: 固定 `"2.0"`，开启全规则零绝对坐标门禁与顶层 `ticket` 必填校验。
- `ticket`: 需求单号（如 `TICKET-101`），下属 `assert_screen` 自动继承，也可在单步覆写。

---

## 3. `assert_screen` 步骤字段

| 字段 | 必填 | 说明 |
| :--- | :--- | :--- |
| `action` | 是 | 固定 `"assert_screen"` |
| `case_id` | 是 | 用例编号（如 `"TC-101-01"`），与用例矩阵和验收报告对齐 |
| `ticket` | 否 | 需求单号，缺省继承顶层 `ticket`（两者不能同时为空） |
| `screen` | 推荐 | 界面语义名称（用于报告与日志展示） |
| `anchor` | **是** | 界面锚点配置，进入目标界面的客观凭证 |
| `checks` | **是** | 断言数组（至少 1 条） |
| `vlm_checks` | 否 | 视觉质量检查点列表（如无裁切、二维码清晰、无遮挡），自动拼接为中转视觉模型审片焦点 |
| `severity` | 否 | 默认 `"P1"`（可单条 `check` 覆写为 `"P0"`/`"P1"`/`"P2"`） |

### 3.1 `anchor` 界面锚点语法

支持组合逻辑与单锚点简写，可选 `timeout`（默认 `4.0` 秒等待界面稳定）：

```json
"anchor": {
  "all_of": [
    { "text_any": ["个人纪录", "常见重量范围"], "alias": "record_anchor" },
    { "text": "常规" }
  ],
  "any_of": [
    { "text": "图鉴" },
    { "icon": "close_x", "threshold": 0.78 }
  ],
  "timeout": 4.0
}
```

原子锚点支持的匹配键（四选一，禁止任何坐标字段）：
- `text`: 子串匹配（可加 `"exact": true`）
- `text_any`: 备选词列表（命中任一即通过，用于兼容游戏艺术字 OCR 抖动）
- `regex`: 正则表达式匹配整行 OCR 文本
- `icon`: 项目包 `assets/icons/` 下的图标模板名（可选 `threshold`，默认 `0.78`）
- `alias`（可选）: 锚点别名，供 `checks[].relative_to` 引用

### 3.2 `checks[]` 断言项语法

| `type` | 目标字段 | 说明 |
| :--- | :--- | :--- |
| `text_exists` | `text` / `text_any` / `regex` | 确认文字存在（可附加相对锚点关系） |
| `text_not_exists` | `text` / `text_any` / `regex` | 确认文字不存在（先确认锚点存在 + 强制截图） |
| `icon_exists` | `icon`（+ 可选 `threshold`） | 确认图标存在 |
| `icon_not_exists` | `icon`（+ 可选 `threshold`） | 确认图标不存在（先确认锚点存在 + 强制截图） |

可选相对位置约束（**基于锚点，零坐标**）：
- `relative_to`: 锚点 `alias`、锚点文字或同帧已存在文字
- `relation`: `above` | `below` | `left_of` | `right_of` | `same_row` | `near`

---

## 4. 判定状态、证据门禁与覆盖率口径

| 状态 | `reason_code` | 含义 |
| :--- | :--- | :--- |
| `PASS` | `OK` | 锚点命中且所有 `checks` 通过（同帧原图已落盘）；在报告阶段必须有确定性证据支撑 |
| `NEEDS_REVIEW` | `DOWNGRADED_NO_HARD_EVIDENCE` | 报告模型判了 `PASS` 但无确定性机器证据支撑，由 `build_report.py` 门禁自动降级，并禁止总结论为 `PASS` |
| `FAIL` | `CHECK_FAILED` | 锚点命中，但至少一条 `check` 失败（已登记 issue + 同帧原图） |
| `BLOCKED` | `ANCHOR_MISSING` | 锚点超时未命中；所有 `checks` 记为 `SKIPPED_ANCHOR_MISSING`，绝不判 `PASS`（已强制保留现场截图） |

### 4.1 步骤 `case_ids` 强制归属（Schema v2.0）
- `schema_version: "2.0"` 下，**每个步骤必须显式声明 `case_ids`**（如 `"case_ids": ["TC-101-01"]`）。
- 纯前置导航或清理恢复步可显式声明 `"case_ids": []` + `"step_role": "setup" | "teardown" | "nav"`；漏写 `case_ids` 直接由静态门禁报错拦截。

### 4.2 判 `PASS` 必须具备确定性证据（代码门禁）
`build_report.py` 只采信以下 4 类由脚本/引擎生成的结构化客观证据（写入 `summary.json` 的 `assertion_results` / `evidence_records` 或外部 `evidence*.json`），**绝不信任模型自然语言描述或未绑定 `case_id` 的全局日志**：
1. `assertion`：锚点断言通过（`assert_screen` / 带 `case_ids` 的 `assert_text`）
2. `numeric_diff`：结构化数值/数据库差值核验通过
3. `persistence`：真实产物落盘校验通过（如相册新增文件、落地卡片）
4. `logcat_clean`：绑定到具体 `case_id` 的单步时间窗日志零报错校验（步骤配置 `"expect_logcat_clean": true`）

### 4.3 覆盖率由代码计算 & 弹窗自愈零静默
- `report_data["coverage"]` 完全由 `build_report.py` 用确定性代码计算（`calculated_by: "code"`），包含执行覆盖率、硬证据覆盖率与确定证据 PASS 率，绝不交给模型估算。
- 执行器触发 L2 自动关弹窗（`_try_self_heal_popup`）时，**先保存关窗前现场截图**（`images/step_XX_selfheal_popup.png`）并登记一条 **`P2 / UnexpectedPopup`** 问题进入报告，不再静默吃掉。

### 4.4 阶段入口锚点、UI 前置配方与三级回退（`engine/recovery.py`）
- **阶段开头锚点确认**：每个 `stage` 可声明 `entry_anchor`（复用同一套零坐标锚点语法）；开跑阶段步骤前先确认当前界面，未命中则走回退链，仍未命中则本阶段判 `BLOCKED (StageEntryAnchorMissing)` 并保留现场图，跳过本阶段步骤。
- **界面前置配方（`type: "ui_recipe"`）**：在 `before_hooks` 中引用项目包 `recipes/ui/*.json`（纯零坐标步骤 + `target_anchor`），执行前若已在目标界面则自动跳过，不再靠人工提前点到对应页面。
- **有序三级回退（带重启熔断）**：
  1. **L1 关弹窗**（最多 2 次，留截图 + 记 P2 `UnexpectedPopup`）
  2. **L2 返回已知界面**（最多 3 次 `BACK` 退回项目 `project.json` 的 `home_anchor`，命中后重跑本阶段 `ui_recipe`）
  3. **L3 重启 App**（默认每阶段最多 1 次、全程最多 2 次熔断 → 回主城 → 重跑 `ui_recipe`）

---

## 5. 校验命令

```powershell
# 离线静态校验（拦截绝对坐标、缺失 ticket/case_id/anchor）
py run_agent.py --rule my_feature_rule.json --dry-run
```
