# 规格与数据契约说明 (`docs/SPEC.md`)

## 1. 业务对象与物理量定义

| 字段名 | 类型 | 单位 / 约束 | 业务含义 |
| --- | --- | --- | --- |
| `sample_id` | `str` | 非空唯一标识 | 单次板层遥测帧主键，用于幂等与撤回定位 |
| `chamber_id` | `str` | 如 `LYO-01` | 真空冷冻干燥箱体编号 |
| `shelf_idx` | `int` | `0..15` | 冻干箱板层序号 |
| `vial_zone` | `str` | `edge` / `center` / `rear` | 西林瓶装载区域位置 |
| `event_ts_ms` | `int` | 毫秒时间戳 | 传感器采样时间，受因果水位约束 |
| `chamber_pa` | `float` | Pa (`>0`) | 真空腔室绝对压力 |
| `sublim_flux_gm2h` | `float` | `g/(m^2*h)` | 升华质量通量观测值（支持高基线偏置输入） |
| `product_temp_c` | `float` | `°C` | 西林瓶物料中心实测温度 |
| `shelf_inlet_c` | `float` | `°C` | 导热油入口板层温度 |
| `condenser_temp_c` | `float` | `°C` | 冷阱盘管捕水表面温度 |
| `is_empty_shelf` | `bool` | 默认 `False` | 空板层标记，为真时屏蔽零贡献 |
| `is_test_vial` | `bool` | 默认 `False` | 测试对照瓶标记，为真时屏蔽零贡献 |
| `is_padding` | `bool` | 默认 `False` | 批处理定长补齐填充帧，为真时屏蔽零贡献 |
| `shard_id` | `str` | 如 `cond-a` | 冷阱与板层采集分片标识 |
| `retract` | `bool` | 默认 `False` | 迟到板层撤回指令标记 |

## 2. 数值不变量与精度要求

1. **五态批等价精度**：逐条、微批（`batch_size=4`）、全批、随机洗牌、三分片并行归约五种模式产出的升华通量均值、导热油升温梯度更新向量与状态摘要最大绝对误差必须满足 `max_abs_diff <= 1e-12`（定点整数路径实现精确 `0.0` 误差）。
2. **高基线偏移稳定性**：当输入升华热通量或腔压包含 `1e9` 级常量偏置并叠加 `1e-3` 级有效波动时，中心化方差与标准差相对误差须保持稳定且无负方差或 `NaN`。
3. **零方差与全掩码防护**：当批次有效样本数为 `0` 或所有有效样本完全相等时，缩放因子与风险权重必须返回确定性有限值 `0.0`，禁止抛出除零异常或产生 `NaN/Inf`。
4. **因果水位规则**：仅允许 `event_ts_ms <= watermark_ms` 的样本进入对齐与归约流程；所有 `event_ts_ms > watermark_ms` 的样本记入 `future_quarantined_ids` 并完全排除。
5. **梯度限幅批不变性**：梯度 L2 范数限幅必须在整个逻辑批次的定点整数梯度完全归约之后统一执行，禁止在单个微批上提前截断。

## 3. SQLite 持久化表结构 (`lyo_version_store`)### 3.1 `lyo_programs`
- `program_version TEXT PRIMARY KEY`
- `lock_epoch INTEGER NOT NULL`
- `collapse_limit_c REAL NOT NULL`
- `flux_baseline_gm2h REAL NOT NULL`
- `ramp_lr REAL NOT NULL`
- `max_grad_norm REAL NOT NULL`
- `outlier_z_limit REAL NOT NULL`
- `active INTEGER NOT NULL DEFAULT 0`
- `created_at_ms INTEGER NOT NULL`
- `notes TEXT NOT NULL DEFAULT ''`

### 3.2 `shelf_commits`
- `commit_key TEXT PRIMARY KEY`
- `program_version TEXT NOT NULL`
- `generation_id INTEGER NOT NULL`
- `watermark_ms INTEGER NOT NULL`
- `active_count INTEGER NOT NULL`
- `masked_count INTEGER NOT NULL`
- `isolated_count INTEGER NOT NULL`
- `retracted_count INTEGER NOT NULL`
- `digest_hex TEXT NOT NULL`
- `payload_json TEXT NOT NULL`
- `committed_at_ms INTEGER NOT NULL`

### 3.3 `sublim_checkpoints`
- `checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT`
- `program_version TEXT NOT NULL`
- `generation_id INTEGER NOT NULL`
- `step_index INTEGER NOT NULL`
- `lock_epoch INTEGER NOT NULL`
- `state_json TEXT NOT NULL`
- `digest_hex TEXT NOT NULL`
- `created_at_ms INTEGER NOT NULL`

`state_json` 额外携带 `shadow_trial_state` 扩展键（在线影子试行的定点累积器、证据账本与最近一次判定），以及 `shard_reconcile_meta` 增量对账键。

### 3.4 `shadow_trials`（在线试行）
- `trial_seq INTEGER PRIMARY KEY AUTOINCREMENT`
- `trial_key TEXT NOT NULL UNIQUE`
- `trial_program_version TEXT NOT NULL`
- `production_program_version TEXT NOT NULL`
- `generation_id INTEGER NOT NULL`（**负数命名空间**，与在产正代际永不冲突）
- `started_lock_epoch INTEGER NOT NULL`
- `started_at_ms INTEGER NOT NULL`
- `status TEXT NOT NULL`（`active` / `promoted` / `aborted`）
- `state_json TEXT NOT NULL`
- `updated_at_ms INTEGER NOT NULL`

同一时刻至多一个 `active` 试行；试行状态的写入与对应在产提交在同一 `BEGIN IMMEDIATE` 事务内完成。

### 3.5 `audit_events`（防篡改审计链）
- `event_seq INTEGER PRIMARY KEY AUTOINCREMENT`
- `event_key TEXT NOT NULL UNIQUE`（如 `commit:<commit_key>`、`shadow_trial_started:<trial_key>`）
- `event_type TEXT NOT NULL`（`shelf_commit` / `shadow_trial_started` / `shadow_trial_promoted` / `shadow_trial_aborted` / `program_rollback`）
- `production_program_version TEXT NOT NULL`
- `trial_program_version TEXT NOT NULL DEFAULT ''`
- `generation_id INTEGER NOT NULL`
- `commit_key TEXT NOT NULL DEFAULT ''`
- `payload_json TEXT NOT NULL`
- `prev_digest TEXT NOT NULL`（链首为 `GENESIS`）
- `digest_hex TEXT NOT NULL`
- `created_at_ms INTEGER NOT NULL`

每条事件的 `digest_hex` = `sha256:24(event_type, versions, generation, commit_key, payload, prev_digest)`；`event_key` 唯一，乱序补传或中断续跑重放同一键时**不会重复记账**。`GET /api/v1/lyo/audit` 的 `audit_chain_verify` 从链首重算并校验每条的 `prev_digest` 链接与数字签名，任何篡改或断链都会返回 `valid: false` 与首个断点键。

## 4. 在线影子试行与系统转正契约

1. **在产不变性**：试行期间 `POST /api/v1/lyo/shelves` 的在产归约摘要 `digest_hex`、`global_reduction`、`ramp_step.recommended_ramp_c_per_min` 与 `updated_weights` 与无试行时逐字节一致；试行累积器仅在独立 `generation_id` 上运行，绝不回灌在产状态。
2. **代际隔离**：试行使用**负代际**（`-1, -2, …`），`rollback` / 转正使用正代际，两者在检查点、检查点摘要与审计事件中永不混用；`rollback` 会在同一事务内将任何 `active` 试行置为 `aborted` 并记账。
3. **切流与回滚分离**：转正（promote）与回滚（rollback）是两条独立事务路径：promote 只切换至试行目标版本、采用试行累积器并递增正代际；rollback 只切换到既有版本并恢复其最新检查点，二者都通过 `BEGIN IMMEDIATE` + `lock_epoch` 乐观锁串行化，并发冲突返回 `409 state_conflict`。
4. **转正判定由系统基于塌陷风险与在产偏差**：
   - 物理塌陷余量按**在产保护阈值** `collapse_limit_c` 判定（试行程序更宽松也不能自我认证）；`product_temp_c` 超限即计入 `collapse_breach_count`。
   - 在产偏差：每批 `|在产−试行|` 的冷凝汇总均值差与搁板斜率推荐值差，超过 `max_condenser_mean_delta_c` / `max_ramp_deviation_c_per_min` 则 `hold`。
   - 证据门槛：`min_trial_batches`、`min_trial_active_samples`、`min_trial_watermark_span_ms`。
   - 时长预算：超过 `max_trial_batches` 或 `max_trial_watermark_span_ms` 仍未达标则**系统自动中止**（`abort`），避免长期推迟保守保护。
   - 任一塌陷越限且 `auto_abort_on_breach` 为真时立即 `abort`，切流也不会“切太快塌饼”。
5. **留凭证**：每次 `promote` / `abort` 均写入 `evidence_digest`（绑定统计快照与证据账本）、`reason_codes`、`metrics` 与链式 `audit_digest`；`GET /api/v1/lyo/shadow/decision` 可在不动作的情况下预览判定。
6. **有界内存**：证据账本按 `max_evidence_entries` 截断，试行与在产累积器均沿用受限 `applied_ledger`，全程 O(1) 相对时延，不引入二次方历史矩阵。

## 5. 接口错误码与返回约定

- `200 OK`：健康检查、路由清单、状态查询、审计查询、版本回滚、试行状态/判定与手动转正/中止成功。
- `201 Created` / `200 OK`：`POST /api/v1/lyo/shelves` 首次提交返回 `201`，命中相同 `commit_key` 的幂等重放返回 `200` 并附带 `deduplicated: true`；`POST /api/v1/lyo/shadow/start` 成功返回 `201`。
- `400 Bad Request`：请求体 JSON 格式错误、缺少必要字段或数值非法。
- `404 Not Found`：访问未注册的 HTTP 路径或回滚/试行至不存在的工艺版本。
- `409 Conflict`：
  - 乐观锁 `expected_epoch` 不匹配、提交了过期工艺版本的脏批次、或并发试行/转正冲突 → `state_conflict`；
  - 尚无试行/试行非 `active` → `shadow_state_conflict`；
  - 手动转正时系统判定仍为 `hold`/`abort` → `promotion_not_ready`，并回传当前 `decision`。

## 6. 演进预留规格

- **动态装箱微批契约**：`IntakeWatermarkPolicy` 支持按 `pack_strategy` 字段接入热负荷装箱策略，维持定点归约摘要不变。
- **双版本影子工艺契约（已落地）**：`shadow_trials` 表 + `shadow_release` 子包实现主/影子并行累积与隔离回滚。
- **增量对账快照契约**：`SublimCheckpointRecord` 的 `state_json` 保留 `shard_reconcile_meta` 扩展键用于增量对账与离群分片软降权参数记录。
