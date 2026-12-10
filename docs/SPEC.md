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

## 3. SQLite 持久化表结构 (`lyo_version_store`)

### 3.1 `lyo_programs`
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

## 4. 接口错误码与返回约定

- `200 OK`：健康检查、路由清单、状态查询、审计查询与版本回滚成功。
- `201 Created` / `200 OK`：`POST /api/v1/lyo/shelves` 首次提交返回 `201`，命中相同 `commit_key` 的幂等重放返回 `200` 并附带 `deduplicated: true`。
- `400 Bad Request`：请求体 JSON 格式错误、缺少必要字段或数值非法。
- `404 Not Found`：访问未注册的 HTTP 路径或回滚至不存在的工艺版本。
- `409 Conflict`：乐观锁 `expected_epoch` 不匹配或提交了过期工艺版本的脏批次。

## 5. 演进预留规格

- **动态装箱微批契约**：`IntakeWatermarkPolicy` 支持按 `pack_strategy` 字段接入热负荷装箱策略，维持定点归约摘要不变。
- **影子工艺双通道契约**：`LyoProgramVersion` 可扩展影子通道状态表，在 `rollback` 切换时不混用主影子代际检查点。
- **增量对账快照契约**：`SublimCheckpointRecord` 的 `state_json` 保留 `shard_reconcile_meta` 扩展键用于增量对账与离群分片软降权参数记录。
