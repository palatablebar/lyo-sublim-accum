> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 真空冷冻干燥冻干箱升华速率微批梯度累积与批不变引擎 (`lyo_sublim_accum`)

基于 Python 3.11 纯标准库实现的真空冷冻干燥箱板层升华速率微批梯度累积、批不变分片归约与冻干饼塌陷风险门控后端服务。系统面向制药与生物制品一次干燥（Primary Drying）工况，在逐条采集、微批聚合、整批重算、乱序到达与多冷阱分片汇总五种执行形态下保持确定性数值等价，并在冻干工艺程序切换、版本回滚及迟到板层撤回场景下维持状态一致性。

## 本机纯 Python 测试与 CLI 探测

项目零第三方依赖，在任意 Python 3.11+ 环境直接运行全量单元测试与 CLI 诊断命令：

```bash
# 运行全部单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本机已安装 pytest 也可直接执行
pytest -q

# 运行完整冻干板层升华微批示例管线并输出结构化诊断 JSON
PYTHONPATH=src python3 -m lyo_sublim_accum.cli demo --samples 48

# 运行 O(N) 吞吐量与内存基线基准测试
PYTHONPATH=src python3 -m lyo_sublim_accum.cli bench --items 600 --batches 12

# 运行五态数值等价对拍、掩码隔离、换版回滚与迟到撤回故障回放
PYTHONPATH=src python3 -m lyo_sublim_accum.cli fault-replay --seed 9912

# 启动标准库多线程 HTTP 服务
PYTHONPATH=src python3 -m lyo_sublim_accum.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与业务模块

引擎采用严格有向无环依赖（DAG）分层，共包含 7 个物理独立的业务子包与顶层编排引擎 `engine.py`：

1. `vial_shelf_intake`：西林瓶板层真空度（Pa）与升华速率（g/m^2/h）采样接入、因果时间戳水位截断（拦截未来窗口样本）、空板层/测试瓶/填充帧掩码构建与规范排序。
2. `sublim_flux_align`：高基线升华热通量与腔压锚点中心化缩放、并行矩合并及零方差/空板层除零防护。
3. `condenser_shard_sum`：多板层与冷阱分片定点整数（`10^9` 缩放精度）归约器，实现逐条、微批、合批、乱序、分片五态精确数值等价，并支持按样本键执行迟到板层精确撤回。
4. `collapse_risk_gate`：冻干饼塌陷温度（`Tc`）漂移检测、极端风险分防上下溢指数归一化权重计算及离群板层隔离。
5. `shelf_ramp_step`：导热油升温斜率梯度微批定点累积、全局归约后 L2 范数限幅、步长衰减调度与工艺换版代际隔离。
6. `lyo_version_store`：SQLite WAL 持久化工艺程序库（`lyo_programs`、`shelf_commits`、`sublim_checkpoints`），通过 `BEGIN IMMEDIATE` 事务乐观锁、幂等提交键去重与版本回滚保证跨模块工艺版本一致传播。
7. `sublim_parity_probe`：五态数值等价对拍验证器与 `tracemalloc` O(N) 流式内存/吞吐基准探针。

## HTTP API 接口说明

服务基于 `http.server.ThreadingHTTPServer` 暴露以下 JSON 端点：

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 服务存活探针，返回当前激活工艺版本与检查点摘要 |
| `GET /routes` | 返回所有可用路由清单与请求说明 |
| `POST /api/v1/lyo/shelves` | 提交西林瓶板层升华采样批，执行水位过滤、对齐、分片归约、塌陷门控、梯度步进与幂等落库 |
| `GET /api/v1/lyo/state` | 查询当前激活工艺版本、代际编号、板层升温梯度累积器与最新检查点状态 |
| `GET /api/v1/lyo/audit` | 查询近期提交记录、被屏蔽/隔离/撤回统计以及五态一致性验证报告 |
| `POST /api/v1/lyo/rollback` | 执行冻干工艺版本切换或原子回滚，刷新代际编号并隔离过期累积器 |

## 演进预留接口

设计文档（`docs/DESIGN.md`）与规格说明（`docs/SPEC.md`）预留了三个第二阶段扩展挂钩：
- 变长微批动态装箱对齐（按热负荷自适应切分微批同时保持定点归约不变）；
- 双版本影子工艺灰度校验与隔离回滚（主控工艺与影子工艺并行累积互不干扰）；
- 自适应离群分片降权与增量对账快照（在冷阱瞬态波动时平滑收敛并按周期输出增量对账单）。

## 可选容器化部署

如需在独立容器中运行 HTTP 服务，可使用项目内置单服务编排文件（宿主机端口 `18461` 映射到容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18461/healthz
```
