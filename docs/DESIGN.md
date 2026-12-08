# via_ferrata_rank 工程设计文档

## 1. 系统定位与核心问题

面向铁道攀登（Via Ferrata）崖壁向导调度场景，本系统接收攀登者能力画像与岩道候选队列，在单一 Python 3.11 标准库运行环境中完成岩栓拉拔力学特征标准化、批不变安全精排、岩质难度均衡打散以及午后对流雷暴避雷窗剔除，最终输出具备安全守恒保障与可追溯审计链的岩道终排单。

## 2. 模块划分与单向依赖图（DAG）

系统内部划分为 8 个物理隔离的子包，由 `pipeline.py` 按严格有向无环拓扑编排：

1. `climber_ctx_prep`：解析攀登者 K1–K6 等级、缓冲扁带体重分档（`light_30_45` / `standard_40_120` / `heavy_120_140`），对候选岩道做结构校验、重复线路归一及能力差值提取。
2. `anchor_welford_norm`：采用 Welford 单趟在线递推计算锚栓拉拔力（kN）、垂直暴露高度（m）、钢缆张力（kN）、仰角比例与踏梯间距的均值与方差，提供零方差保护与大常数偏移稳定性。
3. `cliff_safety_ranker`：锁定单样本特征统计参数执行批不变打分，通过最大值平移 `LogSumExp` / `Softmax` 处理极端 Logits 并施加温度缩放，结合 `config_hash` 缓存当前编译后的打分权值。
4. `rocktype_div_mix`：按岩质（`limestone`、`granite`、`sandstone`）执行 `Decimal` 最大余额法配额分配，并在滑动窗口内限制连续同岩质或同等级坡度集中呈现。
5. `lightning_win_rerank`：基于 UTC 半开区间 `[start, end)` 判定午后雷暴避雷窗，精准拦截在场时间落入雷击高危半开窗内的岩道，并依据气象雷达遥测时效衰减重排。
6. `ferrata_policy_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁管理岩质配额与避雷窗规则版本，拒绝陈旧版本号覆盖提交，并在发布/回滚时广播 `config_hash` 触发下游缓存失效。
7. `cliff_rank_log`：将每次终排结果、剔除明细及策略 `config_hash` 写入 SHA-256 哈希链审计台账，支持篡改检测与原子 JSON 导出。
8. `ferrata_ndcg_eval`：离线评估排位质量（`NDCG@k`、`MRR`、`PR-AUC` 与列表内多样性 `ILD`），显式区分空相关集与全负样本分片并安全汇总有效分片均值。

数据流顺序：`climber_ctx_prep -> anchor_welford_norm -> cliff_safety_ranker -> rocktype_div_mix -> lightning_win_rerank -> cliff_rank_log`，由 `ferrata_policy_vault` 向 `cliff_safety_ranker`、`lightning_win_rerank`、`cliff_rank_log` 广播 `config_hash` 失效事件，`ferrata_ndcg_eval` 消费离线基准分片完成评测。

## 3. 关键存储与容错策略

- **WAL 并发与乐观锁**：策略库通过 `ferrata_db.py` 开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA busy_timeout=5000`，写事务显式使用 `BEGIN IMMEDIATE`，对比 `expected_version == current_version` 后原子推进版本号。
- **只读/不可写路径降级**：当 `FERRATA_VAULT_DB` 指向不可创建父目录或受限挂载路径时，`ferrata_db.py` 自动捕获 `sqlite3.OperationalError` / `OSError` 并切换至带状态标记的进程内内存策略存储，保证查询与排位主链路不中断且对外返回显式降级标识。
- **原子文件导出**：`cliff_rank_log` 导出 JSON 台账时先写入同目录临时文件并执行 `flush()` + `os.fsync()`，再通过 `os.replace()` 原子替换目标路径，避免半截文件损坏。

## 4. 数值稳定性与业务约束保障

- **大偏移与零方差保护**：Welford 递推避免 `E[x^2] - E[x]^2` 导致的负数方差；当某列特征全为常数时直接标记零方差并返回 `0.0` 残差，不触发除零异常。
- **极端 Logits 指数稳定**：Softmax 与 LogSumExp 先扣除最大 Logit $m = \max_i z_i$ 再求指数，使 $\pm 500$ 量级输入保持有限且与 60 位高精度 `Decimal` 参考值误差低于 $10^{-6}$。
- **批不变推理**：`cliff_safety_ranker` 在推理期仅读取单条候选岩道自身参数与全局锁定锚点基线，禁止在批维度上动态重算均值或方差，确保 `batch=1` 逐条调用与 `batch=N` 混批调用结果一致。
- **配额守恒与区间边界**：`rocktype_div_mix` 采用 `Decimal` Hamilton 最大余额法保障各岩质分配整数名额之和严格等于目标排位总数；`lightning_win_rerank` 对避雷窗采用 `[start, end)` 左闭右开约束，`t == start` 判定拦截、`t == end` 判定解除。

## 5. 接口与部署形态

- **CLI 入口**：`python3 -m via_ferrata_rank.cli {demo,degraded,rank,policy,ledger,eval}`，所有命令输出结构化 JSON。
- **HTTP 服务**：基于 Python 标准库 `http.server.ThreadingHTTPServer` 暴露 `GET /healthz`、`GET /routes`、`GET /api/policy/active`、`POST /api/rank/dispatch`、`POST /api/policy/publish`、`POST /api/policy/rollback`、`POST /api/ledger/export`、`POST /api/eval/run`。畸形 JSON 或非法参数统一返回 HTTP 400，陈旧版本冲突返回 HTTP 409。
- **零外部依赖容器**：基于 `python:3.11-slim` 构建，无任何第三方包安装步骤，原生兼容 `linux/arm64` 与 `linux/amd64`。
