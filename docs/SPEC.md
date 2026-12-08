# via_ferrata_rank 接口与算法规范（SPEC）

## 1. 领域数据契约

### 1.1 攀登者上下文（`ClimberProfile`）
- `climber_id: str`：攀登者或向导编组编号（非空）。
- `max_grade: str`：最高胜任飞拉达难度等级，枚举值 `K1 | K2 | K3 | K4 | K5 | K6`（对应序数 `1..6`）。
- `weight_kg: float`：含装备总重（kg），合法范围 `(25.0, 160.0]`。
- `lanyard_class: str`：缓冲扁带分档，`light_30_45`（30–45kg）、`standard_40_120`（40–120kg）、`heavy_120_140`（120–140kg）。若体重超出所选扁带额定区间，触发 `LANYARD_WEIGHT_MISMATCH` 告警并强制拒绝超重危险组合。
- `query_utc: str`：计划起攀/校验时刻（ISO-8601 UTC，如 `2026-07-18T13:30:00Z`）。
- `top_k: int`：期望输出岩道条数（`1 <= top_k <= 50`）。

### 1.2 候选岩道（`CliffRouteCandidate`）
- `route_id: str`：岩道唯一编码。
- `sector_name: str`：崖壁分区名称。
- `rock_type: str`：岩质分类，规范化至 `limestone | granite | sandstone`。
- `grade: str`：岩道难度等级 `K1..K6`。
- `anchor_pullout_kn: float`：岩栓拉拔力实测值（kN），安全下限 `15.0 kN`。
- `vertical_exposure_m: float`：垂直崖壁暴露高度（m），`>= 0.0`。
- `cable_tension_kn: float`：生命钢缆张力（kN）。
- `overhang_ratio: float`：仰角悬垂段占比 `[0.0, 1.0]`。
- `step_spacing_cm: float`：脚蹬铁梯间距（cm）。
- `base_logit: float`：上游召回/粗排基础分值（允许极端取值如 `±500.0`）。
- `telemetry_age_min: float`：气象站与锚栓遥测距今分钟数（`>= 0.0`）。
- `nearest_storm_km: float`：最近雷暴单体距崖壁中心距离（km）。
- `route_window_utc: [start_utc, end_utc]`：该岩道计划占用或攀登时段（UTC 半开区间 `[start, end)`）。

## 2. 数学公式与不变量

### 2.1 Welford 单趟标准化
对样本序列 $\{x_1, \dots, x_n\}$，按递推更新：
$$\delta_k = x_k - \mu_{k-1},\quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k},\quad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k)$$
总体方差 $\sigma^2 = \max(0.0, M_{2,n} / n)$。标准化值：
$$z(x) = \begin{cases} 0.0, & \text{if } \sigma^2 \le \epsilon_0 \\ \dfrac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, & \text{otherwise} \end{cases}$$
其中 $\epsilon_0 = 10^{-12}, \epsilon = 10^{-9}$。

### 2.2 平移稳定 LogSumExp 与温度校准 Softmax
给定一组候选 Logits $\{s_1, \dots, s_m\}$ 与温度 $\tau > 0$，令缩放后向量 $u_i = s_i / \tau$，最大值 $u_{\max} = \max_j u_j$：
$$\text{LSE}(u) = u_{\max} + \ln \sum_{j=1}^m \exp(u_j - u_{\max}), \quad p_i = \frac{\exp(u_i - u_{\max})}{\sum_{j=1}^m \exp(u_j - u_{\max})}$$
当批大小 `batch=1` 或多条拼批计算单条安全分时，单条安全精排分仅依赖该条候选特征与全局锁定基线，批内外逐元素绝对误差 $< 10^{-6}$。

### 2.3 Hamilton 最大余额岩质配额守恒
设目标排位容量 $K$，各岩质配额权重 $w_r$ 满足 $\sum_r w_r = 1$ 且上下限 $[l_r, u_r]$ 合法（$\sum l_r \le K \le \sum u_r$）。使用 `Decimal` 精确计算理想配额 $q_r = K \cdot w_r$，先取下界对齐基数 $a_r = \min(u_r, \max(l_r, \lfloor q_r \rfloor))$，再将剩余名额 $R = K - \sum_r a_r$ 按余数 $q_r - a_r$ 从大到小（同余数按岩质编码字典序）依次加 `1`，确保 $\sum_r a_r = K$。

### 2.4 UTC 半开避雷窗 `[start, end)` 与新鲜度重排
若活跃雷暴禁攀窗为 $[W_{\text{start}}, W_{\text{end}})$（UTC 秒级时间戳），岩道占用时刻 $t$ 或时段 $[t_a, t_b)$ 满足：
- 单点判定：$W_{\text{start}} \le t < W_{\text{end}}$ 时拦截（`LIGHTNING_WINDOW_CLOSED`）；$t = W_{\text{end}}$ 时视为窗口结束并放行。
- 时段判定：两半开区间 $[t_a, t_b)$ 与 $[W_{\text{start}}, W_{\text{end}})$ 相交当且仅当 $\max(t_a, W_{\text{start}}) < \min(t_b, W_{\text{end}})$。
- 遥测新鲜度衰减因子：$\gamma(\text{age}) = 2^{-\text{age} / H}$，其中半衰期 $H > 0$ 由当前策略控制。

### 2.5 离线评测与空分片处理
- `NDCG@k`：$\text{DCG@k} = \sum_{i=1}^{\min(k, |L|)} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}$。若理想相关集为空（`IDCG@k == 0`），该分片标记状态 `EMPTY_RELEVANT_SLICE`，不参与有效均值分母；若全为负样本或零相关，标记 `ALL_NEGATIVE_SLICE` 或 `EMPTY_RELEVANT_SLICE` 并单独计数。
- `ILD`（Intra-List Diversity）：对终排前 $k$ 条岩道按 `(rock_type, grade_ordinal)` 计算成对 Jaccard/差异距离均值。

### 2.6 峡谷阵风单位归一、风速档与冷启容差（`canyon_gust_norm`）
- **单位归一（唯一规范单位 m/s）**：$v_{\text{m/s}} = v_{\text{km/h}} / 3.6 = v_{\text{kt}} \times 0.514444\ldots$，结果 `round(..., 6)` 消除表示噪声；接受 `m/s|ms|mps`、`km/h|kmh|kph`、`kt|knots|kn` 等别名与 `wind_speed_ms` 等显式字段。干净换算对（10 m/s = 36 km/h、15 = 54、20 = 72、25 = 90）必须落到同一规范浮点值。
- **风速档（半开 `[lower, upper)`，边界就高）**：默认阈值边 $\{5,10,15,20,25\}$ m/s，对应 `W0 无风 [0,5)`、`W1 轻风 [5,10)`、`W2 强风 [10,15)`、`W3 疾风 [15,20)`、`W4 大风 [20,25)`、`W5 狂风 [25,∞)`。$v=10$ 属 W2、$v=15$ 属 W3。
- **批次不变归约**：每个到达批由 `WindGustAccumulator` 单趟维护 $(n,\mu,M_2,\max,\min)$；批间用并行 Welford 合并
  $\mu=\mu_1+\Delta\frac{n_2}{n_1+n_2}$，$M_2=M_{2,1}+M_{2,2}+\Delta^2\frac{n_1n_2}{n_1+n_2}$（$\Delta=\mu_2-\mu_1$），峰值取 `max`。任意分批/混单位/乱序到达的峰值、档位、安全分加项与排序必须一致（统计量允许 $10^{-9}$ 量级浮点差）。
- **无偏方差与仿射不变名次**：无偏样本方差 $\hat\sigma^2_{\text{unb}}=M_2/(n-1)$（`variance_unbiased`）。对记录做整体平移 $x'=x+b$ 方差不变；等比放大 $x'=a x$ 后 $\hat\sigma^2(x')=a^2\hat\sigma^2(x)$；z 标准化在 $a>0$ 下逐值不变，按方差（或 z）得到的岩道名次不得漂移。
- **安全分校准**：有风数据的岩道加分项 $\Delta s=-w_{\text{wind}}\cdot \dfrac{\text{peak}_{\text{m/s}}}{H_{\text{ref}}}$（默认 $w_{\text{wind}}=0.35$，$H_{\text{ref}}=15$ m/s），并入 M3 `raw_safety_score`；无任何风报的岩道 $\Delta s=0$ 且不触发风控。
- **严收门限与系统冷启容差**：严格阵风门限 $B=15$ m/s，$\text{peak}\ge B$ 初判 `WIND_GUST_CLOSED`。系统按岩道自身攀登史与仰角决定容差（调用方不可直接指定）：
  $$c=\operatorname{clamp}(1-\text{climb\_count}/C_{\text{ref}},0,1),\quad
  T=T_{\max}\,c\,\big(1-\beta+\beta\,o\big),\quad
  B_{\text{eff}}=\min(C_{\text{ceil}},\,B+T)$$
  默认 $C_{\text{ref}}=12,\ T_{\max}=4.0$ m/s, $\beta=0.6$，$o=\text{overhang\_ratio}$，硬顶 $C_{\text{ceil}}=25$ m/s 不可被容差越过。当 $B\le\text{peak}<B_{\text{eff}}$ 且 $T>0$ 时改判 `ALLOW:WIND_COLD_START_TOLERATED` 并附凭据；$\text{peak}\ge B_{\text{eff}}$ 仍 `BLOCK`。
- **可核对凭据**：每岩道生成含输入、统计、冷启决策与 `record_hash` 的决策记录；整包 canonical JSON 的 SHA-256 为 `bundle_hash`（`evidence_id=GUST-EVID-<hash12>`），支持 `verify_evidence_document` 重算记录/整包哈希并检测篡改；pipeline 把 `evidence_bundle_hash` 写入台账条目 metadata，随 SHA-256 哈希链一并受保护；导出使用临时文件 + `fsync` + `os.replace` 原子落盘。
- **万条观测性能/内存契约**：`process_rockwall_observations` 单趟完成归一、Welford 与档位计数，累加器为 `__slots__` 标量状态（约 80 字节，与 n 无关），不保留观测记录；`bench` 对拍物化多趟基线，要求中位提速 $\ge 1.30$（耗时压低至少三成）且结果一致，并以 `tracemalloc` 与 $n\in\{100,10^4,10^5\}$ 状态字节佐证 O(1) 额外内存。

### 2.7 阵风上报数据契约（`wind_reports` / `wind_batches`）
- 平铺流：`wind_reports: [ {route_id?|sector_name?, wind_speed, wind_unit?, observed_utc?, batch_id?} ]`；也接受 `wind_speed_ms`/`wind_gust_ms` 等规范字段名。
- 分批到达：`wind_batches: [ [report, ...], ... ]`，每个内层数组为一个到达批；`route_id` 定向到单条岩道，仅给 `sector_name` 时作用于该分区全部已接纳岩道，两者皆无则作用于全量。
- 岩道内嵌：候选对象可直接带 `wind_speed`+`wind_unit`（或 `wind_speed_ms`）与 `climb_count`（别名 `ascents`/`ascent_count`/`route_climbs`/`historical_climbs` 等）。

## 3. 错误码与 HTTP 状态码

| 错误码 | HTTP | 含义 |
|---|---:|---|
| `INVALID_JSON` | 400 | 请求体不是合法 JSON 对象 |
| `INVALID_CLIMBER_PROFILE` | 400 | 攀登者等级、体重或扁带规格非法 |
| `INVALID_PARAMETERS` | 400 | 候选列表为空、时间戳无法解析或参数越界 |
| `STALE_POLICY_VERSION` | 409 | 策略发布/回滚携带的 `expected_version` 与库内最新版本不一致 |
| `CHAIN_TAMPER_DETECTED` | 422 | SHA-256 哈希链审计台账校验失败 |
| `VAULT_DEGRADED_MEMORY` | 200 | SQLite 路径不可写，降级至内存策略库运行（附带降级标记） |

## 4. HTTP 路由与 CLI 命令

- `GET /healthz`：返回服务状态、当前生效策略版本号、`config_hash` 与存储模式（`sqlite_wal` / `memory_fallback`）。
- `GET /routes`：返回所有已注册端点及方法说明。
- `GET /api/policy/active`：查询当前激活策略详情及版本历史。
- `POST /api/rank/dispatch`：执行端到端精排、岩质打散、避雷窗过滤与哈希链记账；请求体可额外携带 `wind_reports` / `wind_batches`（单位可混用、分批）。
- `POST /api/gust/calibrate`：仅执行峡谷阵风校准，返回每岩道风速档、安全分加项、冷启容差门限决策与证据包。
- `POST /api/gust/bench`：运行万条岩壁观测单趟性能/内存对拍（`{n, rounds, seed}`）。
- `POST /api/gust/fuzz`：运行单位/分批/仿射/冷启对抗回放；存在不变量失败时返回 HTTP 422。
- `POST /api/gust/evidence/export`：原子导出阵风证据包 JSON（`{evidence, output_path}`）。
- `POST /api/gust/evidence/verify`：重算证据记录与整包哈希；非法/篡改返回 HTTP 422。
- `POST /api/policy/publish`：乐观锁发布新版本策略并广播失效缓存。
- `POST /api/policy/rollback`：乐观锁回滚至指定历史策略版本并广播失效缓存。
- `POST /api/ledger/export`：校验哈希链并原子导出审计台账 JSON。
- `POST /api/eval/run`：对离线基准分片执行 `NDCG@k` / `MRR` / `ILD` / `PR-AUC` 评测。

CLI 子命令：`demo`（`run` 别名）、`degraded`、`rank --input`、`gust [--input] [--selftest] [--evidence-out] [--verify-evidence] [--cases]`、`bench [--count 10000] [--rounds] [--target-speedup 1.3]`、`fuzz`（`fault-replay` 别名，`--cases/--seed`，不变量失败时退出码 1）、`policy`、`ledger`、`eval`。
