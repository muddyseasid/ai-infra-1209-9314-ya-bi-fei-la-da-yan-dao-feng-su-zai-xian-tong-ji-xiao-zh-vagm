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
- `POST /api/rank/dispatch`：执行端到端精排、岩质打散、避雷窗过滤与哈希链记账。
- `POST /api/policy/publish`：乐观锁发布新版本策略并广播失效缓存。
- `POST /api/policy/rollback`：乐观锁回滚至指定历史策略版本并广播失效缓存。
- `POST /api/ledger/export`：校验哈希链并原子导出审计台账 JSON。
- `POST /api/eval/run`：对离线基准分片执行 `NDCG@k` / `MRR` / `ILD` / `PR-AUC` 评测。
