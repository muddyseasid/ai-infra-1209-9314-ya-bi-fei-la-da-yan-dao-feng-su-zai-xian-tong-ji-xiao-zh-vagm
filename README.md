> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# via_ferrata_rank

崖壁飞拉达岩道精排、岩质难度均衡打散与午后雷暴避雷窗重排引擎（Python 3.11 纯标准库实现）。

## 核心能力

- **攀登者上下文准入与校验（`climber_ctx_prep`）**：校验攀登者 K1–K6 能力等级、缓冲扁带体重分级（30–45kg / 40–120kg / 120–140kg）、岩栓编号去重与岩道基础属性完整性。
- **岩栓特征单趟稳健标准化（`anchor_welford_norm`）**：采用 Welford 单趟在线归约对锚栓拉拔力（kN）、垂直暴露度（m）、钢缆张力（kN）等特征进行标准化，消除大常数偏移下的方差抵消与零方差除零风险。
- **批不变安全精排打分（`cliff_safety_ranker`）**：基于锁定单样本统计量进行批不变推理，采用最大值平移 `LogSumExp` / `Softmax`（兼容 `±500` 极端 Logits）及温度缩放输出校准分值。
- **岩质配额守恒与滑动打散（`rocktype_div_mix`）**：使用 `Decimal` 最大余额法守恒分配石灰岩（limestone）、花岗岩（granite）、砂岩（sandstone）排位名额，并以滑动窗口抑制连续同岩质/同等级扎堆。
- **午后雷暴半开避雷窗重排（`lightning_win_rerank`）**：严格按 UTC 半开区间 `[start, end)` 剔除雷击高危岩道，结合气象站遥测新鲜度衰减完成安全重排。
- **峡谷阵风增强与冷启容差（`canyon_gust_norm`）**：阵风统一归一到 m/s（兼容 km/h、knots 与多种字段别名），按 `[5,10,15,20,25)` m/s 半开边界划分 W0–W5 风速档；同一阵风无论以 m/s 或 km/h 报送、无论分多少批到达，风速档、安全分加项与推荐顺序逐位一致。批次归并使用可合并的 Welford（并行 Chan 公式）与峰值归约，提供 Bessel 无偏方差；整体平移/等比放大后方差按 `a²` 变换、标准化名次不漂移。严格阵风门限（默认 15 m/s）早拦危险侧风，系统依据攀登次数与仰角占比为攀登稀少的仰角岩线计算有界冷启容差（硬顶 25 m/s 不可放宽），每条决策生成 SHA-256 可核对凭据并把 `evidence_bundle_hash` 写入哈希链台账。
- **万条观测单趟压测（`bench`）**：`process_rockwall_observations` 为固定标量状态的单趟 O(1) 额外内存内核，CLI `bench` 对拍物化多趟基线，默认 10000 条下中位提速约 7×（验收线 30%），并输出 tracemalloc 峰值与状态字节随 n 不变的内存凭据；`fuzz`/`fault-replay` 对单位互换、随机分批、仿射变换与冷启边界做对抗回放。
- **策略版本库与跨模块缓存失效（`ferrata_policy_vault`）**：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁实现岩质配额与避雷窗版本发布/回滚，并广播 `config_hash` 联动失效下游精排、重排与台账缓存。
- **防篡改排位审计台账（`cliff_rank_log`）**：维护 SHA-256 哈希链审计台账，支持完整性验签与临时文件 `fsync + os.replace` 原子 JSON 导出。
- **离线精排与空分片安全评测（`ferrata_ndcg_eval`）**：计算 `NDCG@k`、`MRR`、`PR-AUC` 与列表内多样性 `ILD`，显式隔离空相关集与全负样本分片，避免除零异常。

## 快速运行

```bash
# 运行标准场景与退化降级场景 CLI
PYTHONPATH=src python3 -m via_ferrata_rank.cli demo
PYTHONPATH=src python3 -m via_ferrata_rank.cli degraded

# 峡谷阵风：单位/批次一致性校准 + 冷启容差 + 证据导出与验签
PYTHONPATH=src python3 -m via_ferrata_rank.cli gust \
  --input sample_data/canyon_gust_scenario.json \
  --evidence-out /tmp/canyon_gust_evidence.json
PYTHONPATH=src python3 -m via_ferrata_rank.cli gust --verify-evidence /tmp/canyon_gust_evidence.json
PYTHONPATH=src python3 -m via_ferrata_rank.cli gust --selftest

# 一万条岩壁观测单趟性能/内存压测与对抗回放
PYTHONPATH=src python3 -m via_ferrata_rank.cli bench --count 10000
PYTHONPATH=src python3 -m via_ferrata_rank.cli fuzz --cases 2000
PYTHONPATH=src python3 -m via_ferrata_rank.cli fault-replay --cases 2000

# 从 JSON 端到端排单（可携带 wind_reports / wind_batches，单位可混用）
PYTHONPATH=src python3 -m via_ferrata_rank.cli rank --input sample_data/canyon_gust_scenario.json

# 启动 HTTP 服务（默认端口 23314 或容器内 8000）
PYTHONPATH=src python3 -m via_ferrata_rank.server --host 0.0.0.0 --port 23314

# 执行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## 容器化部署

```bash
docker compose up --build
```

健康检查端点：`GET /healthz`，路由清单：`GET /routes`。
