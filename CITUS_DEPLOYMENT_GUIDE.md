## DISTRIBUTED DATABASE ARCHITECTURE - IMPLEMENTATION GUIDE
## PostgreSQL Citus 5-Node Cluster + Ray Training Integration
## KidSafeVideo-Detector Project

---

### PART 1: DEPLOYMENT ARCHITECTURE

#### Cluster Components
```
┌─────────────────────────────────────────────────────────────┐
│                    CITUS COORDINATOR                         │
│                  (1 Master Node)                             │
│              Port 5432 (External API)                        │
│  - Route queries to workers                                  │
│  - Manage distributed transactions                           │
│  - Host reference table replicas (fusion_config, etc)        │
└─────────────────────────────────────────────────────────────┘
             │              │              │              │
      ┌──────▼──┐   ┌──────▼──┐   ┌──────▼──┐   ┌──────▼──┐
      │ WORKER 1│   │ WORKER 2│   │ WORKER 3│   │ WORKER 4│
      │Port5433 │   │Port5434 │   │Port5435 │   │Port5436 │
      │Shard: 0 │   │Shard: 1 │   │Shard: 2 │   │Shard: 3 │
      └─────────┘   └─────────┘   └─────────┘   └─────────┘
           │              │              │              │
     ┌─────────────────────────────────────────────────────┐
     │    Ray Training Workers (1-4)                       │
     │    - Connect to Coordinator (5432)                  │
     │    - Local reference table cache                    │
     │    - Batch write results                            │
     │    - Read co-located training samples               │
     └─────────────────────────────────────────────────────┘
```

#### Data Distribution

| Table | Distribution | Shards | Method | Benefit |
|-------|--------------|--------|--------|---------|
| `videos_meta` | Hash by `video_id` | 4 | Equal load | |
| `videos_content` | Hash by `video_id` | 4 | Co-located with meta | Lazy-load transcript |
| `training_samples_v2` | Hash by `video_id` | 4 | Co-located with videos | **Local JOIN** with video metadata |
| `predictions` | Hash by `video_id` | 4 | Parallel writes | Inference spread across workers |
| `training_metrics` | Hash by `model_id` | 4 | Parallel writes | All metrics for model → one shard |
| `sample_predictions` | Hash by `model_id` | 4 | Co-located with metrics | Error analysis grouped by model |
| `fusion_config` | **Reference** | 4x replicas | All workers | **Local read** from Ray (0 network) |
| `model_registry` | **Reference** | 4x replicas | All workers | **Local read** from Ray (0 network) |

---

### PART 2: STEP-BY-STEP DEPLOYMENT

#### **PHASE A: Infrastructure Setup (2 hours)**

**Step A.1: Prepare 5 Postgres Instances**

Option 1: Docker Compose (Development/Testing)
```bash
# Extend your docker-compose.yml with Citus services
docker-compose -f docker-compose.yml -f docker-compose.citus.yml up -d

# Verify all services started
docker-compose -f docker-compose.yml -f docker-compose.citus.yml ps
# Should show: postgres_coordinator (UP), postgres_worker_1-4 (UP)
```

Option 2: Cloud (Production)
- AWS RDS Citus: `aws rds create-db-instance --db-instance-class=db.r5.xlarge --engine=citus`
- Azure Database for PostgreSQL: `az postgres server create --resource-group ... --sku-name B_Gen5_2`
- Self-managed: 5x PostgreSQL 16 instances on VMs/K8s with Citus extension

**Step A.2: Verify Network Connectivity**

From coordinator node:
```bash
# Test connection to all workers
psql -h postgres_worker_1 -p 5432 -U video_classifier -d video_classifier -c "SELECT now()"
psql -h postgres_worker_2 -p 5432 -U video_classifier -d video_classifier -c "SELECT now()"
psql -h postgres_worker_3 -p 5432 -U video_classifier -d video_classifier -c "SELECT now()"
psql -h postgres_worker_4 -p 5432 -U video_classifier -d video_classifier -c "SELECT now()"
```

All should return current timestamp. If any fail, check:
- Docker network exists: `docker network ls | grep video_classifier_network`
- Security groups/firewall rules allow ingress on worker ports (5433-5436)
- Worker containers are running: `docker ps | grep citus_worker`

---

#### **PHASE B: Schema Distribution (1-2 hours)**

**Step B.1: Run Initialization Scripts (in order)**

On coordinator, connect as superuser:
```bash
psql -h postgres_coordinator -U video_classifier -d video_classifier
```

Then execute in sequence:
```sql
-- 1. Initialize Citus extension and register workers
\i docker/init-db/00-citus-init.sql

-- 2. Create distributed tables schema
\i docker/init-db/01-init-distributed.sql

-- 3. Configure sharding and colocation
\i docker/init-db/02-horizontal-fragmentation.sql

-- 4. Verify setup
\i docker/init-db/03-verify-citus.sql
```

**Expected Output:**
```
00-citus-init.sql:
  - CREATE EXTENSION citus;
  - SELECT * from citus_add_node(...) × 4  → (node_id, node_name, port)
  - SELECT citus_version() → citusdata/citus:12.1

01-init-distributed.sql:
  - CREATE TABLE videos_meta, videos_content, ... × 11 tables
  - CREATE TRIGGER × 4 for updated_at

02-horizontal-fragmentation.sql:
  - SELECT create_distributed_table('videos_meta', 'video_id') → OK
  - SELECT create_reference_table('fusion_config') → OK
  - Shard count verification: Total shards = 4 × (distributed tables) + 4 × (reference tables)
  - Colocation check: videos_meta, videos_content, training_samples_v2 same colocation group

03-verify-citus.sql:
  - citus_get_active_worker_nodes() → 4 rows (worker_1 to worker_4)
  - Shard distribution balance: each worker ~25% total size
  - Reference table replicas: fusion_config row count × 5 (1 coordinator + 4 workers)
```

**Step B.2: Migrate Existing Data (if upgrading from single-node)**

If you have existing data in single-node Postgres:

```bash
# 1. Backup single-node
pg_dump -h old_postgres_host -U video_classifier -d video_classifier > backup.sql

# 2. Extract data only (schema already in Citus)
grep "^COPY\|^INSERT" backup.sql > data_only.sql

# 3. Restore data to Citus coordinator
psql -h postgres_coordinator -U video_classifier -d video_classifier -f data_only.sql

# 4. Verify counts match
SELECT 
    'videos_meta' as table_name, count(*) as row_count FROM videos_meta
UNION ALL
SELECT 'training_samples_v2', count(*) FROM training_samples_v2
UNION ALL
SELECT 'predictions', count(*) FROM predictions;
```

**Step B.3: Verify Data Distribution**

```bash
psql -h postgres_coordinator -U video_classifier -d video_classifier

# Check shard balance (each worker should have ~25% of data)
SELECT 
    w.node_name,
    ROUND(100.0 * sum(s.shardlength) / (SELECT sum(shardlength) FROM pg_dist_shard), 2) as percent_total
FROM pg_dist_placement p
JOIN pg_dist_shard s ON p.shardid = s.shardid
JOIN pg_dist_node w ON p.nodeid = w.nodeid
GROUP BY w.node_name
ORDER BY node_name;

# If any shard >30% or <20%, rebalance:
SELECT rebalance_table_shards('videos_meta');
SELECT rebalance_table_shards('training_samples_v2');
SELECT rebalance_table_shards('predictions');
```

---

#### **PHASE C: Ray Worker Integration (1-2 hours)**

**Step C.1: Update Environment Variables**

Add to `.env`:
```bash
# Coordinator connection
POSTGRES_HOST=postgres_coordinator      # Change from 'localhost' or old postgres
POSTGRES_PORT=5432
POSTGRES_USER=video_classifier
POSTGRES_PASSWORD=changeme123
POSTGRES_DB=video_classifier

# Ray configuration
RAY_PRECOMPUTE_WORKERS=4
RAY_TRAIN_NUM_WORKERS=4
USE_RAY_DATA_PRECOMPUTE=true
USE_RAY_TRAIN_PIPELINE=true

# Citus-specific (optional)
CITUS_ISOLATION_LEVEL=REPEATABLE_READ
CITUS_CONNECTION_POOL_SIZE=5
```

**Step C.2: Update Database Client**

In `backend/common/io/database.py`, add Citus support:

```python
from backend.common.io.citus_client import CitusDatabaseClient

# Initialize Citus client (replaces or supplements existing DatabaseClient)
db = CitusDatabaseClient(pool_size=5)

# In training code, use:
# - db.get_training_samples_with_video_meta(split='train') for LOCAL JOIN
# - db.batch_insert_sample_predictions(model_id, predictions) for bulk write
# - db.get_fusion_weights(mode, class_name) for local cache read
```

**Step C.3: Integrate with Ray Training**

Update `backend/common/pipelines/train_with_advanced_fusion.py`:

```python
from backend.common.io.citus_client import RayWorkerDBContext

@ray.remote
def ray_train_worker(training_config, model_id, worker_id):
    """Ray worker training function with Citus integration."""
    
    # Initialize DB context (loads reference tables to memory)
    with RayWorkerDBContext(pool_size=5) as db:
        
        # 1. Read training samples (LOCAL JOIN — stays on worker shard)
        samples = db.get_training_samples_with_video_meta(split='train', limit=10000)
        logger.info(f"Worker {worker_id}: loaded {len(samples)} samples (LOCAL JOIN)")
        
        # 2. Lookup fusion weights from local cache (0 network cost)
        fusion_weights = db.get_fusion_weights('balanced', 'Aggressive')
        
        # 3. ... training loop ...
        
        # 4. Batch write predictions (1 round-trip to coordinator)
        epoch_predictions = [...]  # Collect all predictions from epoch
        db.batch_insert_sample_predictions(model_id, epoch_predictions)
        logger.info(f"Worker {worker_id}: wrote {len(epoch_predictions)} predictions")
        
        # 5. Batch write training metrics
        metrics = [...]  # Per-epoch metrics
        db.batch_insert_training_metrics(model_id, metrics)
        
        return model_id
```

---

### PART 3: VERIFICATION & TESTING

#### **Test 1: Local Join Performance**

```bash
psql -h postgres_coordinator -U video_classifier -d video_classifier

-- This query should execute ENTIRELY on one worker shard
-- Expected: <50ms for 10k samples (with index)
EXPLAIN (ANALYZE, COSTS, BUFFERS)
SELECT 
    ts.sample_id,
    ts.label,
    vm.filename,
    vm.status_preprocess
FROM training_samples_v2 ts
JOIN videos_meta vm ON ts.video_id = vm.video_id
WHERE ts.split = 'train'
LIMIT 10000;

-- Look for "Remote Scan" on single worker (good)
-- OR "Coordinator Task" (bad — data came to coordinator)
```

#### **Test 2: Reference Table Local Read**

```bash
# Connect to a worker node directly
psql -h postgres_worker_1 -p 5432 -U video_classifier -d video_classifier

-- This should be <1ms (local read, no network)
SELECT count(*) FROM fusion_config WHERE is_active = TRUE;

-- Compare with coordinator read (should be similar speed since replicated)
psql -h postgres_coordinator -U video_classifier -d video_classifier -c \
  "SELECT count(*) FROM fusion_config WHERE is_active = TRUE;"
```

#### **Test 3: Batch Write Throughput**

```bash
# Simulate Ray worker batch insert
psql -h postgres_coordinator -U video_classifier -d video_classifier

-- Insert 1000 sample predictions
\timing on

INSERT INTO sample_predictions 
(model_id, sample_id, true_label, predicted_label, confidence, split)
SELECT 
    1 as model_id,
    'sample_' || i::text as sample_id,
    (ARRAY['Aggressive', 'Sexual', 'Safe', 'Superstition'])[random() * 3 + 1] as true_label,
    (ARRAY['Aggressive', 'Sexual', 'Safe', 'Superstition'])[random() * 3 + 1] as predicted_label,
    random() as confidence,
    'train' as split
FROM generate_series(1, 1000) i;

-- Expected: <100ms for 1000 rows (distributed across 4 workers)
-- If >500ms: might indicate coordinator bottleneck
```

#### **Test 4: End-to-End Ray Training**

```bash
# Start training with 4 Ray workers
python -c "
import ray
from backend.common.pipelines.train_with_advanced_fusion import train_with_advanced_fusion

ray.init(num_cpus=4)

# Run training with Citus backend
model_id = train_with_advanced_fusion(
    training_config={
        'batch_size': 64,
        'learning_rate': 1e-4,
        'epochs': 5,
        'use_ray_data_precompute': True,
        'ray_precompute_workers': 4,
        'use_ray_train_pipeline': True,
        'ray_train_num_workers': 4,
        'db_backend': 'citus'  # Use Citus client
    }
)

print(f'Training complete. Model ID: {model_id}')
ray.shutdown()
"

# Monitor during run:
# - Check sample_predictions table growth: SELECT count(*) FROM sample_predictions
# - Monitor training_metrics: SELECT epoch, split, loss FROM training_metrics
# - Verify no bottleneck at coordinator (should see parallel writes)
```

---

### PART 4: TROUBLESHOOTING

#### **Problem: "Worker not responding" / Connection Timeout**

**Symptoms:**
- Queries hang or fail with "connection to worker failed"
- Coordinator can't reach worker nodes

**Solution:**
```bash
# 1. Verify worker is running
docker ps | grep citus_worker

# 2. Test network from coordinator
docker exec citus_coordinator ping postgres_worker_1

# 3. Check worker Postgres is accepting connections
docker exec citus_worker_1 psql -U video_classifier -d video_classifier -c "SELECT 1"

# 4. Verify Citus extension installed on worker
docker exec citus_worker_1 psql -U video_classifier -d video_classifier -c "CREATE EXTENSION IF NOT EXISTS citus"

# 5. Restart worker if needed
docker restart citus_worker_1
```

#### **Problem: "Unbalanced shard distribution" (one shard much larger)**

**Symptoms:**
- Query latency varies; some workers busy, others idle
- `pg_dist_shard` query shows >2x size difference

**Solution:**
```bash
# Trigger rebalancing
psql -h postgres_coordinator -U video_classifier -d video_classifier -c \
  "SELECT rebalance_table_shards('videos_meta'); SELECT rebalance_table_shards('training_samples_v2');"

# Monitor progress
psql -h postgres_coordinator -U video_classifier -d video_classifier -c \
  "SELECT * FROM get_rebalance_table_shards_plan('videos_meta');"
```

#### **Problem: "Reference table not replicated on worker"**

**Symptoms:**
- Ray worker gets "relation fusion_config does not exist" on worker node
- Only exists on coordinator

**Solution:**
```bash
# Verify reference table actually created on workers
psql -h postgres_worker_1 -U video_classifier -d video_classifier -c "SELECT count(*) FROM fusion_config;"

# If missing, recreate as reference table
psql -h postgres_coordinator -U video_classifier -d video_classifier -c \
  "SELECT create_reference_table('fusion_config');"

# Then verify replication
for i in 1 2 3 4; do
  echo "Worker $i:"
  docker exec citus_worker_$i psql -U video_classifier -d video_classifier -c "SELECT count(*) FROM fusion_config;"
done
```

#### **Problem: "Slow batch inserts" (writes taking >1s for 1000 rows)**

**Symptoms:**
- `INSERT` queries much slower than single-node
- Coordinator CPU spiking

**Solution:**
```bash
# 1. Check if writes are being routed properly (to workers, not coordinator)
EXPLAIN INSERT INTO sample_predictions (...) VALUES (...), (...), ...;
# Should show "Remote Modifying relation"

# 2. Enable connection pooling on coordinator (PgBouncer)
# docker-compose.yml:
#   pgbouncer:
#     image: pgbouncer:latest
#     environment:
#       DATABASES_HOST: postgres_coordinator
#       POOL_MODE: transaction
#       MAX_CLIENT_CONN: 1000

# 3. Increase Ray worker connection pool size
# In citus_client.py:
db = CitusDatabaseClient(pool_size=10)  # Increase from 5

# 4. Check pg logs for slow query warnings
docker exec citus_coordinator tail -f /var/log/postgresql/postgresql.log
```

---

### PART 5: PERFORMANCE OPTIMIZATION TIPS

#### **Tip 1: Minimize Coordinator Overhead**

✅ DO:
- Use batch writes (INSERT ... VALUES (...), (...), ...) instead of one-at-a-time
- Use co-located joins (filter by video_id, let data stay on shard)
- Cache reference tables in Ray worker memory

❌ DON'T:
- Send 10k separate INSERT queries (one per row)
- Join tables without matching distribution keys (forces data movement)
- Query model_registry one model at a time (batch load once at startup)

#### **Tip 2: Monitor & Alert**

Add monitoring (e.g., Prometheus scraping):
```sql
-- Query slow queries on coordinator
SELECT query, calls, mean_exec_time, max_exec_time FROM pg_stat_statements 
WHERE mean_exec_time > 100  -- >100ms
ORDER BY mean_exec_time DESC LIMIT 10;

-- Track shard imbalance
SELECT 
    max(shard_size) - min(shard_size) as imbalance_bytes
FROM (
    SELECT sum(shardlength) as shard_size
    FROM pg_dist_shard s
    JOIN pg_dist_placement p ON s.shardid = p.shardid
    GROUP BY p.nodeid
) t;

-- Alert if imbalance > 10% of mean
```

#### **Tip 3: Scale Beyond 4 Workers**

When ready to grow:
```bash
# Add 5th worker
psql -h postgres_coordinator -U video_classifier -d video_classifier -c \
  "SELECT * from citus_add_node('postgres_worker_5', 5437);"

# Increase shard count for new data distribution
SET citus.shard_count = 5;

# Rebalance existing tables to include new worker
SELECT rebalance_table_shards('videos_meta');
SELECT rebalance_table_shards('training_samples_v2');

# New data will automatically spread across 5 workers
```

---

### PART 6: MONITORING DASHBOARD QUERIES

Save these as views for monitoring:

```sql
-- View: Cluster Health
CREATE OR REPLACE VIEW cluster_health AS
SELECT 
    'Workers Online' as metric, count(*)::text as value
FROM citus_get_active_worker_nodes()
UNION ALL
SELECT 'Total Shards', count(*)::text FROM pg_dist_shard
UNION ALL
SELECT 'Distributed Tables', count(*)::text FROM citus_tables WHERE citus_table_type = 'distributed'
UNION ALL
SELECT 'Reference Tables', count(*)::text FROM citus_tables WHERE citus_table_type = 'reference';

-- View: Shard Utilization
CREATE OR REPLACE VIEW shard_utilization AS
SELECT 
    w.node_name,
    count(distinct p.shardid) as shard_count,
    ROUND(100.0 * sum(s.shardlength) / 1024.0 / 1024.0 / 1024.0, 2) as size_gb,
    ROUND(100.0 * sum(s.shardlength) / (SELECT sum(shardlength) FROM pg_dist_shard), 2) as percent_total
FROM pg_dist_placement p
JOIN pg_dist_shard s ON p.shardid = s.shardid
JOIN pg_dist_node w ON p.nodeid = w.nodeid
GROUP BY w.node_name
ORDER BY size_gb DESC;

-- View: Query Performance
CREATE OR REPLACE VIEW query_performance AS
SELECT 
    query,
    calls,
    ROUND(mean_exec_time::numeric, 2) as mean_ms,
    ROUND(max_exec_time::numeric, 2) as max_ms
FROM pg_stat_statements
WHERE query NOT LIKE '%pg_stat%'
ORDER BY mean_exec_time DESC
LIMIT 20;

-- Usage:
SELECT * FROM cluster_health;
SELECT * FROM shard_utilization;
SELECT * FROM query_performance;
```

---

### PART 7: EXPECTED PERFORMANCE GAINS

After deploying Citus (vs single-node Postgres):

| Scenario | Single-Node | Citus 4-Worker | Gain |
|----------|-------------|---|------|
| **Read training samples (1M rows)** | 5-10s | 1-3s | **5-10x** faster |
| **Batch write 10k predictions** | 500-1000ms | 50-100ms | **10x** faster |
| **Reference table lookup** | 50-100ms (network) | <1ms (local) | **50x** faster |
| **Inference on 100 videos/sec** | CPU bottleneck @ coordinator | Spread across 4 workers | Linear scaling |
| **Training epoch (100k samples)** | 15-20min (limited by I/O) | 5-8min (parallel processing) | **3-4x** faster |

---

### PART 8: NEXT STEPS

1. **Production Hardening**:
   - Add replica nodes (replication factor 2)
   - Set up automated backups (pg_dump or WAL archiving)
   - Configure connection pooling (PgBouncer) at coordinator

2. **Advanced Features**:
   - Add logical replication to standby Citus cluster (disaster recovery)
   - Implement sharding by `created_at` for auto-archival of old predictions
   - Use Citus columnar for data warehouse queries (if needed)

3. **Scaling**:
   - Monitor and add workers as data grows
   - Benchmark with production load (use `pgbench` or `tpcc`)
   - Consider Citus Cloud managed service for operational simplicity

---

### REFERENCE FILES

- **00-citus-init.sql**: Citus extension setup, worker registration
- **01-init-distributed.sql**: Schema with distributed table definitions
- **02-horizontal-fragmentation.sql**: Citus distribution & colocation config
- **03-verify-citus.sql**: Diagnostic and verification queries
- **citus_client.py**: Ray worker database integration (connection pool, batch writes, reference table caching)
- **docker-compose.citus.yml**: 5-node Citus Docker setup

---

### CONTACT & SUPPORT

For questions:
1. Check Citus docs: https://docs.citusdata.com
2. Review PostgreSQL performance tuning: https://wiki.postgresql.org/wiki/Performance_Optimization
3. Ray + Database integration: https://docs.ray.io/en/latest/data/getting-started.html
