# nn20db - persistent vector search for small offline devices

![Linux SDK](https://img.shields.io/badge/Linux-SDK%201.5.2-2ea44f)
![ESP32--P4 SDK](https://img.shields.io/badge/ESP32-SDK%201.5.2-e5532d)
![Python API](https://img.shields.io/badge/Python-API-3776ab)
![Index](https://img.shields.io/badge/Index-HNSW-7c3aed)
![Storage](https://img.shields.io/badge/Storage-LFS%20%2F%20NAND-f59e0b)

**nn20db** C static library, no dependencies, enables million-scale vector search on small devices.

It runs on Linux and embedded hardware such as the **ESP32-S3** and **ESP32-P4**, searches directly from low-cost persistent storage, and is designed for datasets that are **far larger than available RAM**. The goal is simple: local vector search without a server, cloud service, GPU, or large memory budget.

This repository is the public SDK/demo shell for `nn20db`. It contains install tooling, demo applications, Python bindings, and release notes. The proprietary static libraries are not committed to this repository; they are installed into `sdk/<target>/current` from SDK tarballs.

> Status: **beta SDK release**. The API and demo layout may still evolve.

### What's new in v1.5.2

- **Read-only HNSW.** Sync and close leave `ep.bin` untouched on a read-only handle. On Linux, a writable handle stages entry-point updates and atomically replaces the file.
- **LFS errors during HNSW search.** The search now returns storage corruption and I/O errors it encounters during traversal. A zeroed LFS record header now returns `NN20DB_ERROR_CORRUPTED_DATA`. Keep file checksums for detecting payload-only corruption and for verifying records a search may never read.
- **SDK diagnostics.** Linux, ESP32-P4 and ESP32-S3 diagnostics use relative source paths.

[Download SDK v1.5.2](https://github.com/brunokeymolen/nn20db-sdk/releases/tag/release-1.5.2)

### What's new in v1.5.1

- **Linux HNSW batch insertion.** Workers now share one node cache on writable LFS indexes. Set `tuning.hnsw_node_cache_capacity` once per handle. A value of `0` selects 512 nodes. As workers use more of the cache, resident memory can increase.
- **SIFT-128 results.** With eight threads and a 10,000-node cache, throughput rose from 666 to 1,491 inserts/s compared with v1.5.0. With 128 nodes it rose from 681 to 719 inserts/s. All four runs reached 98.35% recall@10 after reopening. These measurements used 10,000 vectors on Linux with an SSD and OS page caching.
- **LFS recovery on all targets.** Reopening a log with variable-length edge records could drop the last complete update, including a deletion. v1.5.1 preserves complete records without changing the file format. Upgrade before reopening affected databases. If an earlier version already truncated an update, restore an intact backup or rebuild from the original data.

[Download SDK v1.5.1](https://github.com/brunokeymolen/nn20db-sdk/releases/tag/release-1.5.1)

### What's new in v1.5.0

- **Parallel HNSW batch insertion on Linux.** The C API adds `nn20db_vector_add_batch` for writable LFS and memory-backed indexes. Set `storage.cache.enabled = 0`, keep `search_threads = 1`, and pass the desired thread count to the batch call. Give one caller exclusive use of the handle.
- **Disk-backed SIFT benchmark.** Four threads reached 726 inserts/sec versus 287 serial, a 2.53× speedup on a 10,000-vector subset. Peak engine allocation was 995 KiB for a 9.1 MiB index and recall@10 was 98.35% after reopening. The Linux host used an SSD and OS page caching. ESP32 batch insertion is serial.
- **Raise HNSW query depth on reopen.** Set a higher `index.hnsw.ef_search` in `nn20db_open_with_config` to raise the default on that handle and increase its search limit if needed. The index can be reopened without rebuilding it.
- **Packaged guides.** See `include/MULTITHREADING.md` for a complete C example and `include/CONFIGURATION.md` for the HNSW search limit.

[Download SDK v1.5.0](https://github.com/brunokeymolen/nn20db-sdk/releases/tag/release-1.5.0)

### What's new in v1.4.0

- **Vector delete** - `nn20db_vector_remove()` (Python: `db.remove(id)`) now works on HNSW indexes, for both memory and LFS storage.
Deleted vectors no longer appear in search results, and the delete is durable after a sync or close. Existing databases keep working, the on-disk format is unchanged.
- **Better graphs with `diversity_alpha = 0`** - inserts linked new vectors to the farthest candidates instead of the closest. Databases built with this setting should be rebuilt.
- **Fixes** - wide searches no longer fail with `STORAGE_FULL`; memory leaks and an out-of-bounds read in the linear index are gone.

<table>
  <tr>
    <td><a href="https://www.youtube.com/watch?v=DM6ovzfl5wA"><img src="https://img.youtube.com/vi/DM6ovzfl5wA/0.jpg" width="400"/></a></td>
    <td><a href="https://www.youtube.com/watch?v=uMlM1yzEbDw"><img src="https://img.youtube.com/vi/uMlM1yzEbDw/0.jpg" width="400"/></a></td>
  </tr>
</table>
<sub>⚡ demo videos are with v1.1.0 and RW settings, search time is significally reduced using the v1.2.0 RO option.</sub>

## Performance

k = 10, ef_search=14, 64

| Target   |  Dataset | Vectors | Dim | Storage  | RAM budget | Recall | Queries | v1.1.0 - Avg query time | v1.2.0 - Avg query time |
| -------- | -------: | ------: | --: | -------- | ---------: | -----: | ------: | ----------:    | ----------:    |
| ESP32-P4 (v1.0) | SIFT-128 |      1M | 128 | SD 4bit  |    ~2.5 MB |    88% |     100 |     5.7 sec    |   1.5 sec  |
| ESP32-P4 (v1.0)| SIFT-128 |      1M | 128 | SD 4bit  |    ~2.5 MB |    98% |     100 |    15.2 sec  |  3.9 sec  |    |
| ESP32-S3 | SIFT-128 |      1M | 128 | SD 1bit  |     ~<1 MB |    88% |     100 |     7.7 sec    | 1.7 sec |
| ESP32-S3 | SIFT-128 |      1M | 128 | SD 1bit  |     <8 MB |    98% |     100 |    20.4 sec    | 4.3 sec |
| ESP32-S3 | SIFT-128 |      1M | 128 | SD 4bit  |     <8 MB  |    98% |     100 |    -    |  2.7 sec |
| ESP32-S3 | SIFT-128 |      1M | 128 | SD 4bit  |     <8 MB  |    88% |     100 |    -    |  1.0 sec |
| Linux    | SIFT-128 |      1M | 128 | SSD      |    ~4.1 GB |    85% |   10000 |     0.8 ms     |
| Linux    | SIFT-128 |      1M | 128 | SSD      |    ~4.1 GB |    98% |   10000 |     1.7 ms     |

*<sup>Indicative figures from manual cold-start tests. RAM budget refers to the main memory reserved for LSF, caching, and search; runtime usage will be slightly higher. Optimizations and results vary by use case. v1.2.0 uses the NN20DB_STORAGE_FLAGS_READ_ONLY flag.</sup>

---

## Current limitations

- The SDK is currently beta.
- The public repository does not contain the source code of the proprietary static libraries. Binary distributions are available via GitHub Releases.
- ESP32 demos for v1.2.0 are tested in search-only (RO) mode by design, adding vectors on esp32 is possible but it can get slow, demos for v1.0.0 are in RW mode but focuses on read performance only. It is suggested to add sporadically.
- Large indexes should currently be built on Linux and copied to the target device.
- Multi-threaded search is not implemented yet; use `search_threads = 1`.
- Delete marks HNSW vectors as removed but does not reclaim their storage, and searches slow down as the deleted share grows. Rebuild the database if most of it was deleted. Once a database contains deletes, use SDK v1.4.0 or later to search it: older versions still return the deleted vectors.
- Delete is not available for linear indexes on LFS storage.

---


## Why nn20db?

Most vector databases are designed for servers.

`nn20db` is built for a different problem:

> **How do you search a large vector index when the device has limited RAM, limited CPU, and no cloud connection - while preserving high recall and search quality?**

Typical use cases include:

- edge AI search
- local-first semantic search
- embedded retrieval systems
- ESP32 experiments with large persistent indexes
- Linux-to-embedded workflows where the index is built on Linux and searched on-device

---

## When should you use nn20db?

Use nn20db when:
- the vector index is larger than available RAM
- the device must work offline
- the target is Linux or embedded hardware such as ESP32
- search latency in the sub-second-to-several-second range is acceptable in exchange for low-cost hardware and storage
- the index can be built on Linux and copied to the device

Do not use nn20db if:
- you need the fastest possible server-side vector search
- you need a cloud/vector database ecosystem
- you need heavy concurrent writes
- you need sub-millisecond or high-QPS search



## How is this different from other vector databases?

Most existing vector-search systems assume a very different environment: abundant RAM, fast storage, server-class CPUs, or managed infrastructure.

nn20db is focused on a narrower problem: searching large persistent HNSW indexes on very small offline devices, where the full index does not fit in RAM and storage is slow or cheap.

It is a trade-off: nn20db is not designed to win QPS benchmarks. It is designed to make useful vector search possible in places where typical vector databases are too large, too memory-hungry, or require infrastructure that is not available.


## Key features

- **Million-scale vector search**
- **Persistent HNSW index**
- **Works beyond available RAM**
- **Linux and ESP32-P4 and ESP32-S3 SDK builds**
- **Static C library + public headers**
- **Python wrapper for Linux experiments**
- **Search-only embedded demos using indexes built on Linux**
- **Multiple metrics**, including Euclidean, cosine, dot product, Manhattan, Hamming, and Jaccard
- **Offline-first design** — no cloud dependency

---

## Supported targets

| Target | Tested environment |
|---|---|
| Linux | Ubuntu 24.04 |
| ESP32-S3 | Espressif ESP-IDF v5.x |
| ESP32-P4 | Espressif ESP-IDF v5.x |

The current local SDK layout uses:

```text
sdk/linux/current  -> Linux SDK
sdk/esp32/current  -> ESP32-[P4|S3] SDK
```

---

## Repository layout

| Path | Purpose |
|---|---|
| `scripts/install-sdk.sh` | Installs a Linux or ESP32 SDK tarball from a local path or release URL. |
| `api/python/` | Minimal Python API wrapper around the Linux SDK. |
| `demos/geo/linux/python/` | GeoNames nearest-city demo; builds a persistent 10k-city index on Linux. |
| `demos/geo/esp32/` | ESP32 search-only version of the GeoNames demo. |
| `demos/sift128/linux/sift_persistent/` | Linux SIFT-128 persistent HNSW recall demo. |
| `demos/sift128/esp32/sift_persistent_search/` | ESP32 search-only SIFT-128 recall demo. |
| `sdk/` | Local SDK install location. Generated after installing SDK tarballs. |

Generated SDK payloads, build outputs, downloaded datasets, and generated databases are intentionally left out of git.

---

## Install the SDK

Install from local tarballs:

```bash
./scripts/install-sdk.sh linux /path/to/nn20db-sdk-linux-<version>.tar.gz
./scripts/install-sdk.sh esp32 /path/to/nn20db-sdk-esp32<type>-<version>.tar.gz
```

Install from GitHub release asset URLs:

```bash
./scripts/install-sdk.sh linux \
  https://github.com/brunokeymolen/nn20db-sdk/releases/download/<tag>/nn20db-sdk-linux-<version>.tar.gz

./scripts/install-sdk.sh esp32 \
  https://github.com/brunokeymolen/nn20db-sdk/releases/download/<tag>/nn20db-sdk-esp32<type>-<version>.tar.gz
```

The installer unpacks the tarball under:

```text
sdk/<target>/
```

and updates:

```text
sdk/<target>/current
```

to point to the installed version.

Expected SDK contents:

| Target | Expected contents |
|---|---|
| Linux | `include/`, `cmake/`, `linux/x86_64-linux-gnu/lib/libnn20db.a`, `linux/x86_64-linux-gnu/pkgconfig/nn20db.pc` |
| ESP32-P4 | `esp32/component/nn20db/include`, `esp32/component/nn20db/lib/esp32p4/libnn20db.a` |

---

## Quick start: GeoNames demo

The easiest demo is the Linux/Python GeoNames demo.

It downloads the GeoNames `cities15000` dataset, indexes the first 10,000 cities as 3D unit-sphere vectors, and runs nearest-city queries for Brussels, Paris, New York, and Tokyo.

First build the Python wrapper:

```bash
make -C api/python
```

Then run:

```bash
python demos/geo/linux/python/demo_geonames_10k.py
```

Rebuild the index from scratch:

```bash
python demos/geo/linux/python/demo_geonames_10k.py --rebuild
```

Useful options:

```text
--max-cities N   Index only the first N cities; default: 10000
--top-k K        Return K nearest neighbours; default: 10
--rebuild        Delete and recreate the index
```

The generated database is stored under:

```text
demos/geo/linux/python/data/geo10k
```

To run the same data on ESP32, copy that directory to the SD card as:

```text
/nand0/geo10k
```

Then build and flash:

```bash
cd demos/geo/esp32
make build
make flash-monitor
```

Use `PORT=/dev/ttyUSB0` or another serial device if needed.

---

## SIFT-128 recall demo

The Linux SIFT demo builds or reopens a persistent HNSW index from the ANN Benchmarks `sift-128-euclidean.hdf5` dataset and prints recall against the ground-truth neighbours.

```bash
cd demos/sift128/linux/sift_persistent
make
./sift_persistent_demo /path/to/sift-128-euclidean.hdf5 ./db/sift128
```

Optional: limit the number of test queries:

```bash
./sift_persistent_demo /path/to/sift-128-euclidean.hdf5 ./db/sift128 250
```

To run the same index on ESP32, copy the generated database directory to the SD card as:

```text
/nand0/sift128
```

Then build and flash:

```bash
cd demos/sift128/esp32/sift_persistent_search
make build
make flash-monitor
```

The ESP32 demos are intentionally search-only. The SDK exposes insertion APIs on ESP32 too, but these demos build databases on Linux because inserts are much slower on constrained flash/SD storage.

---

## Architecture overview

`nn20db` is configured at database-open time with a single `nn20db_config` structure.

```mermaid
flowchart LR
  classDef app fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef core fill:#ede9fe,stroke:#7c3aed,color:#0f172a
  classDef index fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef storage fill:#ffedd5,stroke:#f97316,color:#0f172a
  classDef metric fill:#fce7f3,stroke:#db2777,color:#0f172a
  classDef cache fill:#fef9c3,stroke:#ca8a04,color:#0f172a

  App[Application]:::app --> API[Public C API]:::app
  API --> Core[DB core]:::core
  Core --> Config[Config + logger]:::core
  Core --> Index[Index layer]:::index
  Core --> Storage[Storage layer]:::storage
  Core --> Metric[Distance metric]:::metric

  Index --> Linear[Linear scan]:::index
  Index --> HNSW[HNSW graph]:::index
  HNSW --> HNSWCache[Entry-point read cache]:::cache

  Storage --> Cache[Optional storage cache]:::cache
  Cache --> Memory[Memory backend]:::storage
  Cache --> LFS[LFS backend]:::storage
  LFS --> LaneCache[Lane write cache]:::cache
  LFS --> ReadPath[Read-ahead + object caches]:::cache
```

The public API drives the DB core through operations such as create/open, add vector, search, get vector, remove, sync, and compact.

The DB core owns the selected index, storage backend, metric implementation, vector shape, metadata size, and logger configuration.

---

## Index layer

The index is selected with `cfg.index.type`:

| Type | Description |
|---|---|
| `NN20DB_INDEX_LINEAR_CONFIG` | Brute-force scan, useful for small data or testing. |
| `NN20DB_INDEX_HNSW_CONFIG` | Hierarchical Navigable Small World graph for approximate nearest-neighbour search. |

HNSW keeps graph nodes in storage. On reopen it warms a node cache near the graph entry point. Set `tuning.hnsw_node_cache_capacity` to the number of nodes that fit your RAM budget. Zero selects 512 nodes.

On Linux, workers in `nn20db_vector_add_batch()` share this cache on writable LFS indexes. The writer refreshes it between groups. Give the batch call exclusive access to the handle and pass the worker count directly to it. Keep `index.hnsw.search_threads = 1` and disable the separate storage cache with `storage.cache.enabled = 0`. Use one thread on ESP32 or with product quantization. See the packaged `MULTITHREADING.md` for the C example and memory measurements.

Main HNSW options:

| Option | Meaning |
|---|---|
| `search_threads` | Parallel search threads; `0` uses the default. Multi-threaded search is not implemented yet, so use `1`. |
| `max_levels` | Maximum number of HNSW graph levels. |
| `diversity_alpha` | Neighbour diversity heuristic relaxation; `0.0` disables it, `1.0` is strict, values above `1.0` are more relaxed. |
| `search_seen_set_capacity` | Initial capacity for the search visited set; `0` sizes it automatically. |
| `ef_search` | Candidate list size during search; higher improves recall at higher latency. |
| `level_config[n].M` | Maximum graph connections per node at level `n`. |
| `level_config[n].ef_construction` | Candidate list size during insertion; higher improves graph quality but slows builds. |

Mental model:

- `M` controls graph connectivity.
- `ef_construction` controls build quality.
- `ef_search` controls search effort.
- `k` controls how many results the caller asks for.

---

## Storage layer

The storage layer is selected with `cfg.storage.type`:

| Type | Description |
|---|---|
| `NN20DB_STORAGE_MEMORY_CONFIG` | Segment-based RAM storage; optionally backed by a device path in the current header. |
| `NN20DB_STORAGE_LFS_CONFIG` | Log-structured and lane-based filesystem backend. |

The optional storage-cache decorator wraps any backend:

| Option | Meaning |
|---|---|
| `cache.enabled` | Enables the in-RAM read cache. |
| `cache.max_entries` | Maximum cached object count; `0` uses the default of 256. |
| `cache.max_object_size_bytes` | Maximum cached object size; with LFS, `0` inherits `lfs.object_cache_size_bytes`. |

The LFS backend stores append-only lane files plus update logs. Writes are coalesced through per-lane write buffers. Reads use read-ahead, object pointer slots, merged-object caching, and log-index lookups so updates can be merged with base objects without rewriting whole lanes immediately.

Important LFS options:

| Option | Meaning |
|---|---|
| `lfs.device_path` | Database path or device path. |
| `lfs.mount_point` | Platform mount point; empty means no platform mount is needed. |
| `lfs.lane_cache_size_kb` | Per-lane write buffer size. |
| `lfs.lane_size_mb` | Maximum lane file size. |
| `lfs.log_size_mb` | Update-log budget; `0` uses the backend default. |
| `lfs.log_index_buckets` | Per-lane log-index hash buckets. |
| `lfs.object_cache_size_bytes` | Per-slot object cache size; four rotating slots are allocated. |
| `lfs.read_ahead_size_bytes` | Opportunistic read-ahead per object read; `0` uses the default. |
| `lfs.block_size` | I/O alignment boundary; `0` uses the default. |
| `lfs.flags` | Storage flags, including `NN20DB_STORAGE_FLAGS_DISABLE_CRC`. |

---

## Vector and metric options

Each database has a fixed vector shape:

| Option | Meaning |
|---|---|
| `vector.type` | `NN20DB_DIMENSION_FLOAT32_CONFIG` or `NN20DB_DIMENSION_BIT_CONFIG`. |
| `vector.dimension` | Number of dimensions per vector. |
| `vector.metadata_size` | Application metadata bytes stored alongside each vector. |

Supported metric types in the current SDK header:

| Metric | Notes |
|---|---|
| `METRIC_COSINE_CONFIG` | Cosine distance. |
| `METRIC_EUCLIDEAN_CONFIG` | Euclidean/L2 distance. |
| `METRIC_EUCLIDEAN_AVX2_CONFIG` | AVX2-accelerated Euclidean distance on x86_64. |
| `METRIC_DOT_PRODUCT_CONFIG` | Dot product / inner product. |
| `METRIC_MANHATTAN_CONFIG` | Manhattan/L1 distance. |
| `METRIC_HAMMING_CONFIG` | Hamming distance for binary vectors. |
| `METRIC_JACCARD_CONFIG` | Jaccard distance. |
| `METRIC_COSINE_F32_CONFIG` | Single-precision cosine, preferred on ESP32 hardware FPU. |
| `METRIC_EUCLIDEAN_F32_CONFIG` | Single-precision Euclidean, preferred on ESP32 hardware FPU. |

---

## Logger

`cfg.logger` can override the global logger:

| Option | Meaning |
|---|---|
| `logger.enabled` | `0` leaves logger settings unchanged; `1` applies this config. |
| `logger.level` | Minimum emitted log level. |
| `logger.path` | Log file path; empty uses the SDK default. |


---

## License

The SDK and pre-compiled binaries released here can be used freely for private and educational use.

Commercial use requires prior written agreement.

The software is provided **as is**, without warranty of any kind. The author makes no guarantees regarding reliability, correctness, fitness for a particular purpose, or continued availability of the SDK.

Author: Bruno Keymolen  
Contact: bruno.keymolen@gmail.com
