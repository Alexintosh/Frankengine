# libinkling_comm

`inkling_comm::inkling_comm` is a standalone CMake target that produces `libinkling_comm.a`.
The public header is `inkling_comm/comm_backend.h`. The target links the CUDA Runtime, CUDA
Driver API and POSIX threads. Libibverbs is optional and enables the Dual-Spark RoCE backend
and its qualification tools.

From an engine CMake project, use `add_subdirectory(path/to/tp_comm)` and
`target_link_libraries(your_target PRIVATE inkling_comm::inkling_comm)`.
Compilation defaults to `sm_121a`. Set `INKLING_COMM_CUDA_ARCHITECTURES` to target another architecture
such as `100a` or `120a`, or pass a semicolon-separated list.

## Runtime contract

- Create the backend before capture. Supply the largest byte payload per rank, and stable layout,
  checkpoint and schedule hashes for rendezvous. Use the same operation order, shapes and
  `CollectiveSite` values on every rank. Captured device addresses must remain valid across replays.
- Serialize eager enqueues and graph replays on one CUDA stream chain per rank. AllReduce supports
  matching source and destination addresses. Rank-order gather produces a packed record for each rank.
  Row gather takes packed local FP32 rows and puts the columns into rank order on the root, using
  the configured root row stride. Non-root ranks can pass an empty destination.
- TP=1 bypasses communication. Matching source/destination addresses are a no-op and separate
  buffers use stream-ordered copies.
- Check `status()` after the replay-completion event and before publishing results. Device-side
  consumers can acquire-load each available word from `device_health()`. A nonzero word is terminal.
  Quiesce queued work on every rank before destroying the backend. Recreate the communicator after a failure.
- The RoCE proxy measures CPU time, bytes posted/received (including transport headers), and the first
  receive CQE observed on dual-rail operations. `last_trace()` is available with tracing enabled.
  Read it after completion and compare GPU times only with GPU times, and host times only with host
  times on the same rank.

The factory reads `INKLING_COMM_RANK`, `INKLING_COMM_WORLD_SIZE`, `INKLING_COMM_CUDA_DEVICE`,
`INKLING_COMM_RENDEZVOUS_IP`, `INKLING_COMM_PORT`, `INKLING_COMM_RAILS`,
`INKLING_COMM_PROXY_CPU`, `INKLING_COMM_BOOTSTRAP_TIMEOUT_MS`, `INKLING_COMM_TIMEOUT_MS`,
`INKLING_COMM_TRACE` and
`INKLING_COMM_VISIBILITY` (`direct`, `cache_bypass`, `host_bounce`).
`INKLING_COMM_BACKEND` defaults to `auto`.

- `single` for TP=1. The factory uses it whenever world size is 1.
- `roce_uma` for TP=2 across Dual-Spark nodes. With libibverbs available, `auto` retains
  this backend for world size 2 when fewer than two local CUDA devices are visible.
- `nvls` for TP=2, 4 or 8 with multicast-capable GPUs in the same NVLink clique.
- `p2p` for TP=2, 4 or 8 with direct CUDA peer access between all participating GPUs.
  For intra-node runs, `auto` selects `nvls` when every participating GPU supports
  multicast and `p2p` otherwise.
- `loopback` for testing TP=2, 4 or 8 with one CUDA GPU and one process. Construct each
  rank in its own thread and submit work on a separate stream per rank.

For `nvls` and `p2p`, choose a unique `INKLING_COMM_PORT` per communicator. Ranks use
that port as a socket name in `INKLING_COMM_BOOTSTRAP_DIR` (default
`/tmp/inkling_comm_bootstrap`) to validate the plan and exchange CUDA allocation descriptors.
Start the ranks with the same user and a shared view of that local directory.

For `roce_uma`, each `INKLING_COMM_RAIL1` / `INKLING_COMM_RAIL2` prefix takes `_DEVICE`, `_RANK0_IP`,
`_RANK1_IP`, `_PORT` and `_GID`. A GID index of `-1` scans for the configured IPv4 RoCEv2 GID.
Defaults match the two Spark nodes.

## RoCE slot lifetime

Each rank publishes the next execution epoch only after the preceding collective's GPU receive phase completes.
A receive at epoch *n* is gated on the peer's publish for *n*. When a peer publishes *n+2*, it has
already received *n+1* from this rank, so this rank has consumed *n*. Two alternating RX slots are
therefore sufficient to guard against overwrite. Every operation uses a bidirectional wire
exchange, including a header-only send when a rank has no payload. Local send CQ completion gates
TX slot reuse and incoming completions on all participating rails gate GPU receipt. The GPU stages the wire header alongside the payload before publication. The header checks the session, full epoch, shape and collective site even when the 30-bit immediate
sequence tag wraps.

## Single-GPU qualification

Build with `INKLING_COMM_BUILD_TOOLS=ON` and run `ctest --test-dir build -R test_comm_tpN
--output-on-failure`. The test uses one GPU to check TP=1, 2, 4 and 8 collectives
both eagerly and across repeated CUDA Graph launches. The `test_intra_node_bootstrap`
test covers cross-process descriptor exchange and rendezvous failures on CPU.

## Spark qualification

Build and deploy the test binaries from rank0.

```sh
cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ssh worker-node mkdir -p /tmp/inkling_tp_comm
scp build/{test_comm_backend,test_uma_visibility,bench_roce_uma_graph} \
    worker-node:/tmp/inkling_tp_comm/
mkdir -p logs
tools/run_pair.sh test_comm_backend 2 direct logs/smoke smoke
INKLING_COMM_TRACE=1 INKLING_COMM_TEST_RAIL_GAP_US=18 INKLING_COMM_TEST_RANK_GAP_US=11 \
    tools/run_pair.sh test_uma_visibility 2 direct logs/visibility-direct 4096
tools/run_pair.sh bench_roce_uma_graph 1 direct logs/graph-single 0
tools/run_pair.sh bench_roce_uma_graph 2 direct logs/graph-dual 10000
python3 tools/summarize_graph.py logs/graph-single logs/graph-dual
```

The runner holds `/tmp/frankengine_gpu.lock` for both test ranks. Each benchmark width uses one captured
graph, 30 warmups and 200 measured launches. The numeric argument adds untimed, verified
qualification launches per width. The CSV retains 200 measured samples per rank. Optional fault and
stagger injection is built only when `INKLING_COMM_BUILD_TOOLS` is enabled.
