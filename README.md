# APEX: Adaptive Variable-wise Parallel Execution for Worst-Case Optimal Joins on Graph Queries

APEX is a multi-threaded RDF graph query engine built around worst-case optimal joins (WCOJ). It combines variable-wise parallel execution, adaptive Candidate Prefix Graph (CPG) storage, dependency-source / Bloom-filter pruning, dynamic variable ordering (heuristic and optional RL-based), and an integrated HTTP server with a Web Query Studio.

For the formal algorithm description and asymptotic complexity analysis, see [APEX_technical_report.pdf](time_complexity/APEX_technical_report.pdf).

---

## Key Features

- **Compressed Trie-based RDF Index**: Builds SPO/OPS Characteristic Sets, DAA arrays, and StreamVByte-compressed predicate indexes directly from N-Triples (`.nt`).
- **Variable-wise Parallel WCOJ**: Executes Leapfrog Triejoin (LFTJ) in parallel across variables with adaptive CPG storage, dependency-source detection, and Bloom-filter pruning.
- **Dynamic Variable Ordering**: Uses dynamic heuristic ordering by default, with optional GNN + PPO reinforcement-learning ordering via Unix Domain Sockets (`train` / `test`).
- **Integrated HTTP Server & Web Studio**: Single-binary `apex server` providing REST APIs for database lifecycle management, chunked `.nt` upload, and interactive SPARQL querying.

---

## Requirements

- Linux with a C++20 compiler (GCC 11+ / Clang 14+)
- CMake >= 3.16
- Intel oneTBB (`libtbb-dev`)
- *(Optional, for RL variable ordering)* Python 3.10+, PyTorch, and PyTorch Geometric (`torch-geometric`)

---

## Build

```bash
git clone git@github.com:MKMaS-GUET/APEX.git
cd APEX
git submodule update --init --recursive
sudo apt install -y libtbb-dev

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Or run the helper script:

```bash
./scripts/build.sh
```

The compiled executable is placed at `./bin/apex`.

---

## CLI Usage

```bash
./bin/apex <command> [options]
```

Supported commands: `build`, `query`, `train`, `test`, `server`.

> All commands accept `-d/--database` as either a database name (resolved under `./DB_DATA_ARCHIVE/<NAME>`) or an explicit directory path containing `/` (e.g., `data/DB_DATA_ARCHIVE/wdbench`).

### 1. Build Database

```bash
./bin/apex build -d <DATABASE> -f <DATA_FILE.nt>
```

Examples:

```bash
# Stores index under ./DB_DATA_ARCHIVE/mydb/
./bin/apex build -d mydb -f data.nt

# Stores index at an explicit path
./bin/apex build -d data/DB_DATA_ARCHIVE/wdbench -f data/truthy_direct_properties.nt
```

### 2. Query Database (Dynamic Heuristic Ordering)

```bash
./bin/apex query -d <DATABASE> -f <QUERY_FILE> [-t <THREADS>] [--no-print]
```

By default, `apex query` loads the string dictionary, prints query result rows, and reports per-query and average stage timings (`execute`, `traverse`, `gen_result`, `total`). Pass `--no-print` to skip result printing when benchmarking latency.

### 3. Train & Test RL Variable Ordering Model

Start the Python RL ordering service first (communicates over `/tmp/apex_cpp.sock` and `/tmp/apex_py.sock`):

```bash
python3 src/query/variable_order/generate_order.py
```

Then run training followed by evaluation:

```bash
./bin/apex train -d data/DB_DATA_ARCHIVE/wgpb -f queries/wgpb/train.txt -t 32
./bin/apex test  -d data/DB_DATA_ARCHIVE/wgpb -f queries/wgpb/full_test/full_test.txt -t 32
```

By default, `apex train` and `apex test` do not print result rows; pass `-p` / `--print` to `apex test` to print results.

### 4. Start HTTP Server & Web UI

```bash
./bin/apex server [options]
```

Examples:

```bash
# Default: 0.0.0.0:8080, data dir ./DB_DATA_ARCHIVE
./bin/apex server

# Custom data directory and preloaded database
./bin/apex server --host 127.0.0.1 --port 8080 -t 32 --data-dir data/DB_DATA_ARCHIVE -d wgpb
```

Open `http://<host>:<port>/apex/ui/` in a browser to access **APEX Query Studio**.

---

## Unified CLI Options

| Option | Commands | Default | Description |
| --- | --- | --- | --- |
| `-d`, `--database <PATH\|NAME>` | `build`, `query`, `train`, `test`, `server` | *(required except `server`)* | Database name or path; optional initial DB to load for `server` |
| `-f`, `--file <FILE>` | `build`, `query`, `train`, `test` | *(required)* | Input `.nt` data file (`build`) or SPARQL query file |
| `-t`, `--threads <NUM>` | `query`, `train`, `test`, `server` | `32` | Number of query execution threads |
| `-p`, `--print` | `query`, `test` | on (`query`), off (`test`) | Print query result rows |
| `--no-print` | `query`, `test` | — | Disable result row printing |
| `--host <HOST>` | `server` | `0.0.0.0` | HTTP server bind address |
| `--port <PORT>` | `server` | `8080` | HTTP server bind port (`1–65535`) |
| `--data-dir <DIR>` | `server` | `./DB_DATA_ARCHIVE` | Archive directory scanned and managed by the HTTP server |
| `--max-upload-mb <NUM>` | `server` | `20480` | Maximum HTTP upload payload size in MB |
| `-h`, `--help` | all | — | Show help message |

---

## HTTP API Overview

| Method & Endpoint | Description |
| --- | --- |
| `GET /healthz` | Health check (`{"status":"ok"}`) |
| `GET /apex/ui/` | Web Query Studio frontend |
| `GET /apex/databases` | List existing/loaded databases, metadata stats, and disk usage |
| `GET /apex/database` | Get currently active database and stats |
| `POST /apex/databases/upload/init` | Initialize a chunked `.nt` upload session |
| `POST /apex/databases/upload/chunk` | Append an upload chunk (`multipart/form-data` or JSON) |
| `POST /apex/databases/create` | Validate `.nt`, build index, and activate the new database |
| `GET /apex/databases/create/progress` | Poll active database build progress |
| `POST /apex/databases/create/cancel` | Cancel an in-progress upload/build and clean temporary files |
| `POST /apex/databases/load` | Load and switch active database (`{"database":"<name>"}`) |
| `POST /apex/databases/delete` | Safely unload and delete a database (`{"database":"<name>"}`) |
| `GET/POST /apex/query` (`/apex/sparql`) | Execute a SPARQL query (`query`, optional `database`, optional `max_rows` up to `10000`) |

---

## Project Layout

```text
APEX/
├── include/               # Public C++ headers (dictionary, index, parser, query, exec, utils)
├── src/
│   ├── dictionary/        # Hash & entity dictionary builder/reader
│   ├── index/             # SPO/OPS Characteristic Sets, DAA, predicate index
│   ├── parser/            # SPARQL lexer and parser
│   ├── query/             # PreProcessor, CPG, SubQueryExecutor, QueryExecutor, RL service
│   ├── utils/             # LeapfrogJoin, mmap, StreamVByte, parallel pool, UDS
│   └── exec/              # CLI (main.cpp, apex.cpp), HTTP server (server.cpp), Web UI (web/)
├── queries/               # Benchmark query workloads (WDBench, WGPB, WatDiv, DBpedia, YAGO2s)
├── time_complexity/       # Technical report and complexity analysis PDF
└── scripts/build.sh       # Release build helper
```
