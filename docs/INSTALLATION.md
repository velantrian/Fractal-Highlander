# 🏔️ Fractal Highlander — Installation and Environment

[Русская версия](INSTALLATION.ru.md)

Fractal Highlander is a **sandbox research project**, not production software.
The foundation is contracts — memory, essence, provenance, verifier,
Observer, permission boundaries. Every database below is **optional and
replaceable, chosen per deployment**; none of them is the main path.

## 🧰 Requirements

- Python 3.12 (developed and tested on 3.12.3)
- `git`, `make`
- ~1 GB free disk for the virtual environment; RAM headroom target ~2 GB
  for parallel test cycles (full contract suite is heavy)

## 📥 Clone and create the environment

```bash
git clone https://github.com/velantrian/Fractal-Highlander.git
cd Fractal-Highlander
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt -r requirements-lab.txt
```

- `requirements.txt` — runtime surface: FastAPI/uvicorn, pydantic, pytest,
  Graphiti core, Neo4j driver, OpenAI/httpx clients.
- `requirements-lab.txt` — lab-only: `ladybug==0.20.3` (LadybugDB + SQLite
  smoke surface).

## ✅ Verify the installation

```bash
make test-lab PYTHON=.venv/bin/python        # LadybugDB + SQLite, 311 passed on 2026-12-17
make test-contracts PYTHON=.venv/bin/python  # contract suite, heavy
make test-collect PYTHON=.venv/bin/python    # collection only
```

**Verification checklist**

- [ ] Python 3.12 and venv created
- [ ] Dependencies installed without errors
- [ ] `make test-lab` passes (311 passed on 2026-12-17)
- [ ] Database backend chosen explicitly; none is mandatory

Last full contract run before the 2026-12-17 snapshot: **42,450 passed /
1 failed**; a full green run is not claimed.

## 🧩 Choose a database (all optional)

| Backend | Install | Notes |
|---|---|---|
| 🐞 LadybugDB | `pip install ladybug==0.20.3` (in `requirements-lab.txt`) | Embedded columnar graph, Cypher, current lab path with SQLite. Living successor of KuzuDB. |
| 🗄️ SQLite | built into Python | Single-file registry, facts, receipts. Lab pair with LadybugDB. |
| 🐘 PostgreSQL + pgvector | system package + `CREATE EXTENSION vector;` | Worthy adult-deployment option: transactions, multi-user, facts and embeddings in one database. |
| 🕸️ Neo4j | server + `pip install "neo4j>=5.26,<6"` (in `requirements.txt`) | Optional external graph, Cypher. Not the main path, not a blocker. |
| 📊 Graphiti | `pip install graphiti_core==0.29.3` (in `requirements.txt`) | Optional episodic graph memory. Inherited runtime paths still reference it. |
| 🐛 KuzuDB | `pip install kuzu==0.11.3` | Optional for whoever wants it, honestly **archived** — see below. |

## 🐛 KuzuDB: how it works and how to install it

Kuzu (KuzuDB) is an **embedded property graph database**: it runs inside
your application process like SQLite or DuckDB, with no server to operate.
It implements the **Cypher** query language (openCypher dialect), stores
data in a **columnar on-disk format**, and was designed for analytical
graph workloads — multi-hop traversals and pattern matching. Nodes and
relationships carry typed properties; relationships are directed and
first-class. Bindings exist for Python, Node.js, Rust, Go, Java, C/C++
and WASM.

```bash
pip install kuzu==0.11.3
```

```python
import kuzu
db = kuzu.Database("./example_db")
conn = kuzu.Connection(db)
conn.execute("CREATE NODE TABLE Person(name STRING, age INT64, PRIMARY KEY(name))")
conn.execute("CREATE (:Person {name: 'Alice', age: 30})")
print(conn.execute("MATCH (p:Person) RETURN p.name, p.age").get_as_df())
```

**Archived status, honestly:** the upstream project was archived on
2025-10-10; version **0.11.3** is the final release and bundles the
common extensions (`algo`, `fts`, `json`, `vector`). The team was
acquired by Apple (agreed 2025-10-09, public via EU filings in
February 2026). Released packages keep working and stay installable,
but there will be no further fixes or features from the original
authors and no support is promised. Pin `kuzu==0.11.3` explicitly.
Community forks exist; **LadybugDB** is the actively developed
successor with the same embedded + columnar + Cypher philosophy and is
the lab path in this project. Documentation survives at
kuzudb.github.io/docs.

Sources: PyPI `kuzu` project page (archived notice), LadybugDB
"What Is KuzuDB?" history, PuppyGraph KuzuDB overview.

## ⚠️ Honest limits

- No semantic verifier/NLI in runtime yet; paraphrase honestly returns
  `UNKNOWN` instead of false `CONFIRMED`.
- Crystal/Titan/Mentaury point contracts and the Observer stage log are
  sandbox contours, **0% wired into runtime**.
- Same-script homoglyph skeletons and heuristic caps remain judgement
  areas.
- Databases are replaceable tools; contracts are the foundation.
