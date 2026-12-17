# NN_Architecture_Sandbox

A local web app for inspecting and composing PyTorch neural network architectures
through a **Unified JSON Graph IR**. Paste an `nn.Module`, click **Visualize**, and get
a hierarchical, shape-annotated graph.

Status: Phase 1 (monorepo + API + shared IR) and Phase 2 (Code -> Graph engine) are done.
Graph -> Code and shape validation are stubbed for Phase 3. See [plan.md](plan.md).

```
backend/    Python 3.11+, FastAPI, Pydantic v2, PyTorch (torch.fx)
frontend/   Vite + React + TypeScript, @xyflow/react, elkjs, @monaco-editor/react
```

## Setup

### Backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate

# Pick ONE torch build:
pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
pip install torch --index-url https://download.pytorch.org/whl/cpu     # CPU only

pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

`GET /api/health` reports the torch version, whether CUDA is available, and the
device order the tracer will use.

### Frontend

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (proxies /api to 127.0.0.1:8000)
```

## Tests

```bash
cd backend  && python -m pytest        # engine + HTTP tests
cd frontend && npm test && npm run build
```

## API

| Endpoint | Body | Returns |
| --- | --- | --- |
| `POST /api/code-to-graph` | `{ code, class_name, input_shape, depth = 2 }` | `GraphIR`, or HTTP 400 `{ detail: { stage, error, traceback } }` |
| `POST /api/graph-to-code` | `GraphIR` | Phase 3 placeholder |
| `POST /api/validate-shapes` | `GraphIR` | `{ valid: true, errors: [] }` (Phase 3 placeholder) |
| `GET /api/health` | - | torch / CUDA info |

## The IR

Defined in `backend/schemas/ir.py` and mirrored in `frontend/src/types/ir.ts`.

- `nodes` is a **tree**: expanded sub-modules hold their internals in `children`.
- `edges` is a **flat list** whose endpoints are always leaf nodes. A UI that collapses
  a container re-routes those edges to the container.
- `type`: `io` (input/output), `primitive` (built-in `torch.nn` layer), `module`
  (user module, either expanded with children or depth-limited with `collapsed: true`),
  `op` (functional op such as `add`, `flatten`, `relu`).
- `source_ref`: the module path (`"stage1.body"`) for modules and primitives, and
  `"line:<n>"` in the snippet for ops.
- `trace_info` (added beyond plan.md): `{ method, device, depth, warnings }`.

`depth` controls expansion. A module whose path has `depth` or more components becomes
an opaque leaf. Built-in layers are always leaves.

## How tracing works

1. The snippet is compiled as `<user_code>` and executed in a fresh namespace.
2. A forward pass runs under module hooks plus a `TorchFunctionMode` recorder. This
   captures every module's input/output shapes and builds a complete fallback graph.
   Devices are tried in the order **meta -> cuda -> cpu**:
   - `meta` computes shapes without allocating memory or doing math. It is the fastest
     option and handles models larger than VRAM.
   - `cuda` / `cpu` are used only when the model needs real values, e.g.
     `if x.sum() > 0:`. A GPU does not speed up graph extraction itself.
3. `torch.fx` symbolic tracing, with a custom leaf rule implementing `depth`, plus
   `ShapeProp` produces the preferred graph. If fx fails (dynamic control flow), the
   hook graph from step 2 is used and a warning is included in `trace_info`.

## Known limitations (v1)

- **The backend executes submitted code.** It is a local tool: keep it bound to
  127.0.0.1, and don't expose it. There is no execution timeout yet.
- The model must take a single tensor input.
- Nodes are not draggable, because edges use ELK's precomputed routes (so skip
  connections route around blocks). Drag-and-drop editing is a later phase.
- Monaco is loaded from the jsDelivr CDN at runtime, so the editor needs internet access.
