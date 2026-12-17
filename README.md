# NN_Architecture_Sandbox

A local web app for inspecting and composing PyTorch neural network architectures
through a **Unified JSON Graph IR**. Paste an `nn.Module`, click **Visualize**, and get
a hierarchical, shape-annotated graph.

Status: Phase 1 (monorepo + API + shared IR), Phase 2 (Code -> Graph) and Phase 3
(Graph -> Code, shape validation) are done. Drag-and-drop editing is next. See [plan.md](plan.md).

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

# Pick ONE torch build (torchvision is optional but lets snippets import its models):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU only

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

## Using the UI

- **class_name**: the `nn.Module` subclass to trace. It can be imported rather than defined,
  e.g. `from torchvision.models.resnet import ResNet, BasicBlock` with class `ResNet`.
- **init args**: constructor arguments as Python call text, evaluated in the snippet's
  namespace: `num_classes=10`, or `BasicBlock, [2, 2, 2, 2], num_classes=10`.
- **inputs**: one `shape[:dtype]` per forward argument, separated by `;`.
  `1, 3, 32, 32` is one float32 input; `2, 16 : int64 ; 2, 16 : bool` gives token ids and
  a mask. Dtypes: float32, float16, bfloat16, float64, int64, int32, bool. Float inputs are
  random, integer inputs are zeros (valid embedding indices), bool inputs are `True`.
  Forward arguments with defaults that you don't provide keep their defaults.
- **depth**: how many levels of sub-modules to expand.
- **Generate code** (graph toolbar): turns the graph back into Python in the *Generated*
  tab (Copy / Download). Clicking a node highlights its line in whichever tab is open.
- **Validate shapes** (graph toolbar): recomputes every node's shape by running the
  generated code; failing nodes are outlined in red.

## API

| Endpoint | Body | Returns |
| --- | --- | --- |
| `POST /api/code-to-graph` | `{ code, class_name, inputs: [{shape, dtype}], init_args = "", depth = 2 }` (or the legacy `input_shape` for one float input) | `GraphIR`, or HTTP 400 `{ detail: { stage, error, traceback } }` |
| `POST /api/graph-to-code` | `GraphIR` | `{ code, class_name, warnings, line_map }`, or HTTP 400 `{ detail: { stage: "codegen", error, node_id } }` |
| `POST /api/validate-shapes` | `GraphIR` | `{ valid, device, errors: [{node_id, message}], shapes: {node_id: shapes}, mismatches: [{node_id, expected, actual}] }` |
| `GET /api/health` | - | torch / CUDA info |

## The IR

Defined in `backend/schemas/ir.py` and mirrored in `frontend/src/types/ir.ts`.

- `nodes` is a **tree**: expanded sub-modules hold their internals in `children`.
- `edges` is a **flat list** whose endpoints are always leaf nodes. A UI that collapses
  a container re-routes those edges to the container.
- There is **one edge per tensor argument**. `target_arg` says which argument it feeds
  (`"0"`, `"0.1"` for the second item of `torch.cat([a, b])`, or a keyword name), and
  `source_output` says which output of the source it carries (`nn.LSTM` -> `out, h, c`).
- `params` holds everything needed to regenerate code: the constructor call as written
  (`init`), the call at this site (`call`, with `{"$input": ...}` slots matching the
  edges), and a canonical op name such as `operator.add` or `torch.nn.functional.softmax`.
  The full encoding is documented at the top of `backend/schemas/ir.py`.
- `type`: `io` (input/output), `primitive` (built-in `torch.nn` layer), `module`
  (user module, either expanded with children or depth-limited with `collapsed: true`),
  `op` (functional op such as `add`, `flatten`, `relu`).
- `source_ref`: the module path (`"stage1.body"`) for modules and primitives, and
  `"line:<n>"` in the snippet for ops.
- `inputs` lists the forward arguments (`name`, `shape`, `dtype`).
- `modules` has the constructor call of **every** module (`""` is the root, which also lists
  its own parameters/buffers), and `source` is the traced snippet. Code generation uses
  both.
- In-place arithmetic (`x += y`) is recorded as the out-of-place op; `y[i] = v` is an
  `operator.setitem` node whose output is the updated `y`.
- `trace_info` (added beyond plan.md): `{ method, device, depth, warnings }`.

`depth` controls expansion. A module whose path has `depth` or more components becomes
an opaque leaf. Built-in layers are always leaves.

## How tracing works

0. Requests run in a separate, persistent **worker process** (`engines/sandbox.py`). If
   tracing takes longer than `NN_SANDBOX_TIMEOUT_S` (default 30 s), or the snippet kills
   its process, the worker is replaced and the API returns a `timeout` / `crash` error.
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
   Both tracers emit the same canonical IR. `tests/test_models.py` checks this on
   ResNet-18, a small ViT, a MobileNet block and an LSTM at depths 1-4, and on the real
   torchvision resnet18, mobilenet_v3_small, vit_b_16 and efficientnet_b0.

## How code generation works

`POST /api/graph-to-code` (`backend/engines/graph_to_code.py`) produces one class named
after the model, in a "flat forward" style:

```python
class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.stage1 = ResidualBlock(32)
        ...

    def forward(self, x):
        stem = self.stem(x)                   # [1, 32, 32, 32]
        stage1_body = self.stage1.body(stem)  # [1, 32, 32, 32]
        add = stem + stage1_body              # [1, 32, 32, 32]
        ...
```

- `__init__` rebuilds each sub-module from its recorded constructor call, so the module
  tree and the `state_dict` keys match the traced model: its weights load unchanged.
  Modules replaced after construction (`self.net.fc = nn.Linear(512, 10)`) are re-attached.
- `forward` has one line per graph node down to the traced **depth**, so depth controls
  how detailed the code is. Plain `nn.Sequential` chains are folded into one call.
- Classes and helpers defined in your snippet are copied in when the graph uses them.
- Control flow is not regenerated: the branches taken for the example inputs are baked in
  (a warning says so for graphs traced with forward hooks).

`tests/test_graph_to_code.py` checks every test model and torchvision resnet18,
mobilenet_v3_small, vit_b_16 and efficientnet_b0 at several depths: the generated model
loads the original weights with `strict=True`, gives the same outputs, and traces back to
the same graph.

Shape validation (`backend/engines/validate.py`) runs an instrumented version of the
generated code on meta tensors in the sandbox worker, so every node gets a recomputed
shape and an exception is reported on the node that raised it.

## Known limitations

- **The backend executes submitted code.** The worker process protects the server
  from hangs and crashes, but it is not a security boundary: the code can still read
  and write your files. It is a local tool, so keep it bound to 127.0.0.1.
- Inputs must be tensors (up to 8); non-tensor forward arguments keep their defaults.
- Shapes are concrete: `x.view(x.size(0), -1)` is recorded as `view(x, 2, -1)` for the
  given `input_shape`.
- Nodes are not draggable, because edges use ELK's precomputed routes (so skip
  connections route around blocks). Drag-and-drop editing is a later phase.
- Monaco is loaded from the jsDelivr CDN at runtime, so the editor needs internet access.
