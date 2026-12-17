Build a local web app for inspecting and composing PyTorch neural network architectures via a Unified JSON Graph IR. Start by scaffolding Phase 1 (monorepo + API + shared IR) and Phase 2 (Code → Graph engine). Keep the v1 scope tight and testable before we add full drag-and-drop editing or YOLO YAML parsing.

### Repo Structure
- `/backend`: Python + FastAPI + Pydantic + PyTorch (`torch`, `torch.fx`).
- `/frontend`: Vite + React + TypeScript + `@xyflow/react` + `elkjs` + `@monaco-editor/react`.

### 1. Shared JSON IR Schema
Define identical schemas in Pydantic (`/backend/schemas/ir.py`) and TypeScript (`/frontend/src/types/ir.ts`):
- `GraphIR`: `model_name: str`, `input_shape: list[int]`, `nodes: list[IRNode]`, `edges: list[IREdge]`
- `IRNode`: `id: str`, `label: str`, `type: Literal["primitive", "module", "op", "io"]`, `params: dict[str, Any]`, `input_shapes: list[list[int]]`, `output_shapes: list[list[int]]`, `collapsed: bool`, `children: list[IRNode]`, `source_ref: str | None`
- `IREdge`: `id: str`, `source: str`, `target: str`, `tensor_shape: list[int] | None`

### 2. Backend Endpoints (`/backend/main.py`)
- `POST /api/code-to-graph`: Accepts `{ code: str, class_name: str, input_shape: list[int], depth: int = 2 }`. Returns `GraphIR`.
- `POST /api/graph-to-code`: Stub returning a placeholder response for Phase 3.
- `POST /api/validate-shapes`: Stub returning `{ valid: true, errors: [] }` for Phase 3.

### 3. Phase 2: Code → Graph Engine (`/backend/engines/code_to_graph.py`)
Implement a PyTorch tracer that emits `GraphIR`:
- Dynamically load the submitted Python snippet in an isolated namespace and instantiate `class_name`.
- Trace using `torch.fx.symbolic_trace` first; fall back to forward-hook tracing on `device="meta"` tensors (e.g., `torch.empty(input_shape, device="meta")`) if symbolic tracing fails on dynamic control flow.
- Preserve nested `named_modules()` hierarchy as `children` up to `depth`, capturing `input_shapes` and `output_shapes` on each node and `tensor_shape` on each edge.
- Return clean HTTP 400 errors with tracebacks on syntax/runtime failures.

### 4. Minimal Frontend Verification UI
Build a simple split-pane page where I can:
- Paste a PyTorch `nn.Module` snippet, enter `class_name`, `input_shape`, and `depth`, and click **Visualize**.
- Render the returned `GraphIR` in React Flow using `elkjs` (`layered` top-to-bottom layout), displaying node labels and edge tensor shapes.

### Verification
Include a sample test script (`/backend/tests/test_code_to_graph.py`) that tests both a simple 4-layer CNN and a tiny residual skip-connection block (e.g., `out = x + self.block(x)`), verifying valid `GraphIR` output, edges, and tensor shapes. Run the backend tests and confirm the frontend builds cleanly (`npm run build`).