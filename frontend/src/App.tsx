import { useCallback, useRef, useState } from 'react'
import Editor, { type OnMount } from '@monaco-editor/react'
import GraphCanvas from './components/GraphCanvas'
import { ApiError, codeToGraph, graphToCode, parseInputs, validateShapes } from './lib/api'
import { formatShape } from './lib/graphView'
import type {
  CodeToGraphErrorDetail,
  GeneratedCode,
  GraphIR,
  IRNode,
  NodeProblem,
  ValidationReport,
} from './types/ir'
import { SAMPLE_CLASS, SAMPLE_CODE, SAMPLE_INPUTS } from './sampleCode'
import './App.css'

type MonacoEditor = Parameters<OnMount>[0]
type Tab = 'source' | 'generated'
type Failure = { message: string; detail: CodeToGraphErrorDetail | null }

const toFailure = (err: unknown): Failure => ({
  message: err instanceof Error ? err.message : String(err),
  detail: err instanceof ApiError ? err.detail : null,
})

export default function App() {
  const [code, setCode] = useState(SAMPLE_CODE)
  const [className, setClassName] = useState(SAMPLE_CLASS)
  const [inputsText, setInputsText] = useState(SAMPLE_INPUTS)
  const [initArgs, setInitArgs] = useState('')
  const [depth, setDepth] = useState(2)
  const [graph, setGraph] = useState<GraphIR | null>(null)
  const [graphVersion, setGraphVersion] = useState(0)
  const [error, setError] = useState<Failure | null>(null)
  const [loading, setLoading] = useState(false)
  const [selected, setSelected] = useState<IRNode | null>(null)
  const [tab, setTab] = useState<Tab>('source')
  const [generated, setGenerated] = useState<GeneratedCode | null>(null)
  const [report, setReport] = useState<ValidationReport | null>(null)
  const [busy, setBusy] = useState<'generate' | 'validate' | null>(null)
  const [copied, setCopied] = useState(false)
  const [leftWidth, setLeftWidth] = useState(() => Math.round(window.innerWidth * 0.4))
  const editorRef = useRef<MonacoEditor | null>(null)

  const visualize = useCallback(async () => {
    const parsed = parseInputs(inputsText)
    if ('error' in parsed) {
      setError({ message: parsed.error, detail: null })
      return
    }
    setLoading(true)
    setError(null)
    try {
      const result = await codeToGraph({
        code,
        class_name: className.trim(),
        inputs: parsed.inputs,
        init_args: initArgs.trim(),
        depth,
      })
      setGraph(result)
      setGraphVersion((v) => v + 1)
      setSelected(null)
      setGenerated(null)
      setReport(null)
      setTab('source')
    } catch (err) {
      setError(toFailure(err))
    } finally {
      setLoading(false)
    }
  }, [code, className, inputsText, initArgs, depth])

  const generate = useCallback(async () => {
    if (!graph) return
    setBusy('generate')
    setError(null)
    try {
      setGenerated(await graphToCode(graph))
      setTab('generated')
    } catch (err) {
      setError(toFailure(err))
    } finally {
      setBusy(null)
    }
  }, [graph])

  const validate = useCallback(async () => {
    if (!graph) return
    setBusy('validate')
    setError(null)
    try {
      setReport(await validateShapes(graph))
    } catch (err) {
      setError(toFailure(err))
    } finally {
      setBusy(null)
    }
  }, [graph])

  const selectNode = useCallback(
    (node: IRNode | null) => {
      setSelected(node)
      const editor = editorRef.current
      if (!editor || !node) return
      let lines: number[] = []
      if (tab === 'source') {
        const match = node.source_ref?.match(/^line:(\d+)$/)
        if (match) lines = [Number(match[1])]
      } else if (generated) {
        // Statement lines of this node in the generated forward (or its constructor line).
        const tags = new Set([node.id, `module:${node.source_ref}`])
        lines = Object.entries(generated.line_map)
          .filter(([, tag]) => tags.has(tag))
          .map(([line]) => Number(line))
      }
      if (lines.length) {
        const [first, last] = [Math.min(...lines), Math.max(...lines)]
        editor.revealLineInCenter(first)
        editor.setSelection({ startLineNumber: first, startColumn: 1, endLineNumber: last, endColumn: 1000 })
      }
    },
    [tab, generated],
  )

  const copyGenerated = async () => {
    if (!generated) return
    await navigator.clipboard.writeText(generated.code)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  const downloadGenerated = () => {
    if (!generated) return
    const url = URL.createObjectURL(new Blob([generated.code], { type: 'text/x-python' }))
    const a = document.createElement('a')
    a.href = url
    a.download = `${generated.class_name.toLowerCase()}.py`
    a.click()
    URL.revokeObjectURL(url)
  }

  const startDrag = (ev: React.PointerEvent) => {
    ev.preventDefault()
    const move = (e: PointerEvent) =>
      setLeftWidth(Math.min(window.innerWidth - 300, Math.max(320, e.clientX)))
    const up = () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
  }

  const warnings = (graph?.trace_info?.warnings as string[] | undefined) ?? []
  const problems: NodeProblem[] = [
    ...(report?.errors ?? []),
    ...(report?.mismatches ?? []).map((m) => ({
      node_id: m.node_id,
      message: `shape ${m.actual.map(formatShape).join(' ')} (graph says ${m.expected.map(formatShape).join(' ')})`,
    })),
    ...(error?.detail?.stage === 'codegen' && error.detail.node_id
      ? [{ node_id: error.detail.node_id, message: error.detail.error }]
      : []),
  ]

  return (
    <div className="app" style={{ gridTemplateColumns: `${leftWidth}px 6px 1fr` }}>
      <section className="left-pane">
        <header className="app-header">NN Architecture Sandbox</header>
        <div className="tabs">
          <button className={tab === 'source' ? 'tab active' : 'tab'} onClick={() => setTab('source')}>
            Source
          </button>
          <button
            className={tab === 'generated' ? 'tab active' : 'tab'}
            onClick={() => setTab('generated')}
            disabled={!generated}
            title={generated ? undefined : 'Visualize a model, then click "Generate code"'}
          >
            Generated
          </button>
          {tab === 'generated' && generated && (
            <span className="tab-actions">
              <button onClick={() => void copyGenerated()}>{copied ? 'Copied' : 'Copy'}</button>
              <button onClick={downloadGenerated}>Download .py</button>
            </span>
          )}
        </div>
        <div className="editor-wrap">
          <Editor
            path={tab === 'source' ? 'source.py' : 'generated.py'}
            language="python"
            theme="vs-dark"
            value={tab === 'source' ? code : (generated?.code ?? '')}
            onChange={(v) => tab === 'source' && setCode(v ?? '')}
            onMount={(editor) => (editorRef.current = editor)}
            options={{
              minimap: { enabled: false },
              fontSize: 13,
              scrollBeyondLastLine: false,
              tabSize: 4,
              readOnly: tab === 'generated',
            }}
          />
        </div>
        <form
          className="controls"
          onSubmit={(e) => {
            e.preventDefault()
            void visualize()
          }}
        >
          <label>
            class_name
            <input value={className} onChange={(e) => setClassName(e.target.value)} spellCheck={false} />
          </label>
          <label className="wide">
            init args
            <input
              value={initArgs}
              onChange={(e) => setInitArgs(e.target.value)}
              placeholder="e.g. num_classes=10"
              spellCheck={false}
            />
          </label>
          <label className="wide">
            inputs (shape[:dtype], ';' between inputs)
            <input
              value={inputsText}
              onChange={(e) => setInputsText(e.target.value)}
              placeholder="1, 3, 32, 32   or   2, 16 : int64 ; 2, 16 : bool"
              spellCheck={false}
            />
          </label>
          <label className="narrow">
            depth
            <input
              type="number"
              min={1}
              max={32}
              value={depth}
              onChange={(e) => setDepth(Math.max(1, Number(e.target.value) || 1))}
            />
          </label>
          <button type="submit" className="primary" disabled={loading}>
            {loading ? 'Tracing...' : 'Visualize'}
          </button>
        </form>

        <div className="info-pane">
          {error && (
            <div className="error-box">
              <strong>{error.message}</strong>
              {error.detail?.traceback && <pre>{error.detail.traceback}</pre>}
            </div>
          )}
          {graph && (
            <div className="trace-info">
              Traced with <b>{String(graph.trace_info?.method)}</b> on{' '}
              <b>{String(graph.trace_info?.device)}</b>
              {warnings.map((w) => (
                <div key={w} className="warning">{w}</div>
              ))}
            </div>
          )}
          {report && <ValidationSummary report={report} />}
          {generated && generated.warnings.length > 0 && (
            <div className="trace-info">
              Code generation:
              {generated.warnings.map((w) => (
                <div key={w} className="warning">{w}</div>
              ))}
            </div>
          )}
          {selected && <NodeDetails node={selected} />}
        </div>
      </section>

      <div className="divider" onPointerDown={startDrag} />

      <section className="right-pane">
        {graph ? (
          <GraphCanvas
            key={graphVersion}
            graph={graph}
            onSelect={selectNode}
            onGenerate={() => void generate()}
            onValidate={() => void validate()}
            busy={busy}
            problems={problems}
          />
        ) : (
          <div className="placeholder">Paste an nn.Module and click Visualize.</div>
        )}
      </section>
    </div>
  )
}

function ValidationSummary({ report }: { report: ValidationReport }) {
  if (report.valid) {
    return (
      <div className="ok-box">
        Shapes valid: {Object.keys(report.shapes).length} nodes recomputed on <b>{report.device}</b>.
      </div>
    )
  }
  return (
    <div className="error-box">
      <strong>
        Validation found {report.errors.length} error(s) and {report.mismatches.length} shape mismatch(es).
      </strong>
      <ul className="problem-list">
        {report.errors.map((e, i) => (
          <li key={`e${i}`}>
            <code>{e.node_id ?? 'model'}</code>: {e.message}
          </li>
        ))}
        {report.mismatches.map((m) => (
          <li key={`m${m.node_id}`}>
            <code>{m.node_id}</code>: {m.actual.map(formatShape).join(' ')} (graph says{' '}
            {m.expected.map(formatShape).join(' ')})
          </li>
        ))}
      </ul>
    </div>
  )
}

function NodeDetails({ node }: { node: IRNode }) {
  return (
    <div className="details">
      <div className="details-title">
        {node.label} <span className={`pill ir-${node.type}`}>{node.type}</span>
      </div>
      <table>
        <tbody>
          <tr><th>id</th><td>{node.id}</td></tr>
          {node.source_ref && <tr><th>source</th><td>{node.source_ref}</td></tr>}
          <tr><th>inputs</th><td>{node.input_shapes.map(formatShape).join('  ') || '-'}</td></tr>
          <tr><th>outputs</th><td>{node.output_shapes.map(formatShape).join('  ') || '-'}</td></tr>
          {Object.entries(node.params).map(([k, v]) => (
            <tr key={k}><th>{k}</th><td>{JSON.stringify(v)}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
