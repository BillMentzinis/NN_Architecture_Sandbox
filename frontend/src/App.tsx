import { useCallback, useRef, useState } from 'react'
import Editor, { type OnMount } from '@monaco-editor/react'
import GraphCanvas from './components/GraphCanvas'
import { ApiError, codeToGraph, parseInputs } from './lib/api'
import { formatShape } from './lib/graphView'
import type { CodeToGraphErrorDetail, GraphIR, IRNode } from './types/ir'
import { SAMPLE_CLASS, SAMPLE_CODE, SAMPLE_INPUTS } from './sampleCode'
import './App.css'

type MonacoEditor = Parameters<OnMount>[0]

export default function App() {
  const [code, setCode] = useState(SAMPLE_CODE)
  const [className, setClassName] = useState(SAMPLE_CLASS)
  const [inputsText, setInputsText] = useState(SAMPLE_INPUTS)
  const [initArgs, setInitArgs] = useState('')
  const [depth, setDepth] = useState(2)
  const [graph, setGraph] = useState<GraphIR | null>(null)
  const [graphVersion, setGraphVersion] = useState(0)
  const [error, setError] = useState<{ message: string; detail: CodeToGraphErrorDetail | null } | null>(null)
  const [loading, setLoading] = useState(false)
  const [selected, setSelected] = useState<IRNode | null>(null)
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
    } catch (err) {
      const detail = err instanceof ApiError ? err.detail : null
      setError({ message: err instanceof Error ? err.message : String(err), detail })
    } finally {
      setLoading(false)
    }
  }, [code, className, inputsText, initArgs, depth])

  const selectNode = useCallback((node: IRNode | null) => {
    setSelected(node)
    const editor = editorRef.current
    const match = node?.source_ref?.match(/^line:(\d+)$/)
    if (editor && match) {
      const line = Number(match[1])
      editor.revealLineInCenter(line)
      editor.setSelection({ startLineNumber: line, startColumn: 1, endLineNumber: line, endColumn: 1000 })
    }
  }, [])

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

  return (
    <div className="app" style={{ gridTemplateColumns: `${leftWidth}px 6px 1fr` }}>
      <section className="left-pane">
        <header className="app-header">NN Architecture Sandbox</header>
        <div className="editor-wrap">
          <Editor
            language="python"
            theme="vs-dark"
            value={code}
            onChange={(v) => setCode(v ?? '')}
            onMount={(editor) => (editorRef.current = editor)}
            options={{ minimap: { enabled: false }, fontSize: 13, scrollBeyondLastLine: false, tabSize: 4 }}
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
          {graph && !error && (
            <div className="trace-info">
              Traced with <b>{String(graph.trace_info?.method)}</b> on{' '}
              <b>{String(graph.trace_info?.device)}</b>
              {warnings.map((w) => (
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
          <GraphCanvas key={graphVersion} graph={graph} onSelect={selectNode} />
        ) : (
          <div className="placeholder">Paste an nn.Module and click Visualize.</div>
        )}
      </section>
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
