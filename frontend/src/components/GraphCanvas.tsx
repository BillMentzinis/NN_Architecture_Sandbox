import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import type { GraphIR, IRNode } from '../types/ir'
import { computeVisible, expandableIds, initialCollapsed } from '../lib/graphView'
import { layoutGraph, type FlowNode } from '../lib/layout'
import { ElkEdge, type ElkFlowEdge } from './ElkEdge'
import { IRGroupNode, IRLeafNode } from './nodes'
import { ToggleContext } from './toggleContext'

const nodeTypes = { irNode: IRLeafNode, irGroup: IRGroupNode }
const edgeTypes = { elk: ElkEdge }

interface Props {
  graph: GraphIR
  onSelect: (node: IRNode | null) => void
}

function Canvas({ graph, onSelect }: Props) {
  const [collapsed, setCollapsed] = useState(() => initialCollapsed(graph))
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<ElkFlowEdge>([])
  const [layoutError, setLayoutError] = useState<string | null>(null)
  const { fitView } = useReactFlow()

  const view = useMemo(() => computeVisible(graph, collapsed), [graph, collapsed])

  useEffect(() => {
    let cancelled = false
    layoutGraph(view, collapsed)
      .then((result) => {
        if (cancelled) return
        setLayoutError(null)
        setNodes(result.nodes)
        setEdges(result.edges)
        requestAnimationFrame(() => fitView({ padding: 0.12, duration: 250 }))
      })
      .catch((err: unknown) => !cancelled && setLayoutError(String(err)))
    return () => {
      cancelled = true
    }
  }, [view, collapsed, setNodes, setEdges, fitView])

  const toggle = useCallback((id: string) => {
    setCollapsed((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }, [])

  return (
    <ToggleContext.Provider value={toggle}>
      <div className="canvas-toolbar">
        <span className="canvas-title">{graph.model_name}</span>
        <button onClick={() => setCollapsed(new Set())}>Expand all</button>
        <button onClick={() => setCollapsed(new Set(expandableIds(graph)))}>Collapse all</button>
      </div>
      {layoutError && <div className="error-box">Layout failed: {layoutError}</div>}
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={(_, n) => onSelect(n.data.ir)}
        onPaneClick={() => onSelect(null)}
        nodesConnectable={false}
        nodesDraggable={false}
        minZoom={0.05}
        forceColorMode="dark"
        fitView
      >
        <Background gap={24} />
        <Controls showInteractive={false} />
        <MiniMap pannable zoomable nodeStrokeWidth={2} />
      </ReactFlow>
    </ToggleContext.Provider>
  )
}

/** Remount (via `key`) for each new graph so collapse state resets to the IR's flags. */
export default function GraphCanvas(props: Props) {
  return (
    <ReactFlowProvider>
      <Canvas {...props} />
    </ReactFlowProvider>
  )
}
