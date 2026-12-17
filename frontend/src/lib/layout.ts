import ELK from 'elkjs/lib/elk.bundled.js'
import type { ElkNode } from 'elkjs/lib/elk-api'
import { MarkerType, type Node } from '@xyflow/react'
import type { IRNode } from '../types/ir'
import type { ElkFlowEdge } from '../components/ElkEdge'
import { buildElkGraph, extractEdgeRoutes, type VisibleGraph } from './graphView'

export interface IRNodeData extends Record<string, unknown> {
  ir: IRNode
  expandable: boolean
  isGroup: boolean
  collapsed: boolean
  /** Validation / codegen problem shown on this node. */
  problem?: string
}

export type FlowNode = Node<IRNodeData>

const elk = new ELK()

/** Run ELK and convert the result to React Flow nodes/edges (node positions are parent-relative). */
export async function layoutGraph(
  view: VisibleGraph,
  collapsed: ReadonlySet<string>,
): Promise<{ nodes: FlowNode[]; edges: ElkFlowEdge[] }> {
  const laidOut = await elk.layout(buildElkGraph(view))

  const boxes = new Map<string, ElkNode>()
  const collect = (n: ElkNode) => {
    for (const c of n.children ?? []) {
      boxes.set(c.id, c)
      collect(c)
    }
  }
  collect(laidOut)
  const routes = extractEdgeRoutes(laidOut)

  const nodes: FlowNode[] = view.nodes.map((v) => {
    const box = boxes.get(v.node.id)!
    const width = box.width ?? 150
    const height = box.height ?? 58
    return {
      id: v.node.id,
      type: v.isGroup ? 'irGroup' : 'irNode',
      position: { x: box.x ?? 0, y: box.y ?? 0 },
      parentId: v.parentId,
      width,
      height,
      style: { width, height },
      data: {
        ir: v.node,
        expandable: v.expandable,
        isGroup: v.isGroup,
        collapsed: collapsed.has(v.node.id),
      },
    }
  })

  const edges: ElkFlowEdge[] = view.edges.map((e) => ({
    id: e.id,
    source: e.source,
    target: e.target,
    type: 'elk',
    zIndex: 1000, // keep edges above group boxes
    markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16 },
    data: { route: routes.get(e.id), text: e.label },
  }))

  return { nodes, edges }
}
