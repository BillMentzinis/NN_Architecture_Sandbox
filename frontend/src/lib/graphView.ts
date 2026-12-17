// Pure transforms from GraphIR to what is visible on the canvas.
// No React / DOM dependencies, so this is unit tested directly.

import type { ElkExtendedEdge, ElkNode } from 'elkjs/lib/elk-api'
import type { GraphIR, IRNode } from '../types/ir'

export interface VisibleNode {
  node: IRNode
  /** Id of the enclosing *expanded* container, if any. */
  parentId?: string
  /** Expanded container rendered as a group box. */
  isGroup: boolean
  /** Has children in the IR (so it can be expanded/collapsed). */
  expandable: boolean
}

export interface VisibleEdge {
  id: string
  source: string
  target: string
  label: string
}

export interface VisibleGraph {
  nodes: VisibleNode[] // parents always precede their children
  edges: VisibleEdge[]
  /** visible node id -> chain of enclosing group ids, outermost first */
  ancestors: Map<string, string[]>
  /** any IR node id -> the visible node that represents it (itself, or a collapsed container) */
  owner: Map<string, string>
}

export const formatShape = (shape: number[] | null | undefined): string =>
  shape ? `[${shape.join(', ')}]` : ''

/** Containers the IR marks as collapsed (and that actually have children). */
export function initialCollapsed(graph: GraphIR): Set<string> {
  const out = new Set<string>()
  const walk = (nodes: IRNode[]) => {
    for (const n of nodes) {
      if (n.collapsed && n.children.length > 0) out.add(n.id)
      walk(n.children)
    }
  }
  walk(graph.nodes)
  return out
}

/** All ids of nodes that have children (used for "collapse all"). */
export function expandableIds(graph: GraphIR): string[] {
  const out: string[] = []
  const walk = (nodes: IRNode[]) => {
    for (const n of nodes) {
      if (n.children.length > 0) out.push(n.id)
      walk(n.children)
    }
  }
  walk(graph.nodes)
  return out
}

export function computeVisible(graph: GraphIR, collapsed: ReadonlySet<string>): VisibleGraph {
  const nodes: VisibleNode[] = []
  const ancestors = new Map<string, string[]>()
  const owner = new Map<string, string>() // any IR id -> visible id that represents it

  const walk = (list: IRNode[], chain: string[], hiddenUnder: string | null) => {
    for (const n of list) {
      if (hiddenUnder) {
        owner.set(n.id, hiddenUnder)
        walk(n.children, chain, hiddenUnder)
        continue
      }
      const expandable = n.children.length > 0
      const isGroup = expandable && !collapsed.has(n.id)
      nodes.push({ node: n, parentId: chain[chain.length - 1], isGroup, expandable })
      ancestors.set(n.id, chain)
      owner.set(n.id, n.id)
      if (expandable) walk(n.children, isGroup ? [...chain, n.id] : chain, isGroup ? null : n.id)
    }
  }
  walk(graph.nodes, [], null)

  const edges: VisibleEdge[] = []
  const seen = new Set<string>()
  for (const e of graph.edges) {
    const source = owner.get(e.source)
    const target = owner.get(e.target)
    if (!source || !target || source === target) continue
    const key = `${source}->${target}`
    if (seen.has(key)) continue
    seen.add(key)
    edges.push({ id: key, source, target, label: formatShape(e.tensor_shape) })
  }
  return { nodes, edges, ancestors, owner }
}

/**
 * Attach node problems (validation / codegen errors) to the nodes that are visible:
 * a problem inside a collapsed container is shown on the container.
 */
export function problemsByVisibleNode(
  view: VisibleGraph,
  problems: { node_id: string | null; message: string }[],
): Map<string, string> {
  const out = new Map<string, string>()
  for (const p of problems) {
    const target = p.node_id ? view.owner.get(p.node_id) : undefined
    if (target) out.set(target, out.has(target) ? `${out.get(target)}\n${p.message}` : p.message)
  }
  return out
}

// --------------------------------------------------------------------------
// ELK graph construction
// --------------------------------------------------------------------------

export const LEAF_HEIGHT = 58
export const LABEL_HEIGHT = 16
const GROUP_PADDING = '[top=42,left=18,bottom=18,right=18]'

const labelWidth = (text: string) => Math.round(text.length * 6.6) + 10

function groupHeaderWidth(n: IRNode): number {
  return Math.round((n.label.length + (n.source_ref?.length ?? 0)) * 7.5) + 80
}

export function nodeSubtitle(n: IRNode): string {
  if (n.type === 'io') return formatShape(n.output_shapes[0] ?? n.input_shapes[0])
  return n.source_ref ?? ''
}

export function leafWidth(n: IRNode): number {
  const chars = Math.max(n.label.length, nodeSubtitle(n).length + 2)
  return Math.min(300, Math.max(150, Math.round(chars * 7.5) + 40))
}

export const ROOT_LAYOUT_OPTIONS: Record<string, string> = {
  'elk.algorithm': 'layered',
  'elk.direction': 'DOWN',
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
  'elk.layered.spacing.nodeNodeBetweenLayers': '60',
  'elk.spacing.nodeNode': '36',
  'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
  'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
  'elk.edgeRouting': 'ORTHOGONAL',
  'elk.layered.spacing.edgeNodeBetweenLayers': '24',
  'elk.spacing.edgeLabel': '4',
}

/** Build a hierarchical ELK graph; each edge lives in its endpoints' lowest common ancestor. */
export function buildElkGraph(view: VisibleGraph): ElkNode {
  const root: ElkNode = { id: '__root__', layoutOptions: ROOT_LAYOUT_OPTIONS, children: [], edges: [] }
  const byId = new Map<string, ElkNode>([[root.id, root]])

  for (const v of view.nodes) {
    const elk: ElkNode = v.isGroup
      ? {
          id: v.node.id,
          layoutOptions: {
            'elk.padding': GROUP_PADDING,
            // Keep the header ("ResidualBlock  stage1") from being clipped.
            'elk.nodeSize.constraints': 'MINIMUM_SIZE',
            'elk.nodeSize.minimum': `(${groupHeaderWidth(v.node)}, 80)`,
          },
          children: [],
          edges: [],
        }
      : { id: v.node.id, width: leafWidth(v.node), height: LEAF_HEIGHT }
    byId.set(elk.id, elk)
    byId.get(v.parentId ?? root.id)!.children!.push(elk)
  }

  for (const e of view.edges) {
    const a = view.ancestors.get(e.source) ?? []
    const b = view.ancestors.get(e.target) ?? []
    let i = 0
    while (i < a.length && i < b.length && a[i] === b[i]) i++
    const container = byId.get(i > 0 ? a[i - 1] : root.id)!
    const edge: ElkExtendedEdge = { id: e.id, sources: [e.source], targets: [e.target] }
    if (e.label) {
      edge.labels = [{ id: `${e.id}:label`, text: e.label, width: labelWidth(e.label), height: LABEL_HEIGHT }]
    }
    container.edges!.push(edge)
  }
  return root
}

// --------------------------------------------------------------------------
// ELK result -> absolute edge routes
// --------------------------------------------------------------------------

export interface XY {
  x: number
  y: number
}

export interface EdgeRoute {
  points: XY[]
  /** Top-left corner of the label box ELK reserved, in absolute coordinates. */
  label?: XY
}

/**
 * ELK reports node positions relative to their parent and edge sections/labels
 * relative to the edge's container. Convert everything to absolute coordinates
 * (React Flow draws all edges in the root coordinate frame).
 */
export function extractEdgeRoutes(laidOut: ElkNode): Map<string, EdgeRoute> {
  const offset = new Map<string, XY>([[laidOut.id, { x: 0, y: 0 }]])
  const owners: Array<{ edge: ElkExtendedEdge; owner: string }> = []

  const walk = (n: ElkNode, abs: XY) => {
    for (const e of n.edges ?? []) owners.push({ edge: e, owner: n.id })
    for (const c of n.children ?? []) {
      const childAbs = { x: abs.x + (c.x ?? 0), y: abs.y + (c.y ?? 0) }
      offset.set(c.id, childAbs)
      walk(c, childAbs)
    }
  }
  walk(laidOut, { x: 0, y: 0 })

  const routes = new Map<string, EdgeRoute>()
  for (const { edge, owner } of owners) {
    const base = offset.get(edge.container ?? owner) ?? { x: 0, y: 0 }
    const shift = (p: XY): XY => ({ x: base.x + p.x, y: base.y + p.y })
    const points: XY[] = []
    for (const s of edge.sections ?? []) {
      points.push(shift(s.startPoint), ...(s.bendPoints ?? []).map(shift), shift(s.endPoint))
    }
    const lbl = edge.labels?.[0]
    routes.set(edge.id, {
      points,
      label: lbl && lbl.x !== undefined ? shift({ x: lbl.x, y: lbl.y ?? 0 }) : undefined,
    })
  }
  return routes
}
