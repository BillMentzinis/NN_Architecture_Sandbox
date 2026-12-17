import { describe, expect, it } from 'vitest'
import ELK from 'elkjs/lib/elk.bundled.js'
import type { GraphIR, IREdge, IRNode } from '../types/ir'
import type { ElkNode } from 'elkjs/lib/elk-api'
import { buildElkGraph, computeVisible, extractEdgeRoutes, initialCollapsed, problemsByVisibleNode } from './graphView'

const leaf = (id: string, type: IRNode['type'] = 'primitive', extra: Partial<IRNode> = {}): IRNode => ({
  id,
  label: id,
  type,
  params: {},
  input_shapes: [],
  output_shapes: [[1, 4]],
  collapsed: false,
  children: [],
  source_ref: null,
  ...extra,
})

const edge = (id: string, source: string, target: string, targetArg: string): IREdge => ({
  id,
  source,
  target,
  source_output: 0,
  target_arg: targetArg,
  tensor_shape: [1, 4],
})

// input -> block{ conv -> relu } -> add <- input (skip) -> output
const residual: GraphIR = {
  model_name: 'Res',
  inputs: [{ name: 'x', shape: [1, 4], dtype: 'float32' }],
  source: null,
  modules: {},
  nodes: [
    leaf('input', 'io'),
    leaf('mod:block', 'module', { children: [leaf('conv'), leaf('relu')] }),
    leaf('add', 'op'),
    leaf('output', 'io'),
  ],
  edges: [
    edge('e0', 'input', 'conv', '0'),
    edge('e1', 'conv', 'relu', '0'),
    edge('e2', 'relu', 'add', '1'),
    edge('e3', 'input', 'add', '0'),
    edge('e4', 'add', 'output', '0'),
  ],
}

describe('computeVisible', () => {
  it('draws one visible edge for several slots fed by the same source (x * x)', () => {
    const g: GraphIR = {
      ...residual,
      edges: [...residual.edges, edge('e5', 'input', 'add', '2')],
    }
    const v = computeVisible(g, new Set())
    expect(v.edges.filter((e) => e.source === 'input' && e.target === 'add')).toHaveLength(1)
  })

  it('renders expanded containers as groups with parent links', () => {
    const v = computeVisible(residual, new Set())
    expect(v.nodes.map((n) => n.node.id)).toEqual(['input', 'mod:block', 'conv', 'relu', 'add', 'output'])
    expect(v.nodes.find((n) => n.node.id === 'mod:block')!.isGroup).toBe(true)
    expect(v.nodes.find((n) => n.node.id === 'conv')!.parentId).toBe('mod:block')
    expect(v.edges).toHaveLength(5)
    expect(v.edges[0].label).toBe('[1, 4]')
  })

  it('re-routes edges to a collapsed container and drops internal edges', () => {
    const v = computeVisible(residual, new Set(['mod:block']))
    expect(v.nodes.map((n) => n.node.id)).toEqual(['input', 'mod:block', 'add', 'output'])
    expect(v.nodes[1].isGroup).toBe(false)
    expect(v.edges.map((e) => e.id).sort()).toEqual(
      ['add->output', 'input->add', 'input->mod:block', 'mod:block->add'].sort(),
    )
  })

  it('honours collapsed flags from the IR', () => {
    const g: GraphIR = { ...residual, nodes: residual.nodes.map((n) => (n.children.length ? { ...n, collapsed: true } : n)) }
    expect([...initialCollapsed(g)]).toEqual(['mod:block'])
  })
})

describe('ELK layout', () => {
  it('lays out a nested graph top-to-bottom', async () => {
    const view = computeVisible(residual, new Set())
    const root = buildElkGraph(view)
    // Edges inside the block live on the block; cross-boundary edges on the root.
    const block = root.children!.find((c) => c.id === 'mod:block')!
    expect(block.edges!.map((e) => e.id)).toEqual(['conv->relu'])
    expect(root.edges).toHaveLength(4)

    const out = await new ELK().layout(root)
    const pos = new Map(out.children!.map((c) => [c.id, c]))
    expect(pos.get('input')!.y!).toBeLessThan(pos.get('mod:block')!.y!)
    expect(pos.get('mod:block')!.y!).toBeLessThan(pos.get('add')!.y!)
    expect(pos.get('add')!.y!).toBeLessThan(pos.get('output')!.y!)
    const inner = new Map(out.children!.find((c) => c.id === 'mod:block')!.children!.map((c) => [c.id, c]))
    expect(inner.get('conv')!.y!).toBeLessThan(inner.get('relu')!.y!)
  })

  it('produces absolute edge routes that start/end on node borders', async () => {
    const view = computeVisible(residual, new Set())
    const out = await new ELK().layout(buildElkGraph(view))

    // Absolute boxes for every node.
    const abs = new Map<string, { x: number; y: number; w: number; h: number }>()
    const walk = (n: ElkNode, ox: number, oy: number) => {
      for (const c of n.children ?? []) {
        const x = ox + c.x!
        const y = oy + c.y!
        abs.set(c.id, { x, y, w: c.width!, h: c.height! })
        walk(c, x, y)
      }
    }
    walk(out, 0, 0)

    const routes = extractEdgeRoutes(out)
    const near = (a: number, b: number) => Math.abs(a - b) < 1.5
    // conv->relu lives inside the group (group-relative coords); input->add is the skip edge on the root.
    for (const id of ['conv->relu', 'input->add', 'relu->add', 'input->conv']) {
      const [src, tgt] = id.split('->')
      const r = routes.get(id)!
      expect(r.points.length).toBeGreaterThanOrEqual(2)
      const first = r.points[0]
      const last = r.points[r.points.length - 1]
      const s = abs.get(src)!
      const t = abs.get(tgt)!
      expect(near(first.y, s.y + s.h)).toBe(true) // leaves the bottom of the source
      expect(first.x).toBeGreaterThanOrEqual(s.x - 1)
      expect(first.x).toBeLessThanOrEqual(s.x + s.w + 1)
      expect(near(last.y, t.y)).toBe(true) // enters the top of the target
      expect(last.x).toBeGreaterThanOrEqual(t.x - 1)
      expect(last.x).toBeLessThanOrEqual(t.x + t.w + 1)
      expect(r.label).toBeDefined()
    }
  })
})

describe('problemsByVisibleNode', () => {
  it('shows problems on the node itself, or on the collapsed container hiding it', () => {
    const problems = [
      { node_id: 'relu', message: 'bad relu' },
      { node_id: 'add', message: 'bad add' },
      { node_id: null, message: 'model-level' },
    ]
    const expanded = problemsByVisibleNode(computeVisible(residual, new Set()), problems)
    expect([...expanded.entries()]).toEqual([['relu', 'bad relu'], ['add', 'bad add']])

    const collapsed = problemsByVisibleNode(computeVisible(residual, new Set(['mod:block'])), [
      ...problems,
      { node_id: 'conv', message: 'bad conv' },
    ])
    expect(collapsed.get('mod:block')).toBe('bad relu\nbad conv')
    expect(collapsed.has('relu')).toBe(false)
  })
})
