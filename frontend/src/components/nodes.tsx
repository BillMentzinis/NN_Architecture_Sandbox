import { memo, useContext } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import type { FlowNode } from '../lib/layout'
import { nodeSubtitle } from '../lib/graphView'
import { ToggleContext } from './toggleContext'

function ToggleButton({ id, collapsed }: { id: string; collapsed: boolean }) {
  const toggle = useContext(ToggleContext)
  return (
    <button
      className="node-toggle nodrag"
      title={collapsed ? 'Expand' : 'Collapse'}
      onClick={(ev) => {
        ev.stopPropagation()
        toggle(id)
      }}
    >
      {collapsed ? '+' : '-'}
    </button>
  )
}

export const IRLeafNode = memo(function IRLeafNode({ data, selected }: NodeProps<FlowNode>) {
  const { ir, expandable, collapsed, problem } = data
  const depthLimited = ir.type === 'module' && ir.collapsed && !expandable
  return (
    <div
      className={`ir-node ir-${ir.type}${selected ? ' selected' : ''}${problem ? ' ir-problem' : ''}`}
      title={problem ?? (depthLimited ? 'Internals hidden by the depth setting' : undefined)}
    >
      <Handle type="target" position={Position.Top} />
      <div className="ir-node-head">
        <span className="ir-node-label">{ir.label}</span>
        {expandable && <ToggleButton id={ir.id} collapsed={collapsed} />}
        {depthLimited && <span className="ir-badge">depth</span>}
      </div>
      <div className="ir-node-sub">{nodeSubtitle(ir)}</div>
      <Handle type="source" position={Position.Bottom} />
    </div>
  )
})

export const IRGroupNode = memo(function IRGroupNode({ data, selected }: NodeProps<FlowNode>) {
  const { ir, problem } = data
  return (
    <div className={`ir-group${selected ? ' selected' : ''}${problem ? ' ir-problem' : ''}`} title={problem}>
      <Handle type="target" position={Position.Top} />
      <div className="ir-group-head">
        <ToggleButton id={ir.id} collapsed={false} />
        <span className="ir-node-label">{ir.label}</span>
        <span className="ir-node-sub">{ir.source_ref}</span>
      </div>
      <Handle type="source" position={Position.Bottom} />
    </div>
  )
})
