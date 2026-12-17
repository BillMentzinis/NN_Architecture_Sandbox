import { createContext } from 'react'

/** Lets node components expand/collapse a container without prop drilling. */
export const ToggleContext = createContext<(id: string) => void>(() => {})
