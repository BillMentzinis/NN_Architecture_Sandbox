import { describe, expect, it } from 'vitest'
import { parseInputs } from './api'

describe('parseInputs', () => {
  it('parses a single float input with commas or spaces', () => {
    expect(parseInputs('1, 3, 32, 32')).toEqual({ inputs: [{ shape: [1, 3, 32, 32], dtype: 'float32' }] })
    expect(parseInputs(' 1 3 32 32 ')).toEqual({ inputs: [{ shape: [1, 3, 32, 32], dtype: 'float32' }] })
  })

  it('parses several inputs with dtypes', () => {
    expect(parseInputs('2, 16 : int64 ; 2, 16 : bool ; 2,8')).toEqual({
      inputs: [
        { shape: [2, 16], dtype: 'int64' },
        { shape: [2, 16], dtype: 'bool' },
        { shape: [2, 8], dtype: 'float32' },
      ],
    })
  })

  it.each([
    ['', 'Input: shape must be'],
    ['1, 0, 3', 'Input: shape must be'],
    ['1, 2.5', 'Input: shape must be'],
    ['2, 3 : complex64', 'Input: dtype must be one of'],
    ['2, 3 : int64 : x', 'use "shape : dtype"'],
    ['2 ; ', 'Input 2: shape must be'],
  ])('rejects %j', (text, message) => {
    const result = parseInputs(text)
    expect('error' in result && result.error).toContain(message)
  })
})
