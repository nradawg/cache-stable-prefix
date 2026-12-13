import { describe, expect, it } from 'vitest';
import {
  anthropicRequestToSegments,
  checkCacheStability,
  PrefixError,
  renderSegments,
  wordishTokenizer,
} from '../src/index.js';

const request = (year: string, toolDescription = 'Look up an order') => ({
  model: 'some-model',
  max_tokens: 100,
  tools: [
    { name: 'lookup', description: toolDescription, input_schema: { type: 'object', properties: {} } },
  ],
  system: [
    { type: 'text', text: 'You are a support agent.' },
    { type: 'text', text: 'Policy updated 20', cache_control: { type: 'ephemeral' } },
  ],
  messages: [
    { role: 'user', content: `${year} is the year` },
    { role: 'assistant', content: [{ type: 'text', text: 'ok' }] },
  ],
});

describe('anthropicRequestToSegments', () => {
  it('emits tools, then system, then messages, with stable ids', () => {
    const { segments, breakpoints } = anthropicRequestToSegments(request('25'));
    expect(segments.map((s) => s.id)).toEqual([
      'tools[0]',
      'system[0]',
      'system[1]',
      'messages[0].role',
      'messages[0].content',
      'messages[1].role',
      'messages[1].content[0]',
    ]);
    expect(breakpoints).toEqual(['system[1]']);
  });

  it('declares everything after the last cache_control block volatile', () => {
    const { segments } = anthropicRequestToSegments(request('25'));
    expect(segments.map((s) => s.volatile === true)).toEqual([false, false, false, true, true, true, true]);
  });

  it('uses the text of a text block and drops cache_control from the rendered text', () => {
    const { segments } = anthropicRequestToSegments(request('25'));
    expect(segments[2]!.text).toBe('Policy updated 20\n');
    expect(renderSegments(segments)).not.toContain('cache_control');
    expect(segments[0]!.text).toContain('"name":"lookup"');
  });

  it('passes two requests that differ only after the breakpoint', () => {
    const a = anthropicRequestToSegments(request('25')).segments;
    const b = anthropicRequestToSegments(request('26')).segments;
    const report = checkCacheStability(a, b, { tokenize: wordishTokenizer });
    expect(report.ok).toBe(true);
    expect(report.declaredSegments).toBe(3);
  });

  it('fails when a tool description drifts inside the cached prefix, and names the tool', () => {
    const a = anthropicRequestToSegments(request('25')).segments;
    const b = anthropicRequestToSegments(request('25', 'Look up an order 2')).segments;
    const report = checkCacheStability(a, b, { tokenize: wordishTokenizer });
    expect(report.ok).toBe(false);
    expect(report.problems[0]).toMatchObject({ kind: 'undeclaredDrift', segment: 'tools[0]' });
  });

  it('keeps key order, so a reordered tool object is seen as drift', () => {
    const a = anthropicRequestToSegments({ tools: [{ name: 'x', description: 'd', cache_control: {} }] }).segments;
    const b = anthropicRequestToSegments({ tools: [{ description: 'd', name: 'x', cache_control: {} }] }).segments;
    expect(checkCacheStability(a, b, { tokenize: wordishTokenizer }).ok).toBe(false);
  });

  it('with separator "" reproduces the seam break across a breakpoint', () => {
    const make = (year: string) =>
      anthropicRequestToSegments(
        {
          system: [
            { type: 'text', text: 'As of 20', cache_control: { type: 'ephemeral' } },
            { type: 'text', text: year },
          ],
        },
        { separator: '' },
      ).segments;
    const report = checkCacheStability(make('25'), make('26'), { tokenize: wordishTokenizer });
    expect(report.ok).toBe(false);
    expect(report.problems[0]).toMatchObject({ kind: 'seamBreak', segment: 'system[0]' });
  });

  it('with no breakpoint declares nothing cacheable by default, everything with whenNoBreakpoint stable', () => {
    const body = { system: 'hello', messages: [{ role: 'user', content: 'hi' }] };
    expect(anthropicRequestToSegments(body).segments.every((s) => s.volatile === true)).toBe(true);
    expect(
      anthropicRequestToSegments(body, { whenNoBreakpoint: 'stable' }).segments.some((s) => s.volatile),
    ).toBe(false);
    expect(anthropicRequestToSegments(body).segments.map((s) => s.id)).toEqual([
      'system',
      'messages[0].role',
      'messages[0].content',
    ]);
  });

  it('honours a caller-supplied order', () => {
    const { segments } = anthropicRequestToSegments(request('25'), { order: ['system', 'tools'] });
    expect(segments.map((s) => s.id)).toEqual(['system[0]', 'system[1]', 'tools[0]']);
  });

  it('refuses malformed input with badArgs instead of rendering "undefined"', () => {
    const code = (fn: () => unknown) => {
      try {
        fn();
      } catch (error) {
        return error instanceof PrefixError ? error.code : 'other';
      }
      return 'none';
    };
    expect(code(() => anthropicRequestToSegments(null as never))).toBe('badArgs');
    expect(code(() => anthropicRequestToSegments({ system: 5 as never }))).toBe('badArgs');
    expect(code(() => anthropicRequestToSegments({ messages: [{ content: 'x' } as never] }))).toBe('badArgs');
    expect(code(() => anthropicRequestToSegments({ messages: [{ role: 'user', content: 7 as never }] }))).toBe('badArgs');
    expect(code(() => anthropicRequestToSegments({ tools: [3] }))).toBe('badArgs');
  });
});
