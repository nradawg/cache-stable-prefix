import { describe, expect, it } from 'vitest';
import {
  analysePrefix,
  assertCacheStability,
  checkCacheStability,
  declaredCacheablePrefix,
  guardTokenizer,
  naiveStableSegments,
  PrefixError,
  renderSegments,
  stablePrefix,
  wordishTokenizer,
  type CheckOptions,
  type Segment,
  type Token,
  type Tokenizer,
} from '../src/index.js';

const seg = (id: string, text: string, volatile = false): Segment =>
  volatile ? { id, text, volatile: true } : { id, text };

const options: CheckOptions = { tokenize: wordishTokenizer };

/** The headline pair: a cached prompt ending `As of 20`, and `26` appended after it. */
const seamBefore: Segment[] = [seg('body', 'As of 20'), seg('tail', '', true)];
const seamAfter: Segment[] = [seg('body', 'As of 20'), seg('tail', '26', true)];

// ---------------------------------------------------------------------------
// The tokenizer contract
// ---------------------------------------------------------------------------

describe('a tokenizer that cannot say where a token sits is refused', () => {
  it('refuses a tokenizer that is not a function', () => {
    expect(() => guardTokenizer(undefined as unknown as Tokenizer)).toThrow(PrefixError);
    expect(() => guardTokenizer(undefined as unknown as Tokenizer)).toThrow(/tokenizer is required/);
  });

  it('refuses a result that is not an array', () => {
    const guarded = guardTokenizer(((): unknown => 42) as unknown as Tokenizer);
    expect(() => guarded('alpha')).toThrow(/array of \{id, text\} tokens/);
  });

  it('refuses a NaN token id, because NaN makes every position compare unequal', () => {
    const guarded = guardTokenizer((text) => [{ id: Number.NaN, text }]);
    expect(() => guarded('alpha')).toThrow(/non-negative safe integer/);
  });

  it('refuses a negative or fractional token id', () => {
    expect(() => guardTokenizer((text) => [{ id: -1, text }])('a')).toThrow(PrefixError);
    expect(() => guardTokenizer((text) => [{ id: 1.5, text }])('a')).toThrow(PrefixError);
  });

  it('refuses a token whose text is missing', () => {
    const guarded = guardTokenizer((() => [{ id: 1 }]) as unknown as Tokenizer);
    expect(() => guarded('a')).toThrow(/characters it covers/);
  });

  it('refuses pieces that do not reassemble into the input, naming the offset', () => {
    // A tokenizer that drops whitespace. The ids would still compare fine;
    // the character offsets would be fiction, and the offsets are how a
    // moved token is traced back to a segment.
    const lossy: Tokenizer = (text) =>
      (text.match(/\S+/g) ?? []).map((piece) => ({ id: piece.length, text: piece }));
    const guarded = guardTokenizer(lossy);
    expect(() => guarded('alpha beta')).toThrow(/do not reassemble/);
    expect(() => guarded('alpha beta')).toThrow(/character 5/);
  });

  it('refuses a tokenization that stops short of the end of the input', () => {
    const truncating: Tokenizer = (text) => [{ id: 1, text: text.slice(0, 2) }];
    expect(() => guardTokenizer(truncating)('alpha')).toThrow(/covered 2 of 5 characters/);
  });

  it('accepts a special token that covers no characters', () => {
    const withBos: Tokenizer = (text) => [{ id: 0, text: '' }, ...wordishTokenizer(text)];
    expect(guardTokenizer(withBos)('alpha')).toHaveLength(2);
  });

  it('copies the returned array, so a reused buffer cannot rewrite a decided answer', () => {
    const scratch: Token[] = [];
    const reusing: Tokenizer = (text) => {
      scratch.length = 0;
      scratch.push(...wordishTokenizer(text));
      return scratch;
    };
    const guarded = guardTokenizer(reusing);
    const first = guarded('alpha');
    guarded('beta gamma delta');
    expect(first.map((token) => token.text).join('')).toBe('alpha');
  });

  it('does not let a tokenizer that reuses one buffer make every prompt look stable', () => {
    // Without the copy, both renders point at the same array, every
    // position compares equal, and the seam disappears.
    const scratch: Token[] = [];
    const reusing: Tokenizer = (text) => {
      scratch.length = 0;
      scratch.push(...wordishTokenizer(text));
      return scratch;
    };
    expect(stablePrefix(seamBefore, seamAfter, reusing).stableTokens).toBe(4);
  });
});

describe('the demonstration tokenizer merges digit runs', () => {
  it('gives 20 and 2026 different ids', () => {
    const before = wordishTokenizer('As of 20').at(-1);
    const after = wordishTokenizer('As of 2026').at(-1);
    expect(before?.text).toBe('20');
    expect(after?.text).toBe('2026');
    expect(before?.id).not.toBe(after?.id);
  });

  it('gives one piece the same id in every render, not one per appearance', () => {
    // An id table filled in order of first appearance would report drift
    // that is not there — which is indistinguishable from the drift this
    // library exists to catch.
    const first = wordishTokenizer('alpha beta');
    const second = wordishTokenizer('beta alpha');
    expect(first[0]?.id).toBe(second[2]?.id);
  });

  it('reassembles arbitrary text', () => {
    for (const text of ['', 'a', '  ', 'As of 2026-08-03T14:22:07Z!', 'x\n\ty 1 2 3']) {
      expect(wordishTokenizer(text).map((token) => token.text).join('')).toBe(text);
    }
  });
});

// ---------------------------------------------------------------------------
// The seam: "20" + "26"
// ---------------------------------------------------------------------------

describe('appending 26 after a cached 20 voids the prefix', () => {
  it('is called stable by the string comparison', () => {
    // The naive answer, stated so the difference can be seen.
    expect(naiveStableSegments(seamBefore, seamAfter)).toBe(1);
    expect(seamBefore[0]?.text).toBe(seamAfter[0]?.text);
  });

  it('is not stable in tokens: the last token of the unchanged segment moved', () => {
    const analysis = stablePrefix(seamBefore, seamAfter, wordishTokenizer);
    expect(analysis.stableTokens).toBe(4);
    expect(analysis.totalTokens).toBe(5);
    expect(analysis.stableSegments).toBe(0);
  });

  it('names the byte-identical segment as the one whose cache is void', () => {
    const analysis = stablePrefix(seamBefore, seamAfter, wordishTokenizer);
    expect(analysis.brokenBy).toBe('body');
    expect(analysis.brokenAt).toBe(0);
    expect(analysis.lastStableSegment).toBeUndefined();
  });

  it('stops the stable region before the end of the unchanged segment', () => {
    // Six characters survive out of the eight the string comparison
    // claimed. The boundary is a token boundary, never a segment one.
    const analysis = stablePrefix(seamBefore, seamAfter, wordishTokenizer);
    expect(analysis.stableChars).toBe(6);
    expect(seamBefore[0]?.text.length).toBe(8);
  });

  it('fails the build and quotes both tokens', () => {
    const report = checkCacheStability(seamBefore, seamAfter, options);
    expect(report.ok).toBe(false);
    const problem = report.problems[0];
    expect(problem?.kind).toBe('seamBreak');
    expect(problem?.segment).toBe('body');
    expect(problem?.message).toContain('"20" became "2026"');
  });

  it('names the segment that caused it as well as the segment that broke', () => {
    const message = checkCacheStability(seamBefore, seamAfter, options).problems[0]?.message ?? '';
    expect(message).toContain('"body"');
    expect(message).toContain('"tail"');
    expect(message).toContain('byte-identical');
  });

  it('is not cured by declaring the appended segment volatile', () => {
    // `tail` is already declared volatile in both renders. The declaration
    // ends the cacheable prefix after `body`, and `body` is what broke.
    expect(seamAfter[1]?.volatile).toBe(true);
    expect(checkCacheStability(seamBefore, seamAfter, options).ok).toBe(false);
  });

  it('is cured by ending the cached region on a character the tokenizer will not merge', () => {
    const before = [seg('body', 'As of 20\n'), seg('tail', '', true)];
    const after = [seg('body', 'As of 20\n'), seg('tail', '26', true)];
    const report = checkCacheStability(before, after, options);
    expect(report.ok).toBe(true);
    expect(report.prefix.stableSegments).toBe(1);
    expect(report.prefix.tokensRecomputed).toBe(0);
  });

  it('reports how many tokens have to be computed again', () => {
    const analysis = stablePrefix(seamBefore, seamAfter, wordishTokenizer);
    expect(analysis.tokensRecomputed).toBe(analysis.totalTokens - analysis.stableTokens);
    expect(analysis.tokensRecomputed).toBe(1);
  });

  it('throws from assertCacheStability with the segment named in the message', () => {
    expect(() => assertCacheStability(seamBefore, seamAfter, options)).toThrow(PrefixError);
    try {
      assertCacheStability(seamBefore, seamAfter, options);
      expect.unreachable('the seam should have failed the build');
    } catch (error) {
      expect(error).toBeInstanceOf(PrefixError);
      expect((error as PrefixError).code).toBe('unstablePrefix');
      expect((error as Error).message).toContain('"body"');
      expect((error as Error).message).toContain('1 problem:');
    }
  });
});

// ---------------------------------------------------------------------------
// Volatile fields inside the cacheable prefix
// ---------------------------------------------------------------------------

describe('a field that differs between two renders fails the build, named', () => {
  const before = [
    seg('system', 'You are a helper.\n'),
    seg('header', 'request 1'),
    seg('body', '\nDo the thing.'),
  ];
  const after = [
    seg('system', 'You are a helper.\n'),
    seg('header', 'request 2'),
    seg('body', '\nDo the thing.'),
  ];

  it('fails the build', () => {
    expect(checkCacheStability(before, after, options).ok).toBe(false);
  });

  it('names the segment rather than the prompt', () => {
    const problem = checkCacheStability(before, after, options).problems[0];
    expect(problem?.kind).toBe('undeclaredDrift');
    expect(problem?.segment).toBe('header');
    expect(problem?.index).toBe(1);
  });

  it('quotes what the segment held in each render', () => {
    const problem = checkCacheStability(before, after, options).problems[0];
    expect(problem?.before).toBe('request 1');
    expect(problem?.after).toBe('request 2');
  });

  it('says what to do about it', () => {
    const message = checkCacheStability(before, after, options).problems[0]?.message ?? '';
    expect(message).toContain('declared volatile at the end of the prompt');
  });

  it('recognises a timestamp when both renders hold one', () => {
    const stampedBefore = [
      seg('system', 'You are a helper.\n'),
      seg('stamp', 'Generated at 2026-08-03T14:22:07Z\n'),
    ];
    const stampedAfter = [
      seg('system', 'You are a helper.\n'),
      seg('stamp', 'Generated at 2026-08-03T14:22:08Z\n'),
    ];
    const message =
      checkCacheStability(stampedBefore, stampedAfter, options).problems[0]?.message ?? '';
    expect(message).toContain('looks like a timestamp');
  });

  it('recognises a request id assembled at run time', () => {
    const id = (n: number) => `req-${'0'.repeat(4)}${n}-${'abcdef0123456789'}`;
    const idBefore = [seg('system', 'Help.\n'), seg('request', id(1))];
    const idAfter = [seg('system', 'Help.\n'), seg('request', id(2))];
    const message = checkCacheStability(idBefore, idAfter, options).problems[0]?.message ?? '';
    expect(message).toContain('looks like a hexadecimal identifier');
  });

  it('does not describe a shape only one render happens to have', () => {
    // A hint that fires on one side would have the message describe the
    // wrong thing; the verdict is unaffected either way.
    const oddBefore = [seg('system', 'Help.\n'), seg('note', 'due 2026-08-03T14:22:07Z')];
    const oddAfter = [seg('system', 'Help.\n'), seg('note', 'due soon')];
    const message = checkCacheStability(oddBefore, oddAfter, options).problems[0]?.message ?? '';
    expect(message).not.toContain('looks like');
  });

  it('reports every drifting segment in the prefix, not only the first', () => {
    const manyBefore = [
      seg('system', 'Help.\n'),
      seg('one', 'alpha\n'),
      seg('two', 'gamma\n'),
      seg('body', 'go'),
    ];
    const manyAfter = [
      seg('system', 'Help.\n'),
      seg('one', 'beta\n'),
      seg('two', 'delta\n'),
      seg('body', 'go'),
    ];
    const report = checkCacheStability(manyBefore, manyAfter, options);
    expect(report.problems.map((problem) => problem.segment)).toEqual(['one', 'two']);
  });

  it('accepts the same drift once the segment is declared volatile and sits last', () => {
    const okBefore = [seg('system', 'You are a helper.\n'), seg('header', 'request 1', true)];
    const okAfter = [seg('system', 'You are a helper.\n'), seg('header', 'request 2', true)];
    const report = checkCacheStability(okBefore, okAfter, options);
    expect(report.ok).toBe(true);
    expect(report.problems).toEqual([]);
  });

  it('ignores drift after the declared boundary', () => {
    const tailBefore = [
      seg('system', 'Help.\n'),
      seg('stamp', '1000\n', true),
      seg('query', 'first question'),
    ];
    const tailAfter = [
      seg('system', 'Help.\n'),
      seg('stamp', '2000\n', true),
      seg('query', 'second question'),
    ];
    expect(checkCacheStability(tailBefore, tailAfter, options).ok).toBe(true);
  });

  it('does not fail the build for drift that costs no tokens', () => {
    // Same bytes, split at a different segment boundary. The segment texts
    // differ, the token sequence does not, and a gate that fails here
    // teaches its callers to switch it off.
    const splitBefore = [seg('a', 'ab'), seg('b', 'c')];
    const splitAfter = [seg('a', 'a'), seg('b', 'bc')];
    const report = checkCacheStability(splitBefore, splitAfter, options);
    expect(report.ok).toBe(true);
    expect(report.prefix.stableSegments).toBe(2);
    expect(naiveStableSegments(splitBefore, splitAfter)).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// The declared boundary
// ---------------------------------------------------------------------------

describe('a volatile segment placed early strands the cacheable content behind it', () => {
  const before = [
    seg('system', 'You are a careful assistant.\n'),
    seg('stamp', 'now 1000\n', true),
    seg('tools', 'tools: alpha beta gamma\n'),
    seg('examples', 'example one two three\n'),
  ];
  const after = [
    seg('system', 'You are a careful assistant.\n'),
    seg('stamp', 'now 2000\n', true),
    seg('tools', 'tools: alpha beta gamma\n'),
    seg('examples', 'example one two three\n'),
  ];

  it('warns rather than failing, because the prompt is correct and only costs more', () => {
    const report = checkCacheStability(before, after, options);
    expect(report.ok).toBe(true);
    expect(report.problems.map((problem) => problem.severity)).toEqual(['warning']);
  });

  it('counts the tokens a reordering would recover', () => {
    const problem = checkCacheStability(before, after, options).problems[0];
    expect(problem?.kind).toBe('strandedPrefix');
    expect(problem?.strandedTokens).toBeGreaterThan(10);
    expect(problem?.message).toContain('"tools", "examples"');
  });

  it('says nothing when the volatile segment is last', () => {
    const tidyBefore = [before[0]!, before[2]!, before[3]!, before[1]!];
    const tidyAfter = [after[0]!, after[2]!, after[3]!, after[1]!];
    expect(checkCacheStability(tidyBefore, tidyAfter, options).problems).toEqual([]);
  });

  it('counts only the unchanging run, not content that varies of its own accord', () => {
    // Reordering cannot cache a segment that differs anyway, and promising
    // the caller those tokens is a promise the reorder will not keep.
    const mixedBefore = [before[0]!, before[1]!, seg('query', 'first question')];
    const mixedAfter = [after[0]!, after[1]!, seg('query', 'second question')];
    expect(checkCacheStability(mixedBefore, mixedAfter, options).problems).toEqual([]);
  });

  it('puts the declared boundary at the first volatile segment', () => {
    expect(declaredCacheablePrefix(before)).toBe(1);
    expect(declaredCacheablePrefix([seg('a', 'x'), seg('b', 'y')])).toBe(2);
    expect(declaredCacheablePrefix([seg('a', 'x', true), seg('b', 'y')])).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Fail closed on anything that is not two renders of one prompt
// ---------------------------------------------------------------------------

describe('two renders of different prompts are refused rather than compared', () => {
  it('refuses segment lists of different lengths', () => {
    expect(() => stablePrefix([seg('a', 'x')], [seg('a', 'x'), seg('b', 'y')], wordishTokenizer))
      .toThrow(/two different prompts/);
  });

  it('refuses segments whose ids do not line up', () => {
    expect(() => stablePrefix([seg('a', 'x')], [seg('b', 'x')], wordishTokenizer)).toThrow(
      /Segment 0 is "a" in the first render and "b" in the second/,
    );
  });

  it('refuses a volatility declaration that differs between renders', () => {
    const left = [seg('a', 'x'), seg('b', 'y', true)];
    const right = [seg('a', 'x'), seg('b', 'y')];
    expect(() => stablePrefix(left, right, wordishTokenizer)).toThrow(/declared volatile in one/);
  });

  it('refuses two segments sharing one id, since a failure could not name either', () => {
    const twice = [seg('a', 'x'), seg('a', 'y')];
    expect(() => stablePrefix(twice, twice, wordishTokenizer)).toThrow(/share the id "a"/);
  });

  it('refuses an empty segment id', () => {
    expect(() => stablePrefix([seg('', 'x')], [seg('', 'x')], wordishTokenizer)).toThrow(
      /needs a non-empty id/,
    );
  });

  it('refuses a segment with no text rather than rendering the word undefined', () => {
    const broken = [{ id: 'a' }] as unknown as Segment[];
    expect(() => stablePrefix(broken, broken, wordishTokenizer)).toThrow(/has no text/);
  });

  it('refuses a malformed segment list before it touches the tokenizer', () => {
    let calls = 0;
    const counting: Tokenizer = (text) => {
      calls++;
      return wordishTokenizer(text);
    };
    const broken = [{ id: 'a' }] as unknown as Segment[];
    expect(() => checkCacheStability(broken, broken, { tokenize: counting })).toThrow(PrefixError);
    expect(calls).toBe(0);
  });

  it('refuses a check with no options object', () => {
    expect(() =>
      checkCacheStability(seamBefore, seamAfter, undefined as unknown as CheckOptions),
    ).toThrow(/options object carrying the tokenizer/);
  });

  it('refuses a check with no tokenizer', () => {
    expect(() => checkCacheStability(seamBefore, seamAfter, {} as CheckOptions)).toThrow(
      /tokenizer is required/,
    );
  });
});

describe('a tokenizer that contradicts itself stops the analysis', () => {
  it('refuses to report on byte-identical renders that tokenise differently', () => {
    let calls = 0;
    const drifting: Tokenizer = (text) => [
      ...wordishTokenizer(text),
      { id: 900 + calls++, text: '' },
    ];
    const same = [seg('a', 'alpha beta')];
    expect(() => stablePrefix(same, same, drifting)).toThrow(/pure function of its input/);
  });

  it('refuses one id shared by two different pieces', () => {
    const collapsing: Tokenizer = (text) =>
      wordishTokenizer(text).map((token) => ({ id: 7, text: token.text }));
    expect(() => stablePrefix(seamBefore, seamAfter, collapsing)).toThrow(
      /gave id 7 to both "20" and "2026"/,
    );
  });

  it('refuses tokens that belong to some earlier render', () => {
    const stale = wordishTokenizer('a completely different prompt');
    expect(() => analysePrefix(seamBefore, seamAfter, stale, wordishTokenizer('As of 2026'))).toThrow(
      /do not reassemble into it/,
    );
  });
});

// ---------------------------------------------------------------------------
// The analysis itself
// ---------------------------------------------------------------------------

describe('the stable prefix is measured in tokens, not segments or characters', () => {
  it('reports the whole prompt when the two renders are identical', () => {
    const same = [seg('a', 'You are a helper.\n'), seg('b', 'Answer briefly.')];
    const analysis = stablePrefix(same, same, wordishTokenizer);
    expect(analysis.stableTokens).toBe(analysis.totalTokens);
    expect(analysis.stableSegments).toBe(2);
    expect(analysis.brokenBy).toBeUndefined();
    expect(analysis.brokenAt).toBeUndefined();
    expect(analysis.tokensRecomputed).toBe(0);
    expect(analysis.firstDrift).toBeUndefined();
  });

  it('keeps every token of the earlier prompt when text is appended at a clean boundary', () => {
    const before = [seg('a', 'Answer briefly.\n'), seg('b', '')];
    const after = [seg('a', 'Answer briefly.\n'), seg('b', 'Then stop.')];
    const analysis = stablePrefix(before, after, wordishTokenizer);
    expect(analysis.stableTokens).toBe(analysis.totalTokens);
    expect(analysis.tokensRecomputed).toBe(0);
    // `b` grew, so it is not covered in the second render even though it
    // is covered in the first, and the smaller answer is the true one.
    expect(analysis.lastStableSegment).toBe('a');
    expect(analysis.stableSegments).toBe(1);
  });

  it('leaves nothing stable when the first token changes', () => {
    const before = [seg('a', 'alpha'), seg('b', ' beta')];
    const after = [seg('a', 'gamma'), seg('b', ' beta')];
    const analysis = stablePrefix(before, after, wordishTokenizer);
    expect(analysis.stableTokens).toBe(0);
    expect(analysis.stableSegments).toBe(0);
    expect(analysis.stableChars).toBe(0);
    expect(analysis.brokenBy).toBe('a');
  });

  it('ends the stable region on a token boundary, not a segment boundary', () => {
    const analysis = stablePrefix(seamBefore, seamAfter, wordishTokenizer);
    const tokens = wordishTokenizer(renderSegments(seamBefore));
    const covered = tokens
      .slice(0, analysis.stableTokens)
      .map((token) => token.text)
      .join('');
    expect(covered.length).toBe(analysis.stableChars);
    expect(covered).toBe('As of ');
  });

  it('does not let an empty segment move the boundary', () => {
    const plain = stablePrefix(seamBefore, seamAfter, wordishTokenizer);
    const padded = stablePrefix(
      [seg('pad', ''), ...seamBefore],
      [seg('pad', ''), ...seamAfter],
      wordishTokenizer,
    );
    expect(padded.stableTokens).toBe(plain.stableTokens);
    expect(padded.stableChars).toBe(plain.stableChars);
    // The empty segment is covered by zero tokens, so it is stable and the
    // segment that broke is still `body`.
    expect(padded.stableSegments).toBe(1);
    expect(padded.brokenBy).toBe('body');
  });

  it('handles a prompt with no segments at all', () => {
    const analysis = stablePrefix([], [], wordishTokenizer);
    expect(analysis.stableTokens).toBe(0);
    expect(analysis.totalTokens).toBe(0);
    expect(analysis.stableSegments).toBe(0);
    expect(analysis.brokenBy).toBeUndefined();
    expect(checkCacheStability([], [], options).ok).toBe(true);
  });

  it('counts a segment as cached only when both renders cover all of it', () => {
    // `a` ends at character 2 in the first render and 3 in the second. The
    // stable run covers 2 characters, so `a` is cached in one render and
    // not the other, and the smaller answer is the true one.
    const before = [seg('a', 'ab'), seg('b', '! x')];
    const after = [seg('a', 'abc'), seg('b', '! x')];
    const analysis = stablePrefix(before, after, wordishTokenizer);
    expect(analysis.stableTokens).toBe(0);
    expect(analysis.stableSegments).toBe(0);
  });

  it('names the last stable segment and the first broken one consistently', () => {
    const before = [seg('sys', 'Help.\n'), seg('mid', 'alpha\n'), seg('end', 'beta')];
    const after = [seg('sys', 'Help.\n'), seg('mid', 'alpha\n'), seg('end', 'gamma')];
    const analysis = stablePrefix(before, after, wordishTokenizer);
    expect(analysis.lastStableSegment).toBe('mid');
    expect(analysis.brokenAt).toBe(2);
    expect(analysis.brokenBy).toBe('end');
  });

  it('renders segments by plain concatenation, adding no separator of its own', () => {
    expect(renderSegments([seg('a', 'one'), seg('b', 'two')])).toBe('onetwo');
    expect(renderSegments([])).toBe('');
  });
});

describe('the string answer and the token answer disagree in both directions', () => {
  it('over-reports at a re-tokenised seam', () => {
    const analysis = stablePrefix(seamBefore, seamAfter, wordishTokenizer);
    expect(analysis.naiveStableSegments).toBe(1);
    expect(analysis.stableSegments).toBe(0);
  });

  it('under-reports when two renders split the same bytes differently', () => {
    const before = [seg('a', 'ab'), seg('b', 'c')];
    const after = [seg('a', 'a'), seg('b', 'bc')];
    const analysis = stablePrefix(before, after, wordishTokenizer);
    expect(analysis.naiveStableSegments).toBe(0);
    expect(analysis.stableSegments).toBe(2);
  });

  it('agrees with the token answer when nothing merges across the boundary', () => {
    const before = [seg('a', 'Help.\n'), seg('b', 'alpha')];
    const after = [seg('a', 'Help.\n'), seg('b', 'beta')];
    const analysis = stablePrefix(before, after, wordishTokenizer);
    expect(analysis.naiveStableSegments).toBe(1);
    expect(analysis.stableSegments).toBe(1);
  });
});

describe('the report is something a build can act on', () => {
  it('returns the report and throws nothing when the prefix holds', () => {
    const same = [seg('a', 'Help.\n'), seg('b', 'now', true)];
    const other = [seg('a', 'Help.\n'), seg('b', 'later', true)];
    const report = assertCacheStability(same, other, options);
    expect(report.ok).toBe(true);
    expect(report.declaredSegments).toBe(1);
  });

  it('does not throw for warnings alone', () => {
    const before = [seg('a', 'Help.\n'), seg('t', '1000\n', true), seg('tail', 'stop here now')];
    const after = [seg('a', 'Help.\n'), seg('t', '2000\n', true), seg('tail', 'stop here now')];
    expect(() => assertCacheStability(before, after, options)).not.toThrow();
    expect(checkCacheStability(before, after, options).problems).toHaveLength(1);
  });

  it('numbers every failing segment in the thrown message', () => {
    const before = [seg('a', 'Help.\n'), seg('one', 'alpha\n'), seg('two', 'gamma\n')];
    const after = [seg('a', 'Help.\n'), seg('one', 'beta\n'), seg('two', 'delta\n')];
    try {
      assertCacheStability(before, after, options);
      expect.unreachable('two drifting segments should have failed the build');
    } catch (error) {
      const message = (error as Error).message;
      expect(message).toContain('2 problems:');
      expect(message).toContain('  1. ');
      expect(message).toContain('  2. ');
    }
  });

  it('every problem names a segment that exists in the prompt', () => {
    const before = [seg('a', 'Help.\n'), seg('t', '1000\n', true), seg('tail', 'stop here now')];
    const after = [seg('a', 'Help.\n'), seg('t', '2000\n', true), seg('tail', 'stop here now')];
    const ids = new Set(before.map((segment) => segment.id));
    for (const problem of checkCacheStability(before, after, options).problems) {
      expect(ids.has(problem.segment)).toBe(true);
    }
  });

  it('shortens a long excerpt instead of pasting the whole segment into the message', () => {
    const long = (tail: string) => `${'alpha beta gamma delta '.repeat(6)}${tail}`;
    const before = [seg('a', 'Help.\n'), seg('b', long('one'))];
    const after = [seg('a', 'Help.\n'), seg('b', long('two'))];
    const problem = checkCacheStability(before, after, options).problems[0];
    expect(problem?.before?.length).toBeLessThanOrEqual(49);
    expect(problem?.before?.endsWith('…')).toBe(true);
  });

  // A message that reads as assembled output gets skimmed, and the number
  // sitting in the middle of it gets skimmed too. These pin the agreement
  // for the counts that can legitimately be one.
  it('agrees the verb with a single recomputed token at a seam', () => {
    const message = checkCacheStability(seamBefore, seamAfter, options).problems[0]?.message ?? '';
    expect(message).toContain('1 token is recomputed as it stands.');
    expect(message).not.toContain('1 token are');
  });

  it('agrees the verb with several recomputed tokens at a seam', () => {
    const before = [seg('body', 'As of 20'), seg('tail', ' and more text here', true)];
    const after = [seg('body', 'As of 20'), seg('tail', '26 and more text here', true)];
    const message = checkCacheStability(before, after, options).problems[0]?.message ?? '';
    expect(message).toMatch(/[2-9]\d* tokens are recomputed as it stands\./);
  });

  it('agrees the verb when one drifting token is recomputed', () => {
    // The drifting word is the final token, so exactly one is recomputed.
    const before = [seg('a', 'Help.\n'), seg('b', 'alpha')];
    const after = [seg('a', 'Help.\n'), seg('b', 'gamma')];
    const report = checkCacheStability(before, after, options);
    expect(report.prefix.tokensRecomputed).toBe(1);
    const message = report.problems[0]?.message ?? '';
    expect(message).toContain('1 token from position');
    expect(message).toContain('onward is recomputed on every call');
  });

  it('agrees the verb when several drifting tokens are recomputed', () => {
    const before = [seg('a', 'Help.\n'), seg('b', 'alpha beta gamma\n')];
    const after = [seg('a', 'Help.\n'), seg('b', 'delta epsilon zeta\n')];
    const message = checkCacheStability(before, after, options).problems[0]?.message ?? '';
    expect(message).toMatch(/[2-9]\d* tokens from position \d+ onward are recomputed/);
  });

  it('agrees the verb and the noun for a single stranded token', () => {
    const before = [seg('a', 'Help.\n'), seg('t', '1000\n', true), seg('tail', 'x')];
    const after = [seg('a', 'Help.\n'), seg('t', '2000\n', true), seg('tail', 'x')];
    const problem = checkCacheStability(before, after, options).problems[0];
    expect(problem?.strandedTokens).toBe(1);
    expect(problem?.message).toContain('1 token of content that is identical in both renders sits');
    expect(problem?.message).toContain('in segment "tail"');
  });

  // The README shows this exact pair and quotes this exact message. A
  // sample that has drifted from the code is worse than no sample.
  it('produces the seam failure the README documents', () => {
    const render = (year: string): Segment[] => [
      seg('system', 'You are a support agent.\n'),
      seg('policy', 'Refund policy last updated 20'),
      seg('year', year, true),
    ];
    const report = checkCacheStability(render('25'), render('26'), options);
    expect(report.ok).toBe(false);
    expect(report.declaredSegments).toBe(2);
    expect(report.prefix.stableSegments).toBe(1);
    expect(report.prefix.totalTokens).toBe(20);
    expect(report.prefix.tokensRecomputed).toBe(1);
    const problem = report.problems[0];
    expect(problem?.kind).toBe('seamBreak');
    expect(problem?.segment).toBe('policy');
    expect(problem?.message).toContain(
      'Segment "policy" (index 1) is byte-identical in both renders, yet the token-stable ' +
        'prefix ends at token 19, before the segment does: "2025" became "2026".',
    );
  });

  it('is cured by the newline the README recommends', () => {
    const render = (year: string): Segment[] => [
      seg('system', 'You are a support agent.\n'),
      seg('policy', 'Refund policy last updated 20\n'),
      seg('year', year, true),
    ];
    const report = checkCacheStability(render('25'), render('26'), options);
    expect(report.ok).toBe(true);
    expect(report.problems).toHaveLength(0);
    expect(report.prefix.stableSegments).toBe(2);
  });

  it('agrees the verb and the noun for several stranded segments', () => {
    const before = [seg('a', 'Help.\n'), seg('t', '1000\n', true), seg('x', 'one '), seg('y', 'two')];
    const after = [seg('a', 'Help.\n'), seg('t', '2000\n', true), seg('x', 'one '), seg('y', 'two')];
    const problem = checkCacheStability(before, after, options).problems[0];
    expect(problem?.message).toMatch(/[2-9]\d* tokens of content that is identical in both renders sit /);
    expect(problem?.message).toContain('in segments "x", "y"');
  });
});
