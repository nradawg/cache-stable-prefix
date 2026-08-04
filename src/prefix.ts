/**
 * The longest prefix two renders of a prompt genuinely share, measured in
 * tokens.
 *
 * The obvious implementation walks the two segment lists and counts the
 * leading segments whose text is equal. It is wrong in both directions,
 * and the two failures look nothing alike.
 *
 * IT OVER-REPORTS. Render one ends `As of 20`; render two appends `26` in
 * the next segment. Segment `body` is byte-identical, so the string
 * comparison says one segment is cached. The tokenizer says otherwise: the
 * fifth token was `20` and is now `2026`, so the cache is good for four
 * tokens and `body` — untouched, unedited — is the segment whose tail has
 * to be recomputed. A cache key built on the string answer claims a hit
 * and gets a silent miss on every call.
 *
 * IT UNDER-REPORTS. Two renders that split the same bytes at different
 * segment boundaries — `["ab", "c"]` and `["a", "bc"]` — have no leading
 * segment in common, yet they tokenise identically and the whole prompt is
 * cached. Rebuilding the prefix here throws away a cache that was never
 * broken.
 *
 * So the comparison is over the token sequence of the concatenation. The
 * authoritative answer is a token count; everything reported at segment
 * granularity is derived from where those tokens fall in characters, and a
 * segment counts as cached only when the stable tokens cover all of it in
 * BOTH renders.
 */

import { guardTokenizer, PrefixError, type Token, type Tokenizer } from './tokens.js';

export interface Segment {
  id: string;
  text: string;
  /**
   * Declared to differ between renders. Everything before the first
   * volatile segment is what the caller expects to stay cached — a KV
   * cache is a prefix, so one volatile segment ends the cacheable region
   * for every segment after it.
   */
  volatile?: boolean;
}

export interface PrefixAnalysis {
  /** Leading tokens identical in both renders. The cache is good for exactly this many. */
  stableTokens: number;
  /** Characters those tokens cover. Derived, and always a token boundary. */
  stableChars: number;
  /** Leading segments the stable tokens cover completely, in both renders. */
  stableSegments: number;
  /** The last segment fully inside the stable prefix, or undefined when none is. */
  lastStableSegment: string | undefined;
  /** Index of the first segment the stable prefix does not cover, or undefined. */
  brokenAt: number | undefined;
  /** Id of that segment. This is the segment whose cache is void. */
  brokenBy: string | undefined;
  /** Index of the first segment whose text differs, or undefined when none does. */
  firstDrift: number | undefined;
  /** Tokens in the first render. */
  totalTokens: number;
  /** Tokens of the first render that have to be computed again. */
  tokensRecomputed: number;
  /**
   * What the string comparison would have said: leading segments with
   * equal text. Exposed to be compared against `stableSegments`, not to be
   * used — see the module comment for the two ways it is wrong.
   */
  naiveStableSegments: number;
}

/**
 * The exact text the model will see.
 *
 * Plain concatenation, with no separator inserted. Any delimiter belongs
 * inside a segment, because a separator this function added would be
 * content no segment owns — and the whole point is that every character
 * traces back to a segment that can be named in a failure.
 */
export function renderSegments(segments: readonly Segment[]): string {
  return segments.map((segment) => segment.text).join('');
}

/**
 * How many leading segments the caller expects to stay cached: everything
 * before the first one declared volatile.
 */
export function declaredCacheablePrefix(segments: readonly Segment[]): number {
  const at = segments.findIndex((segment) => segment.volatile === true);
  return at === -1 ? segments.length : at;
}

/**
 * The stable prefix of two renders of the same prompt.
 *
 * `before` is the render whose cache is already held; `after` is the one
 * about to be sent. The two must describe the same prompt — same segment
 * ids, in the same order, with the same volatility declarations — because
 * a different segment list is a different prompt, and comparing them would
 * report a cache miss where there was never a cache.
 */
export function stablePrefix(
  before: readonly Segment[],
  after: readonly Segment[],
  tokenize: Tokenizer,
): PrefixAnalysis {
  // Checked here as well as inside `analysePrefix`, because rendering a
  // malformed list first would hand the caller's tokenizer the string
  // "undefined" and report whatever came back.
  assertSameShape(before, after);
  const guarded = guardTokenizer(tokenize);
  // Two calls, and two only. Tokenizing the same render again elsewhere in
  // the same check would give a caller with a stateful tokenizer a
  // different answer depending on how many times it was asked, which is
  // the sort of thing that reproduces once a week and never in a test.
  const tokensBefore = guarded(renderSegments(before));
  const tokensAfter = guarded(renderSegments(after));
  return analysePrefix(before, after, tokensBefore, tokensAfter);
}

/**
 * The same analysis for a caller who already holds the tokens.
 *
 * Nothing here calls the tokenizer, so the token arrays have to be
 * tokenizations of `renderSegments(before)` and `renderSegments(after)` —
 * that is checked, since an analysis of tokens belonging to some other
 * text would report a break in a segment that is fine.
 */
export function analysePrefix(
  before: readonly Segment[],
  after: readonly Segment[],
  tokensBefore: readonly Token[],
  tokensAfter: readonly Token[],
): PrefixAnalysis {
  assertSameShape(before, after);

  const textBefore = renderSegments(before);
  const textAfter = renderSegments(after);
  assertCovers(tokensBefore, textBefore, 'first');
  assertCovers(tokensAfter, textAfter, 'second');

  const stableTokens = commonTokenPrefix(tokensBefore, tokensAfter);

  // Two byte-identical renders that tokenise differently mean the
  // tokenizer is not a function of its input alone. Everything downstream
  // — which segment broke, how many tokens survive — would be noise
  // dressed as a measurement, so this stops here rather than reporting it.
  if (textBefore === textAfter && stableTokens !== tokensBefore.length) {
    throw new PrefixError(
      `The two renders are byte-identical (${textBefore.length} characters) yet the tokenizer ` +
        `produced different tokens for them, first differing at token ${stableTokens}. A ` +
        'tokenizer has to be a pure function of its input; nothing can be said about cache ' +
        'stability while it is not.',
      'badTokenizer',
    );
  }

  const stableChars = charsCovered(tokensBefore, stableTokens);
  // Both renders, and the smaller answer. A segment counts as cached only
  // when the identical run of tokens covers all of it on both sides; the
  // same segment can end at a different character offset in each render.
  const stableSegments = Math.min(
    coveredSegments(before, stableChars),
    coveredSegments(after, stableChars),
  );
  const broken = stableSegments < before.length ? stableSegments : undefined;
  const firstDriftIndex = before.findIndex(
    (segment, index) => segment.text !== after[index]?.text,
  );

  return {
    stableTokens,
    stableChars,
    stableSegments,
    lastStableSegment: stableSegments > 0 ? before[stableSegments - 1]?.id : undefined,
    brokenAt: broken,
    brokenBy: broken === undefined ? undefined : before[broken]?.id,
    firstDrift: firstDriftIndex === -1 ? undefined : firstDriftIndex,
    totalTokens: tokensBefore.length,
    tokensRecomputed: tokensBefore.length - stableTokens,
    naiveStableSegments: naiveStableSegments(before, after),
  };
}

/**
 * The answer a string comparison gives.
 *
 * Kept because a number nobody can see is a number nobody believes. The
 * tests compare it against the measured prefix in both directions.
 */
export function naiveStableSegments(
  before: readonly Segment[],
  after: readonly Segment[],
): number {
  let count = 0;
  while (count < before.length && before[count]?.text === after[count]?.text) count++;
  return count;
}

/**
 * How far two token sequences agree.
 *
 * Ids decide equality, since that is what the cache is keyed on. The text
 * is checked alongside because a tokenizer that returns one id for two
 * different pieces has already lost the ability to tell a cache hit from a
 * cache miss, and a prefix measured with it would be a guess.
 */
export function commonTokenPrefix(a: readonly Token[], b: readonly Token[]): number {
  const limit = Math.min(a.length, b.length);
  for (let index = 0; index < limit; index++) {
    const left = a[index];
    const right = b[index];
    if (left === undefined || right === undefined) return index;
    if (left.id !== right.id) return index;
    if (left.text !== right.text) {
      throw new PrefixError(
        `The tokenizer gave id ${left.id} to both ${JSON.stringify(left.text)} and ` +
          `${JSON.stringify(right.text)} at token ${index}. Ids that collide across different ` +
          'text make a changed prompt compare equal to a cached one, which is the failure this ' +
          'module is meant to catch.',
        'badTokenizer',
      );
    }
  }
  return limit;
}

/**
 * The tokens belong to the text they are about to be measured against.
 *
 * `guardTokenizer` already checks that a tokenization reassembles into the
 * string it was given; this checks that it was given THIS string. Handing
 * `analysePrefix` the tokens of a stale render is the one way to get a
 * confident, wrong segment named in a build failure.
 */
function assertCovers(tokens: readonly Token[], text: string, which: string): void {
  let at = 0;
  for (let index = 0; index < tokens.length; index++) {
    const piece = tokens[index]?.text ?? '';
    if (!text.startsWith(piece, at)) {
      throw new PrefixError(
        `The tokens given for the ${which} render do not reassemble into it: token ${index} ` +
          `reads ${JSON.stringify(piece)} at character ${at}. Tokenize the render these segments ` +
          'produce, not an earlier one.',
        'badTokenizer',
      );
    }
    at += piece.length;
  }
  if (at !== text.length) {
    throw new PrefixError(
      `The tokens given for the ${which} render cover ${at} of its ${text.length} characters. ` +
        'Tokenize the render these segments produce, not an earlier one.',
      'badTokenizer',
    );
  }
}

/** Characters the first `count` tokens cover. */
export function charsCovered(tokens: readonly Token[], count: number): number {
  let chars = 0;
  for (let index = 0; index < count && index < tokens.length; index++) {
    chars += tokens[index]?.text.length ?? 0;
  }
  return chars;
}

/** Tokens that lie wholly inside the character range `[from, to]`. */
export function tokensWithin(tokens: readonly Token[], from: number, to: number): number {
  let at = 0;
  let count = 0;
  for (const token of tokens) {
    const end = at + token.text.length;
    if (at >= from && end <= to) count++;
    at = end;
  }
  return count;
}

/** Character offset at which each segment ends. */
export function segmentEnds(segments: readonly Segment[]): number[] {
  const ends: number[] = [];
  let at = 0;
  for (const segment of segments) {
    at += segment.text.length;
    ends.push(at);
  }
  return ends;
}

/**
 * Leading segments that end at or before `chars`.
 *
 * The stop on the first uncovered segment is deliberate. A later segment
 * that happens to end inside the stable region cannot be cached while an
 * earlier one is not — the cache is a prefix, and a prefix with a hole in
 * it is not a prefix.
 */
function coveredSegments(segments: readonly Segment[], chars: number): number {
  let at = 0;
  let covered = 0;
  for (const segment of segments) {
    at += segment.text.length;
    if (at > chars) break;
    covered++;
  }
  return covered;
}

/**
 * Both lists describe the same prompt, or nothing is comparable.
 *
 * Fail closed. Two renders with different segment lists have no shared
 * notion of "segment three", so every id in a build failure would be
 * guesswork, and a caller who reordered their prompt would be told they
 * have a volatile field rather than a different prompt.
 */
export function assertSameShape(before: readonly Segment[], after: readonly Segment[]): void {
  assertSegments(before, 'first');
  assertSegments(after, 'second');
  if (before.length !== after.length) {
    throw new PrefixError(
      `The two renders have ${before.length} and ${after.length} segments. These are renders of ` +
        'two different prompts, not two renders of one; compare a prompt against itself with the ' +
        'same segments in the same order.',
      'shapeMismatch',
    );
  }
  for (let index = 0; index < before.length; index++) {
    const left = before[index];
    const right = after[index];
    if (left === undefined || right === undefined) continue;
    if (left.id !== right.id) {
      throw new PrefixError(
        `Segment ${index} is ${JSON.stringify(left.id)} in the first render and ` +
          `${JSON.stringify(right.id)} in the second. A prompt whose segments moved is a ` +
          'different prompt; reorder it in one place and compare the result against itself.',
        'shapeMismatch',
      );
    }
    if ((left.volatile === true) !== (right.volatile === true)) {
      throw new PrefixError(
        `Segment ${JSON.stringify(left.id)} is declared volatile in one render and not in the ` +
          'other. The declaration is what defines the cacheable prefix, so it has to be the same ' +
          'in both or there is no prefix to check.',
        'shapeMismatch',
      );
    }
  }
}

function assertSegments(segments: readonly Segment[], which: string): void {
  if (!Array.isArray(segments)) {
    throw new PrefixError(
      `The ${which} render is not an array of segments. Pass the ordered segments the prompt is ` +
        'assembled from.',
      'badArgs',
    );
  }
  const seen = new Set<string>();
  for (let index = 0; index < segments.length; index++) {
    const segment = segments[index];
    if (segment === null || typeof segment !== 'object') {
      throw new PrefixError(
        `Segment ${index} of the ${which} render is not an object with an id and text.`,
        'badArgs',
      );
    }
    if (typeof segment.id !== 'string' || segment.id.length === 0) {
      throw new PrefixError(
        `Segment ${index} of the ${which} render has no id. Every segment needs a non-empty id, ` +
          'because the id is what a build failure names.',
        'badArgs',
      );
    }
    if (typeof segment.text !== 'string') {
      throw new PrefixError(
        `Segment ${JSON.stringify(segment.id)} of the ${which} render has no text. A segment ` +
          'that renders to nothing should carry an empty string, not be left undefined.',
        'badArgs',
      );
    }
    if (seen.has(segment.id)) {
      throw new PrefixError(
        `Two segments of the ${which} render share the id ${JSON.stringify(segment.id)}. A ` +
          'failure naming that id would send the caller to the wrong one.',
        'badArgs',
      );
    }
    seen.add(segment.id);
  }
}
