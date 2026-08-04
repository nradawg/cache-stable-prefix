/**
 * The build gate: two renders of one prompt in, a list of named segments
 * to fix out.
 *
 * The failure this prevents is a prompt that quietly stops being cached.
 * Somebody adds `Generated at 2026-08-03T14:22:07Z` to the system header,
 * every call recomputes the whole prefix, latency doubles and the bill
 * follows, and nothing in the code review looks wrong — the diff is one
 * line and the prompt still reads correctly. Nobody notices for a month.
 *
 * The obvious gate greps the prompt for things that look like timestamps.
 * That misses the request id formatted as an integer, misses the sorted
 * map that is not sorted, misses the locale-dependent number, and fires on
 * a date that is part of the fixed instructions. So volatility is not
 * guessed at here: it is OBSERVED. Render the same logical prompt twice
 * and anything that differs is volatile by definition, whatever it looks
 * like.
 *
 * Two things fail the build, and the second is the one nobody expects:
 *
 *   1. A segment inside the cacheable prefix whose text differs and was
 *      not declared volatile.
 *   2. A segment inside the cacheable prefix whose text is IDENTICAL, and
 *      whose tokens moved anyway, because a change after it re-tokenised
 *      the seam. Declaring the varying field volatile does not help here.
 *      Moving it past a boundary the tokenizer will not merge across does.
 *
 * A volatile segment that is not last is reported too, as a warning: the
 * prompt is correct, merely more expensive than it needs to be, and the
 * ordering is sometimes forced by a chat template the caller does not
 * control.
 */

import {
  analysePrefix,
  assertSameShape,
  declaredCacheablePrefix,
  renderSegments,
  segmentEnds,
  tokensWithin,
  type PrefixAnalysis,
  type Segment,
} from './prefix.js';
import { guardTokenizer, PrefixError, type Token, type Tokenizer } from './tokens.js';

export type ProblemKind = 'undeclaredDrift' | 'seamBreak' | 'strandedPrefix';

export interface Problem {
  kind: ProblemKind;
  /** Warnings do not fail the build. Errors do. */
  severity: 'error' | 'warning';
  /** The segment the caller has to change. */
  segment: string;
  index: number;
  /** A full sentence naming what went wrong and what to do about it. */
  message: string;
  /** On `undeclaredDrift`: what the segment held in each render, shortened. */
  before?: string;
  after?: string;
  /** On `seamBreak`: the token position at which the two renders diverge. */
  tokenIndex?: number;
  /** On `strandedPrefix`: tokens that could be cached under a different order. */
  strandedTokens?: number;
}

export interface StabilityReport {
  /** True when nothing of severity `error` was found. */
  ok: boolean;
  prefix: PrefixAnalysis;
  /** Segments the caller expects to stay cached: everything before the first volatile one. */
  declaredSegments: number;
  problems: Problem[];
}

export interface CheckOptions {
  tokenize: Tokenizer;
}

/**
 * Compare two renders and report what breaks the cache.
 *
 * Never throws for an unstable prefix — that is the answer, not an error.
 * It throws only when the comparison itself cannot be made: a malformed
 * segment list, two different prompts, a tokenizer that contradicts
 * itself.
 */
export function checkCacheStability(
  before: readonly Segment[],
  after: readonly Segment[],
  options: CheckOptions,
): StabilityReport {
  if (options === null || typeof options !== 'object') {
    throw new PrefixError(
      'checkCacheStability needs an options object carrying the tokenizer, as ' +
        '{ tokenize }. Cache stability cannot be established without one.',
      'badArgs',
    );
  }
  const guarded = guardTokenizer(options.tokenize);
  // Before the tokenizer is touched. A malformed segment list should come
  // back as "segment 3 has no text", not as whatever a caller's tokenizer
  // does when handed the string "undefined".
  assertSameShape(before, after);
  // Each render is tokenized once, here, and the arrays are threaded
  // through everything below. Every helper that re-tokenized would be a
  // second chance for a stateful tokenizer to answer differently, and the
  // report would then describe a prompt that was never sent.
  const tokensBefore = guarded(renderSegments(before));
  const tokensAfter = guarded(renderSegments(after));
  const prefix = analysePrefix(before, after, tokensBefore, tokensAfter);
  const declaredSegments = declaredCacheablePrefix(before);
  const problems: Problem[] = [];

  // Drift is reported only from the point the prefix actually broke. A
  // segment that differs but sits INSIDE the stable token run costs
  // nothing — two renders can split the same bytes at different segment
  // boundaries and tokenise identically — and a gate that fails the build
  // for that teaches its callers to switch it off.
  for (let index = prefix.stableSegments; index < declaredSegments; index++) {
    const left = before[index];
    const right = after[index];
    if (left === undefined || right === undefined) continue;
    if (left.text === right.text) continue;
    const shape = sharedShape(left.text, right.text);
    problems.push({
      kind: 'undeclaredDrift',
      severity: 'error',
      segment: left.id,
      index,
      before: excerpt(left.text),
      after: excerpt(right.text),
      message:
        `Segment ${JSON.stringify(left.id)} (index ${index}) differs between two renders of the ` +
        `same prompt and sits inside the cacheable prefix, which covers indexes 0 to ` +
        `${declaredSegments - 1}. It reads ${JSON.stringify(excerpt(left.text))} in the first ` +
        `render and ${JSON.stringify(excerpt(right.text))} in the second` +
        (shape === undefined ? '' : `, which looks like ${shape}`) +
        `. ${plural(prefix.tokensRecomputed, 'token')} from position ${prefix.stableTokens} ` +
        `onward ${agree(prefix.tokensRecomputed, 'is', 'are')} recomputed on every call. Move ` +
        'the varying value into a segment declared volatile at the end of the prompt, or hold ' +
        'it constant.',
    });
  }

  // The case the string comparison cannot see: a segment nobody touched,
  // whose tokens moved because the text after it changed shape.
  const broken = prefix.brokenAt;
  if (broken !== undefined && broken < declaredSegments) {
    const segment = before[broken];
    const counterpart = after[broken];
    if (segment !== undefined && counterpart !== undefined && segment.text === counterpart.text) {
      problems.push({
        kind: 'seamBreak',
        severity: 'error',
        segment: segment.id,
        index: broken,
        tokenIndex: prefix.stableTokens,
        message: seamMessage(before, prefix, broken, tokensBefore, tokensAfter),
      });
    }
  }

  const stranded = strandedProblem(before, after, tokensBefore);
  if (stranded !== undefined) problems.push(stranded);

  // Errors first, then warnings, each in prompt order. A seam break is
  // found after the drift that caused it but sits at an earlier segment,
  // and a caller reading the list from the top should be reading it in the
  // order the prompt is assembled.
  const rank = (problem: Problem): number => (problem.severity === 'error' ? 0 : 1);
  problems.sort((a, b) => rank(a) - rank(b) || a.index - b.index);

  return {
    ok: !problems.some((problem) => problem.severity === 'error'),
    prefix,
    declaredSegments,
    problems,
  };
}

/**
 * The same check, as a build step.
 *
 * Returns the report when the prefix holds, throws with every failing
 * segment named when it does not. Warnings come back in the report either
 * way — a warning that throws is a warning nobody keeps.
 */
export function assertCacheStability(
  before: readonly Segment[],
  after: readonly Segment[],
  options: CheckOptions,
): StabilityReport {
  const report = checkCacheStability(before, after, options);
  const errors = report.problems.filter((problem) => problem.severity === 'error');
  if (errors.length > 0) {
    const numbered = errors.map((problem, at) => `  ${at + 1}. ${problem.message}`).join('\n');
    throw new PrefixError(
      `The cacheable prefix is not token-stable across two renders of this prompt. Of ` +
        `${report.declaredSegments} segments expected to stay cached, ${report.prefix.stableSegments} ` +
        `did, and ${report.prefix.tokensRecomputed} of ${report.prefix.totalTokens} tokens have ` +
        `to be recomputed. ${errors.length} problem${errors.length === 1 ? '' : 's'}:\n${numbered}`,
      'unstablePrefix',
    );
  }
  return report;
}

/**
 * The seam, quoted.
 *
 * An abstract "the tokens moved" gets argued with; the two tokens side by
 * side do not. This reports the token that was cached, the token that
 * replaced it, and the segment whose text is responsible — which is
 * usually not the segment that broke.
 */
function seamMessage(
  before: readonly Segment[],
  prefix: PrefixAnalysis,
  broken: number,
  tokensBefore: readonly Token[],
  tokensAfter: readonly Token[],
): string {
  const wasToken = tokensBefore[prefix.stableTokens];
  const nowToken = tokensAfter[prefix.stableTokens];
  const segment = before[broken];
  const culprit = prefix.firstDrift === undefined ? undefined : before[prefix.firstDrift];

  const divergence =
    wasToken === undefined
      ? 'the second render has a token there and the first has none'
      : nowToken === undefined
        ? `the first render has ${JSON.stringify(wasToken.text)} there and the second ends`
        : `${JSON.stringify(wasToken.text)} became ${JSON.stringify(nowToken.text)}`;

  return (
    `Segment ${JSON.stringify(segment?.id ?? String(broken))} (index ${broken}) is byte-identical ` +
    `in both renders, yet the token-stable prefix ends at token ${prefix.stableTokens}, before ` +
    `the segment does: ${divergence}. ` +
    (culprit === undefined
      ? 'Nothing in the segment list differs, so the boundary moved for another reason. '
      : `The earliest text that differs is in segment ${JSON.stringify(culprit.id)}, and the ` +
        'tokenizer merges across the boundary between them, so the last token of the unchanged ' +
        'segment is not the token it was. Declaring that segment volatile does not help — the ' +
        'damage is on the other side of the seam. ') +
    `End the cached region on a character the tokenizer will not merge across — a newline or a ` +
    `delimiter — or move the varying text further from the boundary. ` +
    `${plural(prefix.tokensRecomputed, 'token')} ` +
    `${agree(prefix.tokensRecomputed, 'is', 'are')} recomputed as it stands.`
  );
}

/**
 * Cacheable content sitting behind a volatile segment.
 *
 * A warning, not a failure. The prompt is correct; it just pays for
 * unchanging tokens on every call because something that varies was placed
 * in front of them. Worth a number, because "put the timestamp last" is
 * easy to wave away and "putting the timestamp last caches 412 more
 * tokens" is not.
 */
function strandedProblem(
  before: readonly Segment[],
  after: readonly Segment[],
  tokens: readonly Token[],
): Problem | undefined {
  const volatileAt = before.findIndex((segment) => segment.volatile === true);
  if (volatileAt === -1 || volatileAt === before.length - 1) return undefined;

  // Only the unchanging run immediately behind it is stranded. A segment
  // further back that varies of its own accord would not be cached
  // wherever the volatile one sits, and counting it would promise the
  // caller tokens that reordering cannot recover.
  const run: Segment[] = [];
  for (let index = volatileAt + 1; index < before.length; index++) {
    const left = before[index];
    const right = after[index];
    if (left === undefined || right === undefined) break;
    if (left.text !== right.text) break;
    run.push(left);
  }
  if (run.length === 0) return undefined;

  const ends = segmentEnds(before);
  const from = ends[volatileAt] ?? 0;
  const to = ends[volatileAt + run.length] ?? from;
  const strandedTokens = tokensWithin(tokens, from, to);
  if (strandedTokens === 0) return undefined;

  const volatileSegment = before[volatileAt];
  const names = run.map((segment) => JSON.stringify(segment.id)).join(', ');
  return {
    kind: 'strandedPrefix',
    severity: 'warning',
    segment: volatileSegment?.id ?? String(volatileAt),
    index: volatileAt,
    strandedTokens,
    message:
      `Segment ${JSON.stringify(volatileSegment?.id ?? String(volatileAt))} is declared volatile ` +
      `but is not last, and ${plural(strandedTokens, 'token')} of content that is identical in ` +
      `both renders ${agree(strandedTokens, 'sits', 'sit')} behind it, in ` +
      `${agree(run.length, 'segment', 'segments')} ${names}. ` +
      'A KV cache is a prefix, so those tokens are recomputed on every call for no reason. ' +
      'Moving the volatile ' +
      'segment to the end of the prompt would keep them cached.',
  };
}

/**
 * A hint about what the varying value looks like.
 *
 * Both renders have to match the same shape, so a segment that merely
 * happens to contain a date is not described as a timestamp. This never
 * decides anything — the verdict is that the text differs, which is
 * already known — it only saves the reader a look at the diff.
 */
function sharedShape(before: string, after: string): string | undefined {
  const shapes: ReadonlyArray<{ pattern: RegExp; name: string }> = [
    { pattern: /\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/, name: 'a timestamp' },
    {
      pattern: /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i,
      name: 'a UUID',
    },
    { pattern: /\b[0-9a-f]{16,}\b/i, name: 'a hexadecimal identifier' },
    { pattern: /\d{10,}/, name: 'an epoch time or a counter' },
  ];
  for (const shape of shapes) {
    if (shape.pattern.test(before) && shape.pattern.test(after)) return shape.name;
  }
  return undefined;
}

function plural(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? '' : 's'}`;
}

/**
 * Subject-verb agreement for the counts quoted in messages.
 *
 * "1 token are recomputed" is the tell that a message was assembled rather
 * than written, and a reader who starts skimming the prose skims past the
 * number in the middle of it. These messages are the entire output of the
 * gate, so they have to read as sentences.
 */
function agree(count: number, singular: string, plural: string): string {
  return count === 1 ? singular : plural;
}

function excerpt(text: string, limit = 48): string {
  const flat = text.replace(/\s+/g, ' ').trim();
  return flat.length <= limit ? flat : `${flat.slice(0, limit)}…`;
}
