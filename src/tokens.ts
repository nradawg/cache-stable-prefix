/**
 * The tokenizer contract, and why "the bytes did not change" answers the
 * wrong question.
 *
 * A KV cache is keyed on TOKENS, at token positions. A prompt ends
 * `…as of 20`, the model caches five tokens, and the next render appends
 * `26` to make `…as of 2026`. Every byte before the seam is untouched, so
 * a string comparison reports the prefix unchanged and the cache reusable.
 * The tokenizer disagrees: `20` was one token and `2026` is a different
 * one, so position four now holds a token the model never saw, and every
 * key and value cached from position four onward describes text that is
 * no longer there. The provider does not splice them together — it
 * recomputes from the last position that genuinely matches.
 *
 * That is why the comparison in this library is over the token sequence of
 * the CONCATENATION, never over the segment strings. Segment strings are
 * wrong in both directions: they call a re-tokenised seam stable, and they
 * call a prompt unstable when two segments merely split the same bytes at
 * a different place.
 *
 * Ids alone are not enough to act on. A tokenizer that returns
 * `[4913, 220, 1073]` can tell you that something moved, but "somewhere in
 * these forty segments" is not a build failure anybody can fix. So a token
 * here carries the characters it covers, and the pieces must reassemble
 * into the input exactly. A tokenizer that cannot say which characters a
 * token spans cannot say where the cache breaks, and this module refuses
 * to guess at it.
 */

import { createHash } from 'node:crypto';

export class PrefixError extends Error {
  constructor(
    message: string,
    readonly code: 'badArgs' | 'badTokenizer' | 'shapeMismatch' | 'unstablePrefix',
  ) {
    super(message);
    this.name = 'PrefixError';
  }
}

export interface Token {
  /** Two tokens are the same token when their ids match. */
  id: number;
  /**
   * The exact characters this token covers. Concatenated in order, the
   * texts of a tokenization must reproduce its input. A token that covers
   * no characters — a beginning-of-sequence marker, say — is allowed.
   */
  text: string;
}

/** Turns a complete rendered prompt into the tokens the model will see. */
export type Tokenizer = (text: string) => readonly Token[];

/**
 * A tokenizer that cannot quietly invent a stable prefix.
 *
 * Each check here corresponds to a way the answer goes wrong rather than
 * absent. A NaN id makes every `===` false, so the stable prefix collapses
 * to zero and the caller re-uploads a context that was fine. Pieces that
 * do not reassemble into the input mean the character offsets are fiction,
 * and the offsets are how a broken token is traced back to the segment
 * that owns it — so a tokenizer that drops whitespace would have this
 * module naming the wrong segment in a build failure, confidently.
 */
export function guardTokenizer(tokenize: Tokenizer): Tokenizer {
  if (typeof tokenize !== 'function') {
    throw new PrefixError(
      'A tokenizer is required: pass the same tokenizer the model uses, as a function from a ' +
        'string to an array of {id, text}. Cache stability cannot be established without one.',
      'badArgs',
    );
  }
  return (text: string): readonly Token[] => {
    const returned: unknown = tokenize(text);
    if (!Array.isArray(returned)) {
      throw new PrefixError(
        `The tokenizer returned ${describe(returned)} for a ${text.length}-character string; it ` +
          'has to return an array of {id, text} tokens.',
        'badTokenizer',
      );
    }
    const raw: readonly unknown[] = returned;
    const tokens: Token[] = [];
    let at = 0;
    for (let index = 0; index < raw.length; index++) {
      const token = raw[index];
      if (typeof token !== 'object' || token === null) {
        throw new PrefixError(
          `The tokenizer returned ${describe(token)} at index ${index}; every token has to be an ` +
            'object with a numeric id and the text it covers.',
          'badTokenizer',
        );
      }
      const { id, text: piece } = token as { id?: unknown; text?: unknown };
      if (typeof id !== 'number' || !Number.isSafeInteger(id) || id < 0) {
        throw new PrefixError(
          `The tokenizer returned id ${String(id)} at index ${index}; a token id has to be a ` +
            'non-negative safe integer, or two different tokens can compare equal and a broken ' +
            'prefix passes as stable.',
          'badTokenizer',
        );
      }
      if (typeof piece !== 'string') {
        throw new PrefixError(
          `The tokenizer returned ${describe(piece)} as the text of token ${index}; a token has ` +
            'to carry the characters it covers so the break can be traced to a segment.',
          'badTokenizer',
        );
      }
      // Checked incrementally rather than by joining at the end, because
      // the offset of the FIRST divergence is the useful half of the
      // message — "your tokenizer drops the newline at character 118" is
      // actionable and "the pieces do not add up" is not.
      if (!text.startsWith(piece, at)) {
        throw new PrefixError(
          `The tokenizer's pieces do not reassemble into its input: token ${index} claims ` +
            `${JSON.stringify(clip(piece))} at character ${at}, where the input has ` +
            `${JSON.stringify(clip(text.slice(at, at + Math.max(piece.length, 8))))}. Character ` +
            'offsets are how a moved token is attributed to a segment, so a lossy tokenizer ' +
            'would have this module name the wrong segment.',
          'badTokenizer',
        );
      }
      at += piece.length;
      tokens.push({ id, text: piece });
    }
    if (at !== text.length) {
      throw new PrefixError(
        `The tokenizer covered ${at} of ${text.length} characters; the tail ` +
          `${JSON.stringify(clip(text.slice(at)))} belongs to no token, so any prefix measured ` +
          'against it would be short by the length of that tail.',
        'badTokenizer',
      );
    }
    // The copy is not politeness. The caller's array is theirs to mutate,
    // and a tokenizer that hands back a reused scratch buffer would have
    // the second render's tokens overwrite the first render's while the
    // two are being compared — every position equal, every prompt stable.
    return tokens;
  };
}

/**
 * A small tokenizer that merges digit runs, for tests and for showing the
 * seam.
 *
 * Runs of letters and runs of digits each become one token; whitespace
 * runs and any other character become one token apiece. That is enough to
 * reproduce the property that matters: `20` and `2026` are different
 * tokens, so appending `26` to a cached `20` changes a token the model
 * already committed to. Real BPE merges over a much wider alphabet, but it
 * fails in exactly this shape.
 */
export function wordishTokenizer(text: string): Token[] {
  const pieces = text.match(/[A-Za-z]+|\d+|\s+|[^\sA-Za-z\d]/g) ?? [];
  return pieces.map((piece) => ({ id: pieceId(piece), text: piece }));
}

/**
 * The id of a piece, as a pure function of the piece.
 *
 * The obvious alternative — a lookup table filled in order of first
 * appearance — gives the same piece different ids in different renders,
 * which is indistinguishable from the drift this module exists to catch.
 * Hashing keeps the id determined by the text and nothing else. Six bytes
 * stays inside the safe-integer range.
 */
function pieceId(piece: string): number {
  return createHash('sha256').update(piece, 'utf8').digest().readUIntBE(0, 6);
}

function describe(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  return typeof value === 'string' ? JSON.stringify(clip(value)) : String(value);
}

function clip(text: string, limit = 32): string {
  return text.length <= limit ? text : `${text.slice(0, limit)}…`;
}
