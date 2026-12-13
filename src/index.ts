/**
 * cache-stable-prefix — the KV-cache prefix, checked in tokens.
 *
 * Prompt caching is a prefix match over TOKENS. The obvious way to keep it
 * is to hold the leading segments of the prompt constant and compare their
 * strings between renders. That comparison is wrong in both directions.
 *
 * IT SAYS STABLE WHEN IT IS NOT. A prompt ends `As of 20`; the next render
 * appends `26`. The earlier segment is byte-identical, so the string
 * comparison reports it cached. The tokenizer merges the seam: `20` was
 * one token and `2026` is another, so the token at that position changed
 * and every cached key and value from there on describes text that is no
 * longer in the prompt. The provider recomputes from the last position
 * that genuinely matches, and nothing tells the caller.
 *
 * IT SAYS UNSTABLE WHEN IT IS FINE. Two renders that split the same bytes
 * across segment boundaries differently — `["ab", "c"]` against
 * `["a", "bc"]` — share no leading segment and tokenise identically.
 *
 * So the comparison here is over the token sequence of the concatenation,
 * and the authoritative answer is a token count. On top of that sits a
 * build gate: render the same logical prompt twice, and anything that
 * differs is volatile by observation rather than by regex. A volatile
 * field inside the cacheable prefix fails the build, named:
 *
 *     assertCacheStability(renderOne, renderTwo, { tokenize });
 *     // PrefixError: Segment "header" (index 1) differs between two
 *     // renders of the same prompt and sits inside the cacheable prefix…
 *
 * The tokenizer is injected, and it has to return the characters each
 * token covers. One that can only say THAT something moved cannot say
 * WHERE, and a build failure that cannot name a segment is a build failure
 * nobody can act on.
 */

export * from './tokens.js';
export * from './prefix.js';
export * from './check.js';
export * from './anthropic.js';
