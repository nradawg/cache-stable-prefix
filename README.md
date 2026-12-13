# cache-stable-prefix

Keep the KV-cache prefix of a prompt token-stable, and fail the build when a volatile field poisons it.

```ts
import { assertCacheStability, checkCacheStability } from 'cache-stable-prefix';

const render = (year: string) => [
  { id: 'system', text: 'You are a support agent.\n' },
  { id: 'policy', text: 'Refund policy last updated 20' },
  { id: 'year',   text: year, volatile: true },
];

// Render the same logical prompt twice. Anything that differs is volatile
// by observation, whatever it looks like.
assertCacheStability(render('25'), render('26'), { tokenize });
// PrefixError: The cacheable prefix is not token-stable across two renders
// of this prompt. Of 2 segments expected to stay cached, 1 did, and 1 of 20
// tokens have to be recomputed. 1 problem:
//   1. Segment "policy" (index 1) is byte-identical in both renders, yet the
//      token-stable prefix ends at token 19, before the segment does:
//      "2025" became "2026"…
```

`policy` is the segment that broke, and nobody edited it. `year` is already declared volatile, and that did not save it.

`checkCacheStability` returns the same finding as a report instead of throwing.

## The comparison everybody writes is on strings, and strings are the wrong unit

A KV cache is a prefix match over **tokens**, at token positions. The obvious way to protect it is to hold the leading segments of the prompt constant and compare their text between renders. That comparison is wrong in both directions, and the two failures look nothing alike.

**It says stable when it is not.** A prompt ends `As of 20`. The next render appends `26`:

```
render 1:  "As of 20"          → ["As", " ", "of", " ", "20"]
render 2:  "As of 20" + "26"   → ["As", " ", "of", " ", "2026"]
                                                       ^^^^^^
```

Every byte before the seam is untouched. `segmentA.text === segmentB.text` is `true`, so the string comparison reports one segment cached and the build passes. The tokenizer disagrees: `20` was one token and `2026` is a different one, so position four now holds a token the model never saw, and every key and value cached from position four onward describes text that is no longer in the prompt. The provider does not splice them together. It recomputes from the last position that genuinely matches, and nothing tells the caller. The segment that broke is the one holding `As of 20`, which nobody edited.

**It says unstable when it is fine.** Two renders that split the same bytes across segment boundaries differently, `["ab", "c"]` against `["a", "bc"]`, share no leading segment at all, yet they tokenize identically and the whole prompt is still cached. A gate built on the string answer rebuilds a prefix that was never broken.

So the comparison here is over the token sequence of the **concatenation**, never over the segment strings. The authoritative answer is a token count; everything reported at segment granularity is derived from where those tokens fall in characters, and a segment counts as cached only when the stable run covers all of it in **both** renders.

On the headline case the two answers are:

| | segments cached | tokens cached |
|---|---|---|
| string comparison | 1 of 2 | claims all 5 |
| this module | 0 of 2 | 4 of 5 |

The string answer is not hidden. `naiveStableSegments` is exported as a function, and every analysis carries the same number as a field beside `stableSegments`, so the disagreement is something you can assert on rather than a claim in a README.

## Volatility is observed, not guessed

The obvious gate greps the prompt for things that look like timestamps. That misses the request id formatted as a plain integer, misses the map that is not sorted, misses the locale-dependent number, and fires on a date that is part of the fixed instructions.

This takes two renders of the same logical prompt instead. Anything that differs is volatile by definition. Two things then fail the build:

1. **`undeclaredDrift`**: a segment inside the cacheable prefix whose text differs and was not declared volatile.
2. **`seamBreak`**: a segment inside the cacheable prefix whose text is *identical*, and whose tokens moved anyway because a change after it re-tokenized the seam.

The second is the one nobody expects, and it is the reason declaring the varying field `volatile` does not always help. In the sample above `year` is already declared volatile, and the damage is on the other side of the seam, in `policy`. The fix is to end the cached region on a character the tokenizer will not merge across, which is why a `policy` ending `'…updated 20\n'` passes where one ending `'…updated 20'` fails. The error message says so, names both segments, and quotes the token that changed:

```
Segment "policy" (index 1) is byte-identical in both renders, yet the
token-stable prefix ends at token 19, before the segment does: "2025"
became "2026". The earliest text that differs is in segment "year", and
the tokenizer merges across the boundary between them, so the last token
of the unchanged segment is not the token it was.
```

A third finding, **`strandedPrefix`**, is a warning rather than an error: a volatile segment that is not last leaves unchanging content behind it that a KV cache can never reach. The prompt is correct, it just pays for those tokens on every call. The warning carries the count, because "put the timestamp last" is easy to wave away and "putting the timestamp last caches 412 more tokens" is not.

## The tokenizer is injected, and it has to say where each token sits

There is no built-in tokenizer for real models, and `tokenize` has no default. Pass the same tokenizer the model uses. A token is `{ id, text }`, and the `text` is required: a tokenizer that returns only ids can tell you *that* something moved, but "somewhere in these forty segments" is not a build failure anybody can act on. Character offsets are how a moved token is attributed to a segment.

`guardTokenizer` wraps whatever you pass and refuses the ways the answer comes back wrong rather than absent:

- A `NaN` id makes every `===` false, so the stable prefix collapses to zero and the caller re-uploads a context that was fine.
- Pieces that do not reassemble into the input mean the offsets are fiction. A tokenizer that silently drops whitespace would have this module name the wrong segment in a build failure, confidently.
- One id shared by two different pieces makes a changed prompt compare equal to a cached one, which is the exact failure the module exists to catch.
- A returned array is copied. A tokenizer that hands back a reused scratch buffer would have the second render's tokens overwrite the first render's while the two are being compared, and every prompt would look perfectly stable.

Byte-identical renders that tokenize differently stop the analysis rather than being reported on, since a tokenizer that is not a pure function of its input makes every number downstream noise dressed as a measurement.

`wordishTokenizer` is exported for tests and for reproducing the seam. It merges runs of digits and runs of letters, which is enough to give `20` and `2026` different ids. Real BPE merges over a much wider alphabet and fails in exactly this shape.

## Refusing rather than guessing

Two renders with different segment lists are refused, not compared. Different lengths, ids that do not line up, or a `volatile` declaration that differs between the two all throw `shapeMismatch`. A prompt whose segments moved is a different prompt, so every id in a build failure would be guesswork, and a caller who reordered their prompt would be told they have a volatile field instead.

Duplicate segment ids, empty ids, and a segment with no `text` are refused too, all before the tokenizer is touched: a malformed list should come back as "segment 3 has no text", not as whatever a caller's tokenizer does when handed the string `"undefined"`.

## Feeding it a real Anthropic Messages request

`anthropicRequestToSegments` turns a request body (`tools`, `system`, `messages`, with `cache_control` markers) into segments, so two real requests can be compared without rewriting them by hand:

```ts
import { anthropicRequestToSegments, assertCacheStability } from 'cache-stable-prefix';

const a = anthropicRequestToSegments(requestOne).segments;
const b = anthropicRequestToSegments(requestTwo).segments;
assertCacheStability(a, b, { tokenize });
// a failure names the block: "tools[0]", "system[1]", "messages[2].content[0]"
```

Everything up to and including the last block carrying `cache_control` is declared cacheable; everything after it is declared volatile. With no marker nothing is declared cacheable, unless you pass `whenNoBreakpoint: 'stable'`.

These are assumptions, not provider facts: sections are rendered tools, system, messages (override with `order`); a non-text block is rendered as `JSON.stringify` in the key order given, so a reordered object shows up as drift; each segment ends in a newline (override with `separator`). The provider's real template is not modelled, nor are minimum cacheable lengths, lifetimes or prices. Both requests need the same number of blocks, as with any two segment lists.

## Known limitations

**The seam is only found between the two renders you supply.** Volatility is observed, so a field that happens to be identical in both renders is invisible to this. Renders taken a millisecond apart will not catch a value that changes daily. Generate the pair with the varying inputs actually varied.

**Only the first divergence is located.** The analysis is a prefix comparison, so it reports where the cache stops and which segment owns that point. If three segments in the prefix drift, `undeclaredDrift` names all three, but the token-level accounting describes the first break only, since nothing after it is cached regardless.

**A real tokenizer is your problem.** `wordishTokenizer` demonstrates the failure, it does not model any provider. Numbers from it are not predictions about what Anthropic or OpenAI will cache. Pass the real tokenizer, and note that providers also apply chat templates and cache at block granularity, so a token-stable prefix here is necessary for a cache hit rather than sufficient for one.

**Token counts assume the tokenizer sees the whole rendered prompt.** Segments are concatenated with no separator inserted, because a separator this module added would be content no segment owns. Any delimiter your template needs belongs inside a segment.

## Test

```bash
npm install
npm test   # 86 tests: the re-tokenized seam, observed drift, stranded prefixes, tokenizer abuse, the Anthropic request adapter
```

## License

MIT
