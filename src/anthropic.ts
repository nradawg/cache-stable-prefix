/**
 * Adapter: an Anthropic Messages API request body, as a segment list.
 *
 * The rest of this module takes hand-built `Segment[]`. What an agent
 * setup actually holds is the request it is about to send: `tools`,
 * `system`, `messages`, with `cache_control` markers on some blocks. This
 * turns that object into segments so two real requests can be handed to
 * `checkCacheStability` without rewriting them.
 *
 * ASSUMPTIONS, stated because this module cannot verify them:
 *
 * - Order. Segments are emitted as tools, then system, then messages.
 *   That is the order the provider is understood to build the cached
 *   prefix in. Pass `order` if yours differs.
 * - Text. The provider's real chat template is not public, so the text of
 *   a segment is an approximation: a text block is its text, anything
 *   else is `JSON.stringify` of the block in the key order it was given
 *   (key order is kept on purpose: an unsorted map is a real way to lose
 *   a cache, and sorting here would hide it). Each segment ends with a
 *   newline, on the assumption that the provider separates blocks with
 *   something a tokenizer does not merge across. Set `separator: ''` to
 *   drop it. Results say where two requests diverge, not what the
 *   provider will bill.
 * - No cache rules. Minimum cacheable lengths, lifetimes and prices are
 *   not modelled at all.
 *
 * Volatility is taken from the request itself: everything up to and
 * including the last block carrying `cache_control` is what the caller
 * asked to have cached, so everything after it is declared volatile.
 */

import { PrefixError } from './tokens.js';
import type { Segment } from './prefix.js';

/** The parts of a Messages request this adapter reads. Extra fields are ignored. */
export interface AnthropicRequestLike {
  tools?: readonly unknown[] | null;
  system?: string | readonly unknown[] | null;
  messages?: readonly AnthropicMessageLike[] | null;
}

export interface AnthropicMessageLike {
  role: string;
  content: string | readonly unknown[];
}

export type AnthropicSection = 'tools' | 'system' | 'messages';

export interface AnthropicAdapterOptions {
  /** Order the sections are rendered in. Default: tools, system, messages (an assumption). */
  order?: readonly AnthropicSection[];
  /** Appended to every segment's text. Default `'\n'` (an assumption). */
  separator?: string;
  /**
   * What to declare when no block carries `cache_control`.
   * `'volatile'` (default): nothing was asked to be cached, so nothing is declared cacheable.
   * `'stable'`: declare the whole request cacheable, for providers or modes that cache without markers.
   */
  whenNoBreakpoint?: 'volatile' | 'stable';
}

export interface AnthropicSegments {
  segments: Segment[];
  /** Ids of the segments that carry `cache_control`, in render order. */
  breakpoints: string[];
}

const DEFAULT_ORDER: readonly AnthropicSection[] = ['tools', 'system', 'messages'];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function bad(message: string): PrefixError {
  return new PrefixError(message, 'badArgs');
}

/** Turn a Messages request body into segments, with the breakpoints it declared. */
export function anthropicRequestToSegments(
  request: AnthropicRequestLike,
  options: AnthropicAdapterOptions = {},
): AnthropicSegments {
  if (!isRecord(request as unknown)) throw bad('The request has to be an object with tools, system and/or messages.');
  const order = options.order ?? DEFAULT_ORDER;
  const separator = options.separator ?? '\n';
  const segments: Segment[] = [];
  const breakpoints: string[] = [];

  const push = (id: string, text: string, marked: boolean): void => {
    segments.push({ id, text: text + separator });
    if (marked) breakpoints.push(id);
  };

  const pushBlock = (id: string, block: unknown): void => {
    if (typeof block === 'string') return push(id, block, false);
    if (!isRecord(block)) throw bad(`${id} is neither a string nor a content block object.`);
    const { cache_control: cacheControl, ...rest } = block;
    const marked = cacheControl !== undefined && cacheControl !== null;
    const onlyText = rest.type === 'text' && typeof rest.text === 'string' && Object.keys(rest).length === 2;
    push(id, onlyText ? (rest.text as string) : JSON.stringify(rest), marked);
  };

  for (const section of order) {
    if (section === 'tools') {
      ((request.tools ?? []) as readonly unknown[]).forEach((tool, i) => pushBlock(`tools[${i}]`, tool));
    } else if (section === 'system') {
      const system = request.system;
      if (typeof system === 'string') push('system', system, false);
      else if (Array.isArray(system)) system.forEach((block, i) => pushBlock(`system[${i}]`, block));
      else if (system !== undefined && system !== null) throw bad('system has to be a string or an array of blocks.');
    } else if (section === 'messages') {
      ((request.messages ?? []) as readonly unknown[]).forEach((message, i) => {
        if (!isRecord(message) || typeof message.role !== 'string') {
          throw bad(`messages[${i}] has no role.`);
        }
        push(`messages[${i}].role`, message.role, false);
        const content = message.content as unknown;
        if (typeof content === 'string') push(`messages[${i}].content`, content, false);
        else if (Array.isArray(content)) {
          content.forEach((block, j) => pushBlock(`messages[${i}].content[${j}]`, block));
        } else throw bad(`messages[${i}].content has to be a string or an array of blocks.`);
      });
    } else {
      throw bad(`Unknown section "${String(section)}" in order.`);
    }
  }

  const last = breakpoints[breakpoints.length - 1];
  const lastIndex = last === undefined ? -1 : segments.findIndex((segment) => segment.id === last);
  if (last !== undefined || (options.whenNoBreakpoint ?? 'volatile') === 'volatile') {
    for (let i = lastIndex + 1; i < segments.length; i++) segments[i]!.volatile = true;
  }
  return { segments, breakpoints };
}
