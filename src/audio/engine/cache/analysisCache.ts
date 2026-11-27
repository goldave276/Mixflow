import type { TrackAnalysis } from '../../../types/music';

interface CacheEntry {
  readonly signature: string;
  readonly durationSec: number;
  readonly analysis: TrackAnalysis;
  readonly cachedAt: number;
}

/**
 * Cache mémoire LRU O(1) pour les profils d'analyse MIR (< 1 ms en lecture chaude, objectif < 50 ms).
 */
export class AnalysisMemoryCache {
  private readonly store = new Map<string, CacheEntry>();
  private readonly maxEntries: number;

  constructor(maxEntries = 250) {
    this.maxEntries = Math.max(16, maxEntries);
  }

  public static buildSignature(blob: Blob): string {
    const namePart = 'name' in blob && typeof blob.name === 'string' ? blob.name : 'blob';
    return `${namePart}:${blob.size}:${blob.type || 'audio'}`;
  }

  public get(
    signature: string
  ): { readonly durationSec: number; readonly analysis: TrackAnalysis } | null {
    const entry = this.store.get(signature);
    if (!entry) return null;

    // Rafraîchir la récence LRU
    this.store.delete(signature);
    this.store.set(signature, entry);

    return {
      durationSec: entry.durationSec,
      analysis: entry.analysis,
    };
  }

  public set(
    signature: string,
    value: { readonly durationSec: number; readonly analysis: TrackAnalysis }
  ): void {
    if (this.store.has(signature)) {
      this.store.delete(signature);
    } else if (this.store.size >= this.maxEntries) {
      const oldestKey = this.store.keys().next().value;
      if (oldestKey !== undefined) {
        this.store.delete(oldestKey);
      }
    }

    this.store.set(signature, {
      signature,
      durationSec: value.durationSec,
      analysis: value.analysis,
      cachedAt: Date.now(),
    });
  }

  public clear(): void {
    this.store.clear();
  }

  public get size(): number {
    return this.store.size;
  }
}

export const sharedAnalysisCache = new AnalysisMemoryCache(250);
