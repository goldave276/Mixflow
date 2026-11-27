/**
 * Résolution pure des raccourcis clavier globaux du lecteur MixFlow.
 * Sans dépendance DOM pour rester 100 % testable en Node.
 */

export type KeyboardAction =
  | { readonly type: 'togglePlay' }
  | { readonly type: 'stop' }
  | { readonly type: 'prev' }
  | { readonly type: 'next' }
  | { readonly type: 'seekDelta'; readonly deltaSec: number }
  | { readonly type: 'volumeDelta'; readonly delta: number }
  | { readonly type: 'toggleMute' };

export interface KeyEventLike {
  readonly key: string;
  readonly code?: string;
  readonly ctrlKey?: boolean;
  readonly metaKey?: boolean;
  readonly altKey?: boolean;
  readonly shiftKey?: boolean;
  readonly repeat?: boolean;
  readonly targetTagName?: string | null;
  readonly targetIsEditable?: boolean;
}

const IGNORED_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT']);

export function shouldIgnoreKeyboardTarget(event: KeyEventLike): boolean {
  if (event.targetIsEditable) return true;
  const tag = event.targetTagName?.toUpperCase() ?? '';
  if (IGNORED_TAGS.has(tag)) return true;
  // Sur un bouton/lien focalisé, Espace/Entrée doivent conserver leur comportement natif.
  if ((tag === 'BUTTON' || tag === 'A') && (event.key === ' ' || event.code === 'Space')) {
    return true;
  }
  return false;
}

export function resolveKeyboardShortcut(event: KeyEventLike): KeyboardAction | null {
  if (event.ctrlKey || event.metaKey || event.altKey) return null;
  if (shouldIgnoreKeyboardTarget(event)) return null;

  const key = event.key;
  const lower = key.toLowerCase();

  if (key === ' ' || event.code === 'Space') {
    if (event.repeat) return null;
    return { type: 'togglePlay' };
  }
  if (lower === 's') {
    if (event.repeat) return null;
    return { type: 'stop' };
  }
  if (lower === 'm') {
    if (event.repeat) return null;
    return { type: 'toggleMute' };
  }
  if (key === 'ArrowLeft') {
    if (event.shiftKey) return event.repeat ? null : { type: 'prev' };
    return { type: 'seekDelta', deltaSec: -5 };
  }
  if (key === 'ArrowRight') {
    if (event.shiftKey) return event.repeat ? null : { type: 'next' };
    return { type: 'seekDelta', deltaSec: 5 };
  }
  if (key === 'ArrowUp') {
    return { type: 'volumeDelta', delta: 0.05 };
  }
  if (key === 'ArrowDown') {
    return { type: 'volumeDelta', delta: -0.05 };
  }

  return null;
}

/**
 * Calcule le prochain volume lors d'un basculement muet/rétabli.
 * Conserve le dernier volume non nul pour restaurer exactement le niveau précédent.
 */
export function computeMuteToggle(
  currentVolume: number,
  lastNonZeroVolume: number
): { readonly nextVolume: number; readonly nextLastNonZero: number } {
  const safeFallback =
    Number.isFinite(lastNonZeroVolume) && lastNonZeroVolume > 0.01
      ? Math.min(1, lastNonZeroVolume)
      : 0.85;

  if (currentVolume > 0.001) {
    return {
      nextVolume: 0,
      nextLastNonZero: Math.min(1, currentVolume),
    };
  }
  return {
    nextVolume: safeFallback,
    nextLastNonZero: safeFallback,
  };
}
