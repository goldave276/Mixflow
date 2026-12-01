export const BACKEND_SAFETY_GOOD_THRESHOLD = 0.3;

export function shouldApplyBackendSafetyGuard(params: {
  readonly ready: boolean;
  readonly goodProbability: number | null;
  readonly forceSafe: boolean;
  readonly lockedStrategy: boolean;
}): boolean {
  if (
    !params.ready ||
    params.goodProbability === null ||
    params.forceSafe ||
    params.lockedStrategy
  ) {
    return false;
  }
  return params.goodProbability < BACKEND_SAFETY_GOOD_THRESHOLD;
}
