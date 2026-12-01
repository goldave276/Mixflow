import { describe, expect, it } from 'vitest';
import {
  BACKEND_SAFETY_GOOD_THRESHOLD,
  shouldApplyBackendSafetyGuard,
} from '../ai/backendTransitionGuard';

describe('backendTransitionGuard', () => {
  it('demande un plan sûr quand le modèle prêt juge la transition faible', () => {
    expect(BACKEND_SAFETY_GOOD_THRESHOLD).toBe(0.3);
    expect(
      shouldApplyBackendSafetyGuard({
        ready: true,
        goodProbability: 0.29,
        forceSafe: false,
        lockedStrategy: false,
      })
    ).toBe(true);
  });

  it('laisse les bons scores et les choix explicites de l’utilisateur intacts', () => {
    expect(
      shouldApplyBackendSafetyGuard({
        ready: true,
        goodProbability: 0.31,
        forceSafe: false,
        lockedStrategy: false,
      })
    ).toBe(false);
    expect(
      shouldApplyBackendSafetyGuard({
        ready: true,
        goodProbability: 0.1,
        forceSafe: true,
        lockedStrategy: false,
      })
    ).toBe(false);
    expect(
      shouldApplyBackendSafetyGuard({
        ready: true,
        goodProbability: 0.1,
        forceSafe: false,
        lockedStrategy: true,
      })
    ).toBe(false);
  });

  it('ne modifie pas le plan quand le backend est absent ou non entraîné', () => {
    expect(
      shouldApplyBackendSafetyGuard({
        ready: false,
        goodProbability: 0.01,
        forceSafe: false,
        lockedStrategy: false,
      })
    ).toBe(false);
    expect(
      shouldApplyBackendSafetyGuard({
        ready: true,
        goodProbability: null,
        forceSafe: false,
        lockedStrategy: false,
      })
    ).toBe(false);
  });
});
