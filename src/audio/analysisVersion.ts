import type { TrackAnalysis } from '../types/music';

/**
 * Version unique du schéma d'analyse MIR. À incrémenter quand le Worker
 * produit des champs nouveaux/incompatibles : déclenche la réanalyse au boot.
 */
export const ANALYSIS_VERSION = 10;

export function needsReanalysis(analysis: TrackAnalysis | undefined): boolean {
  return (analysis?.analysisVersion ?? 0) < ANALYSIS_VERSION;
}
