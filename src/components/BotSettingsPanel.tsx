import type { AutoMixConfig, TransitionStyle } from '../types/music';

interface BotSettingsPanelProps {
  readonly config: AutoMixConfig;
  readonly onChange: (next: AutoMixConfig) => void;
}

const STYLE_OPTIONS: readonly {
  readonly id: TransitionStyle;
  readonly label: string;
  readonly desc: string;
}[] = [
  {
    id: 'cultur_loop',
    label: 'Cultur Beat-Loop (défaut)',
    desc: 'Boucle 1 mesure + Echo-Out + Drop',
  },
  {
    id: 'echo_drop',
    label: 'Echo-Out Drop',
    desc: 'HPF + Echo 1/2 temps + Cut sec',
  },
  {
    id: 'club_eq',
    label: 'Club Bass-Swap',
    desc: 'Superposition + bascule des basses',
  },
  {
    id: 'smooth_fade',
    label: 'AutoMix Doux',
    desc: 'Crossfade S-curve en phase',
  },
];

export function BotSettingsPanel({ config, onChange }: BotSettingsPanelProps) {
  return (
    <section className="card" aria-label="Réglages du Bot DJ">
      <div className="card-header">
        <h2 className="card-title">Bot DJ AutoMix</h2>
        <button
          type="button"
          className={`btn btn-sm ${config.enabled ? 'btn-success' : 'btn-secondary'}`}
          onClick={() => onChange({ ...config, enabled: !config.enabled })}
        >
          {config.enabled ? 'Activé' : 'Désactivé'}
        </button>
      </div>

      <div className="settings-grid">
        <div className="style-pills">
          {STYLE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`style-pill ${config.style === opt.id ? 'selected' : ''}`}
              onClick={() => onChange({ ...config, style: opt.id })}
            >
              <strong>{opt.label}</strong>
              <small>{opt.desc}</small>
            </button>
          ))}
        </div>

        <label className="setting-row">
          <span>Durée transition ({config.transitionDurationSec}s)</span>
          <input
            type="range"
            className="range-input"
            min={6}
            max={16}
            step={1}
            value={config.transitionDurationSec}
            onChange={(e) =>
              onChange({
                ...config,
                transitionDurationSec: Number(e.target.value),
              })
            }
          />
        </label>

        <div className="setting-row">
          <span>Beatmatch Tempo Sync (±8%)</span>
          <button
            type="button"
            className={`btn btn-sm ${
              config.beatmatchEnabled ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() =>
              onChange({ ...config, beatmatchEnabled: !config.beatmatchEnabled })
            }
          >
            {config.beatmatchEnabled ? 'Sync ON' : 'Sync OFF'}
          </button>
        </div>

        <div className="setting-row">
          <span>Sync Phase des Kicks</span>
          <button
            type="button"
            className={`btn btn-sm ${
              config.beatPhaseSync ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() =>
              onChange({ ...config, beatPhaseSync: !config.beatPhaseSync })
            }
          >
            {config.beatPhaseSync ? 'Phase ON' : 'Phase OFF'}
          </button>
        </div>

        <div className="setting-row">
          <span>Beat-Loop 1 mesure (Cultur)</span>
          <button
            type="button"
            className={`btn btn-sm ${
              config.beatLoopEnabled ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() =>
              onChange({ ...config, beatLoopEnabled: !config.beatLoopEnabled })
            }
          >
            {config.beatLoopEnabled ? 'Loop ON' : 'Loop OFF'}
          </button>
        </div>

        <div className="setting-row">
          <span>Couper avant l’outro mort</span>
          <button
            type="button"
            className={`btn btn-sm ${
              config.cutBeforeOutro ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() =>
              onChange({ ...config, cutBeforeOutro: !config.cutBeforeOutro })
            }
          >
            {config.cutBeforeOutro ? 'Coupe active' : 'Fin complète'}
          </button>
        </div>

        <div className="setting-row">
          <span>Entrée directe sur le Drop (skip intro)</span>
          <button
            type="button"
            className={`btn btn-sm ${
              config.skipDeadIntro ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() =>
              onChange({ ...config, skipDeadIntro: !config.skipDeadIntro })
            }
          >
            {config.skipDeadIntro ? 'Drop ON' : 'Intro complète'}
          </button>
        </div>
      </div>
    </section>
  );
}
