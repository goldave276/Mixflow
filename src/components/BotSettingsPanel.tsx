import type {
  AutoMixConfig,
  TransitionBars,
  TransitionStyle,
} from '../types/music';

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
    id: 'phrase_16',
    label: '16-Bar Blend (défaut)',
    desc: 'Courbes Vol/Bass-Swap vertical + Echo',
  },
  {
    id: 'bass_swap',
    label: 'Club Bass-Swap',
    desc: 'Crossfade + bascule des basses à 50%',
  },
  {
    id: 'echo_drop',
    label: 'Echo-Out Drop',
    desc: 'HPF tension + Echo 1/2 temps + Cut',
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

        <div className="setting-row">
          <span>Fenêtre de mix (mesures)</span>
          <div className="bars-segmented">
            {([4, 8, 16] as readonly TransitionBars[]).map((bars) => (
              <button
                key={bars}
                type="button"
                className={`bars-btn ${config.transitionBars === bars ? 'selected' : ''}`}
                onClick={() => onChange({ ...config, transitionBars: bars })}
              >
                {bars} bars
              </button>
            ))}
          </div>
        </div>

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
          <span>Glissement Tempo Harmonique</span>
          <button
            type="button"
            className={`btn btn-sm ${
              config.harmonicTempoRamp ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() =>
              onChange({ ...config, harmonicTempoRamp: !config.harmonicTempoRamp })
            }
          >
            {config.harmonicTempoRamp ? 'Ramp ON' : 'Ramp OFF'}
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
