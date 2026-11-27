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
    id: 'club_eq',
    label: 'Club DJ (défaut)',
    desc: 'Beatmatch + Bass-Swap 12s',
  },
  {
    id: 'automix',
    label: 'AutoMix IA',
    desc: 'Adapte selon l’écart BPM',
  },
  {
    id: 'filter_sweep',
    label: 'Filter Sweep',
    desc: 'Balayage passe-haut progressif',
  },
  {
    id: 'smooth_fade',
    label: 'Smooth Fade',
    desc: 'Crossfade doux type Apple',
  },
];

export function BotSettingsPanel({ config, onChange }: BotSettingsPanelProps) {
  return (
    <section className="card" aria-label="Réglages du Bot DJ">
      <div className="card-header">
        <h2 className="card-title">Bot DJ AutoMix</h2>
        <button
          type="button"
          className={`btn btn-sm ${config.enabled ? 'btn-spotify' : 'btn-secondary'}`}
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
      </div>
    </section>
  );
}
