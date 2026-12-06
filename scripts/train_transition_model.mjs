import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

/**
 * Entraînement & validation croisée Stage 12 (5-fold Group K-Fold sans fuite)
 * sur les exports JSONL `mixflow.transition-feedback.v1`.
 *
 * Usage :
 *   node scripts/train_transition_model.mjs [chemin_ou_glob ...]
 */

const FEATURE_NAMES = [
  'bias',
  'stratLogOdds',
  'camelotCompat',
  'diffRatio',
  'vocalCol',
  'energyDelta',
  'isSweetDur',
  'unbeatLong',
  'durTooLong',
  'eDirMismatch',
  'camLow',
  'highVocBlend',
  'hasLoop',
];

function expandInputArg(arg) {
  const normalized = arg.replace(/\\/g, '/');
  if (!normalized.includes('*')) {
    if (fs.existsSync(normalized) && fs.statSync(normalized).isDirectory()) {
      return fs
        .readdirSync(normalized)
        .filter((f) => f.endsWith('.jsonl') || f.endsWith('.json'))
        .map((f) => path.join(normalized, f));
    }
    return fs.existsSync(normalized) ? [normalized] : [];
  }
  const dir = path.dirname(normalized);
  const pattern = path.basename(normalized);
  if (!fs.existsSync(dir)) return [];
  const regex = new RegExp(
    '^' + pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*') + '$'
  );
  return fs
    .readdirSync(dir)
    .filter((name) => regex.test(name))
    .map((name) => path.join(dir, name));
}

function loadUniqueRecords(args) {
  const inputs =
    args.length > 0
      ? args
      : [path.join(os.homedir(), 'Downloads', 'mixflow-ai-dataset-*.jsonl')];
  const fileSet = new Set();
  for (const arg of inputs) {
    for (const resolved of expandInputArg(arg)) {
      fileSet.add(path.resolve(resolved));
    }
  }

  const byId = new Map();
  for (const file of [...fileSet].sort()) {
    const content = fs.readFileSync(file, 'utf8');
    for (const line of content.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const parsed = JSON.parse(trimmed);
        if (parsed && parsed.id && parsed.features && parsed.decision) {
          byId.set(parsed.id, parsed);
        }
      } catch {
        // Ignore malformed lines cleanly
      }
    }
  }

  return [...byId.values()].sort((a, b) =>
    String(a.recordedAt || '').localeCompare(String(b.recordedAt || ''))
  );
}

function rocAuc(y, scores) {
  let pos = 0;
  let neg = 0;
  let wins = 0;
  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) pos++;
    else neg++;
  }
  if (pos === 0 || neg === 0) return 0.5;
  for (let i = 0; i < y.length; i++) {
    if (y[i] !== 1) continue;
    for (let j = 0; j < y.length; j++) {
      if (y[j] !== 0) continue;
      if (scores[i] > scores[j]) wins += 1;
      else if (scores[i] === scores[j]) wins += 0.5;
    }
  }
  return wins / (pos * neg);
}

function f1Bad(y, scores, threshold) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (let i = 0; i < y.length; i++) {
    const predBad = scores[i] < threshold;
    const isBad = y[i] === 0;
    if (predBad && isBad) tp++;
    else if (predBad && !isBad) fp++;
    else if (!predBad && isBad) fn++;
  }
  const precision = tp / Math.max(1, tp + fp);
  const recall = tp / Math.max(1, tp + fn);
  return {
    f1: (2 * precision * recall) / Math.max(1e-9, precision + recall),
    precision,
    recall,
    tp,
    fp,
    fn,
  };
}

function fitFoldModel(train) {
  const globalPos = train.filter((r) => r.rating === 'good').length;
  const globalRate = globalPos / Math.max(1, train.length);
  const stratStats = {};
  for (const r of train) {
    const s = r.decision.strategy;
    if (!stratStats[s]) stratStats[s] = { g: 0, n: 0 };
    stratStats[s].n++;
    if (r.rating === 'good') stratStats[s].g++;
  }

  const stratPrior = (strategy) => {
    const st = stratStats[strategy] || { g: 0, n: 0 };
    const p = (st.g + 4 * globalRate) / (st.n + 4);
    return Math.log(p / Math.max(1e-6, 1 - p));
  };

  const featurize = (r) => {
    const f = r.features;
    const d = r.decision;
    const s = d.strategy;
    const isSweetDur = d.durationSec >= 6.0 && d.durationSec <= 12.8 ? 1 : 0;
    const unbeatLong =
      f.diffRatio > 0.06 && d.durationSec > 9.5 && s !== 'instant_cut' ? 1 : 0;
    const durTooLong = d.durationSec > 13.5 ? 1 : 0;
    const eDirMismatch =
      ((s === 'riser_drop' || s === 'stutter_drop' || s === 'energy_lift') &&
        f.energyDelta < 0.1) ||
      ((s === 'energy_drop' || s === 'half_time_drop') && f.energyDelta > 0.05)
        ? 1
        : 0;
    const camLow = f.camelotCompat < 0.5 ? 1 : 0;
    const highVocBlend =
      f.vocalCollisionProb > 0.5 &&
      (s === 'beatmatch_blend' ||
        s === 'filter_sweep' ||
        s === 'reverb_tail' ||
        s === 'sub_swap_sculpt' ||
        s === 'eq_transition')
        ? 1
        : 0;

    return [
      1,
      stratPrior(s),
      f.camelotCompat,
      f.diffRatio,
      f.vocalCollisionProb,
      f.energyDelta,
      isSweetDur,
      unbeatLong,
      durTooLong,
      eDirMismatch,
      camLow,
      highVocBlend,
      d.hasLoop ? 1 : 0,
    ];
  };

  const X = train.map(featurize);
  const y = train.map((r) => (r.rating === 'good' ? 1 : 0));
  const m = X[0].length;
  const n = X.length;
  const w = new Array(m).fill(0);
  const lr = 0.2;
  const lambda = 0.12;

  for (let it = 0; it < 1500; it++) {
    const grad = new Array(m).fill(0);
    for (let i = 0; i < n; i++) {
      let z = 0;
      for (let j = 0; j < m; j++) z += w[j] * X[i][j];
      const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const sw = y[i] === 1 ? 2.5 : 1;
      const err = (p - y[i]) * sw;
      for (let j = 0; j < m; j++) grad[j] += err * X[i][j];
    }
    for (let j = 0; j < m; j++) {
      w[j] -= lr * (grad[j] / n + (j === 0 ? 0 : lambda * w[j]));
    }
  }

  return { w, featurize, stratStats, globalRate, stratPrior };
}

function main() {
  const records = loadUniqueRecords(process.argv.slice(2));
  const goodCount = records.filter((r) => r.rating === 'good').length;
  const badCount = records.filter((r) => r.rating === 'bad').length;
  const distinctStrategies = new Set(records.map((r) => r.decision.strategy));

  console.log(
    `Dataset unique records: ${records.length} (${goodCount} good / ${badCount} bad), strategies: ${distinctStrategies.size}`
  );

  if (records.length < 150 || badCount < 30 || distinctStrategies.size < 3) {
    console.error(
      `Stage 12 gate not met (need >=150 total, >=30 bad, >=3 strategies).`
    );
    process.exit(1);
  }

  const groups = new Map();
  for (const r of records) {
    const f = r.features;
    const key = [
      f.fromBpm.toFixed(1),
      f.toBpm.toFixed(1),
      Math.round(f.fromDurationSec),
      Math.round(f.toDurationSec),
    ].join('|');
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }

  const folds = [[], [], [], [], []];
  [...groups.keys()].forEach((k, idx) => folds[idx % 5].push(...groups.get(k)));

  const oofY = [];
  const oofPred = [];
  const oofHeur = [];
  for (let k = 0; k < 5; k++) {
    const val = folds[k];
    const train = folds.filter((_, i) => i !== k).flat();
    const model = fitFoldModel(train);
    for (const r of val) {
      const x = model.featurize(r);
      let z = 0;
      for (let j = 0; j < x.length; j++) z += model.w[j] * x[j];
      oofY.push(r.rating === 'good' ? 1 : 0);
      oofPred.push(1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z)))));
      oofHeur.push((r.decision.heuristicScore ?? 50) / 100);
    }
  }

  const baseAuc = rocAuc(oofY, oofHeur);
  const modelAuc = rocAuc(oofY, oofPred);
  const baseF1 = f1Bad(oofY, oofHeur, 0.7);
  const modelF1 = f1Bad(oofY, oofPred, 0.45);

  console.log('5-Fold Group K-Fold CV (zero leakage):');
  console.log(
    `  Baseline Heuristic ROC-AUC: ${baseAuc.toFixed(4)} | Model ROC-AUC: ${modelAuc.toFixed(4)} (delta: +${(modelAuc - baseAuc).toFixed(4)})`
  );
  console.log(
    `  Baseline F1-bad (@0.70): ${baseF1.f1.toFixed(4)} | Model F1-bad (@0.45): ${modelF1.f1.toFixed(4)} (delta: +${(modelF1.f1 - baseF1.f1).toFixed(4)})`
  );

  const full = fitFoldModel(records);
  console.log(
    `Global baseline log-odds: ${Math.log(full.globalRate / (1 - full.globalRate)).toFixed(4)}`
  );
  console.log('Weights:');
  FEATURE_NAMES.forEach((name, idx) => {
    console.log(`  ${name.padEnd(15)} ${full.w[idx].toFixed(4)}`);
  });
  console.log('Strategy smoothed log-odds:');
  for (const [strat, st] of Object.entries(full.stratStats).sort(
    (a, b) => b[1].g / b[1].n - a[1].g / a[1].n
  )) {
    console.log(
      `  ${strat.padEnd(20)} ${(st.g + '/' + st.n).padEnd(8)} ${full.stratPrior(strat).toFixed(4)}`
    );
  }
}

main();
