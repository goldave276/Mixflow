import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const backendRoot = path.join(repoRoot, 'backend');

function parseCliArgs(argv) {
  let port = process.env.PORT || '18080';
  let frontendOrigin = process.env.FRONTEND_ORIGIN || '';
  let devMode = false;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if ((arg === '--port' || arg === '-p') && argv[i + 1]) {
      port = argv[i + 1];
      i += 1;
    } else if (arg.startsWith('--port=')) {
      port = arg.slice('--port='.length);
    } else if (arg === '--origin' && argv[i + 1]) {
      frontendOrigin = argv[i + 1];
      i += 1;
    } else if (arg.startsWith('--origin=')) {
      frontendOrigin = arg.slice('--origin='.length);
    } else if (arg === '--dev') {
      devMode = true;
    }
  }
  return { port, frontendOrigin, devMode };
}

function commandExists(cmd, args = ['--version']) {
  const res = spawnSync(cmd, args, { stdio: 'ignore' });
  return !res.error && res.status === 0;
}

function resolvePythonExecutable() {
  const candidates =
    process.platform === 'win32'
      ? [
          path.join(backendRoot, '.venv', 'Scripts', 'python.exe'),
          path.join(backendRoot, 'venv', 'Scripts', 'python.exe'),
          'python',
          'py',
        ]
      : [
          path.join(backendRoot, '.venv', 'bin', 'python'),
          path.join(backendRoot, 'venv', 'bin', 'python'),
          'python3',
          'python',
        ];

  for (const candidate of candidates) {
    if (path.isAbsolute(candidate) && !fs.existsSync(candidate)) {
      continue;
    }
    const probe = spawnSync(candidate, ['-c', 'import uvicorn, fastapi'], {
      stdio: 'ignore',
    });
    if (!probe.error && probe.status === 0) {
      return candidate;
    }
  }

  const installHint =
    process.platform === 'win32'
      ? 'cd backend && python -m venv .venv && .venv\\Scripts\\python.exe -m pip install -r requirements.txt'
      : 'cd backend && python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt';
  throw new Error(
    `Environnement Python MixFlow (fastapi + uvicorn) introuvable.\nInitialise-le avec :\n  ${installHint}`
  );
}

function main() {
  const { port, frontendOrigin, devMode } = parseCliArgs(process.argv.slice(2));
  const pythonExe = resolvePythonExecutable();

  if (!commandExists('ffmpeg', ['-version'])) {
    throw new Error(
      'FFmpeg est requis dans le PATH pour analyser les pistes et générer les previews audio.'
    );
  }

  const defaultOrigins = [
    'http://localhost:5173',
    'http://127.0.0.1:5173',
    'http://localhost:4173',
    'http://127.0.0.1:4173',
  ];
  const existingOrigins = (process.env.MIXFLOW_ALLOWED_ORIGINS || '')
    .split(',')
    .map((o) => o.trim())
    .filter(Boolean);
  const mergedOrigins = new Set([...defaultOrigins, ...existingOrigins]);
  if (frontendOrigin) {
    mergedOrigins.add(frontendOrigin.trim());
  }

  const childEnv = {
    ...process.env,
    OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || '4',
    MKL_NUM_THREADS: process.env.MKL_NUM_THREADS || '4',
    OPENBLAS_NUM_THREADS: process.env.OPENBLAS_NUM_THREADS || '4',
    NUMEXPR_MAX_THREADS: process.env.NUMEXPR_MAX_THREADS || '4',
    MIXFLOW_ENABLE_CLAP: process.env.MIXFLOW_ENABLE_CLAP || '0',
    MIXFLOW_ALLOWED_ORIGINS: [...mergedOrigins].join(','),
  };

  console.log('');
  console.log('MixFlow local engine');
  console.log(`OS      : ${process.platform} (${process.arch})`);
  console.log(`Python  : ${pythonExe}`);
  console.log(`API     : http://127.0.0.1:${port}`);
  console.log(`Health  : http://127.0.0.1:${port}/health`);
  console.log(`Reload  : ${devMode ? 'activé (--dev)' : 'désactivé'}`);
  console.log('Arrêt   : Ctrl+C');
  console.log('');

  const uvicornArgs = [
    '-m',
    'uvicorn',
    'app.main:app',
    '--app-dir',
    'backend',
    '--host',
    '127.0.0.1',
    '--port',
    String(port),
    '--workers',
    '1',
  ];
  if (devMode) {
    uvicornArgs.push('--reload', '--reload-dir', 'backend/app');
  }

  const child = spawn(
    pythonExe,
    uvicornArgs,
    {
      cwd: repoRoot,
      env: childEnv,
      stdio: 'inherit',
    }
  );

  const forwardSignal = (sig) => {
    if (!child.killed) {
      child.kill(sig);
    }
  };
  process.on('SIGINT', () => forwardSignal('SIGINT'));
  process.on('SIGTERM', () => forwardSignal('SIGTERM'));

  child.on('exit', (code) => {
    process.exit(code ?? 0);
  });
}

try {
  main();
} catch (err) {
  console.error(`\n[MixFlow Engine] ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
}
