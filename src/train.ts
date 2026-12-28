/**
 * Loop de treino: npm run train -- [--epochs 15] [--optimizer adam|sgd] [--lr 0.001]
 *                                  [--batch 64] [--limit N por classe] [--name cats-dogs] [--workers N]
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { parseArgs } from 'node:util';
import { Worker } from 'node:worker_threads';
import { computeNormalization, loadSplit } from './dataset.ts';
import type { Split } from './dataset.ts';
import { createRng } from './layers.ts';
import { DEFAULT_CONFIG, Model, countParams, saveModel } from './model.ts';
import { Adam, SGD } from './optimizers.ts';
import type { Result, Task, WorkerSetup } from './worker.ts';

const { values: args } = parseArgs({
  options: {
    epochs: { type: 'string', default: '15' },
    optimizer: { type: 'string', default: 'adam' },
    lr: { type: 'string' },
    batch: { type: 'string', default: '64' },
    limit: { type: 'string' },
    seed: { type: 'string', default: '42' },
    workers: { type: 'string' },
    name: { type: 'string', default: 'cats-dogs' },
  },
});
if (args.optimizer !== 'adam' && args.optimizer !== 'sgd') throw new Error('--optimizer deve ser adam ou sgd');
function positive(flag: string, value: string): number {
  const n = Number(value);
  if (!(n > 0)) throw new Error(`--${flag} deve ser um número positivo`);
  return n;
}
const epochs = positive('epochs', args.epochs);
const batchSize = positive('batch', args.batch);
const baseLr = positive('lr', args.lr ?? (args.optimizer === 'adam' ? '0.001' : '0.01'));
const limit = args.limit ? positive('limit', args.limit) : Infinity;
const seed = Number(args.seed);
const config = DEFAULT_CONFIG;

const lines: string[] = [];
function log(line: string): void {
  console.log(line);
  lines.push(line);
}

// 1. Dados: cada split vem da sua própria pasta.
console.log('Carregando imagens...');
const data = {
  train: loadSplit('train', config.imageSize, limit),
  validation: loadSplit('validation', config.imageSize, limit),
  test: loadSplit('test', config.imageSize, limit),
};
const norm = computeNormalization(data.train);

// 2. Modelo e otimizador. Os pesos ficam em memória compartilhada com os workers.
const nParams = countParams(config);
const shared = () => new Float32Array(new SharedArrayBuffer(nParams * 4));
const model = new Model(config, shared());
model.init(seed);
const params = model.params as Float32Array;
const optimizer = args.optimizer === 'adam' ? new Adam(nParams) : new SGD(nParams);

// Medido nesta CNN: acima de 8 workers o ganho some.
const nWorkers = Math.min(batchSize, args.workers ? positive('workers', args.workers) : Math.max(1, Math.min(8, availableParallelism() - 1)));
const workers = Array.from({ length: nWorkers }, () => {
  const grads = shared();
  const workerData: WorkerSetup = { config, norm, params, grads, data };
  return { grads, thread: new Worker(new URL('./worker.ts', import.meta.url), { workerData }) };
});

/** Divide os índices entre os workers e soma os resultados. */
async function run(split: Split, indices: number[], training: boolean, taskSeed = 0): Promise<Result> {
  const parts = await Promise.all(workers.map(({ thread }, w) => new Promise<Result>((resolve, reject) => {
    const task: Task = { split, indices: indices.filter((_, i) => i % nWorkers === w), training, seed: taskSeed };
    thread.once('error', reject);
    thread.once('message', (r: Result) => {
      thread.off('error', reject);
      resolve(r);
    });
    thread.postMessage(task);
  })));
  return parts.reduce((a, b) => ({ loss: a.loss + b.loss, confusion: a.confusion.map((n, i) => n + b.confusion[i]) }));
}

function metrics({ loss, confusion }: Result): { loss: number; acc: number } {
  const n = confusion.reduce((a, b) => a + b);
  return { loss: loss / n, acc: (confusion[0] + confusion[3]) / n };
}
const evaluate = (split: Split) => run(split, Array.from({ length: data[split].count }, (_, i) => i), false);
const pct = (v: number) => `${(v * 100).toFixed(2)}%`;

log(`arquitetura: filtros ${config.filters.join('-')}, densa ${config.hidden}, dropout ${config.dropout}, ${nParams} parâmetros`);
log(`dados: train ${data.train.count}, validation ${data.validation.count}, test ${data.test.count}`);
log(`treino: ${args.optimizer}, lr ${baseLr}, batch ${batchSize}, ${epochs} épocas, seed ${seed}, ${nWorkers} workers`);
log('época | train_loss train_acc | val_loss val_acc | lr       | tempo');

// 3. Loop de treino.
const rng = createRng(seed);
const order = Array.from({ length: data.train.count }, (_, i) => i);
const totalSteps = epochs * Math.ceil(order.length / batchSize);
const history: object[] = [];
let step = 0;
let best = { epoch: 0, loss: Infinity, params: params.slice() };

for (let epoch = 1; epoch <= epochs; epoch++) {
  const start = Date.now();
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const total: Result = { loss: 0, confusion: [0, 0, 0, 0] };
  let lr = baseLr;
  for (let s = 0; s < order.length; s += batchSize) {
    const batch = order.slice(s, s + batchSize);
    // forward + backward em paralelo; depois a média dos gradientes e um passo do otimizador
    const r = await run('train', batch, true, Math.floor(rng() * 2 ** 31));
    model.grads.fill(0);
    for (const { grads } of workers) for (let i = 0; i < nParams; i++) model.grads[i] += grads[i] / batch.length;
    lr = baseLr * (0.05 + 0.95 * 0.5 * (1 + Math.cos((Math.PI * step++) / totalSteps))); // decaimento cosseno
    optimizer.step(params, model.grads, lr);
    total.loss += r.loss;
    total.confusion = total.confusion.map((n, i) => n + r.confusion[i]);
  }
  const train = metrics(total);
  const val = metrics(await evaluate('validation'));
  if (!Number.isFinite(train.loss)) throw new Error('A loss divergiu (NaN/Infinity). Reduza --lr.');
  const improved = val.loss < best.loss;
  if (improved) best = { epoch, loss: val.loss, params: params.slice() };
  history.push({ epoch, trainLoss: train.loss, trainAcc: train.acc, valLoss: val.loss, valAcc: val.acc, lr });
  log(`${String(epoch).padStart(5)} | ${train.loss.toFixed(4)}     ${pct(train.acc)}    | ${val.loss.toFixed(4)}   ${pct(val.acc)}  | ${lr.toExponential(2)} | ${((Date.now() - start) / 1000).toFixed(0)}s${improved ? ' *' : ''}`);
}

// 4. O teste só é usado aqui, uma vez, com os pesos da melhor época de validação.
params.set(best.params);
const trainClean = metrics(await evaluate('train'));
const testResult = await evaluate('test');
const test = metrics(testResult);
const [catCat, catDog, dogCat, dogDog] = testResult.confusion;
log(`melhor época (menor val_loss): ${best.epoch}`);
log(`treino sem dropout/augmentation: loss ${trainClean.loss.toFixed(4)}, accuracy ${pct(trainClean.acc)}`);
log(`TESTE: loss ${test.loss.toFixed(4)}, accuracy ${pct(test.acc)}`);
log(`matriz de confusão (teste): gato->gato ${catCat}, gato->cachorro ${catDog}, cachorro->gato ${dogCat}, cachorro->cachorro ${dogDog}`);

mkdirSync('models', { recursive: true });
mkdirSync('logs', { recursive: true });
const info = { optimizer: args.optimizer, lr: baseLr, batchSize, epochs, seed, bestEpoch: best.epoch, test };
saveModel(`models/${args.name}.json`, config, norm, params, info);
writeFileSync(`logs/${args.name}.log`, lines.join('\n') + '\n');
writeFileSync(`logs/${args.name}.json`, JSON.stringify({ ...info, trainClean, confusion: { catCat, catDog, dogCat, dogDog }, history }, null, 2) + '\n');
console.log(`Modelo salvo em models/${args.name}.json e métricas em logs/${args.name}.{log,json}`);
await Promise.all(workers.map(({ thread }) => thread.terminate()));
