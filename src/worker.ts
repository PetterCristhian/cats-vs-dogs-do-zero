/**
 * Worker de treino: calcula forward/backward da sua parte do batch.
 * Os pesos são compartilhados (somente leitura aqui); os gradientes são próprios de cada worker.
 */
import { parentPort, workerData } from 'node:worker_threads';
import type { Dataset, Split } from './dataset.ts';
import { toInput } from './image.ts';
import { createRng } from './layers.ts';
import { bceWithLogit } from './loss.ts';
import { Model } from './model.ts';
import type { ModelConfig, Normalization } from './model.ts';

export interface WorkerSetup {
  config: ModelConfig;
  norm: Normalization;
  params: Float32Array;
  grads: Float32Array;
  data: Record<Split, Dataset>;
}
export interface Task { split: Split; indices: number[]; training: boolean; seed: number }
/** confusion[real * 2 + previsto] */
export interface Result { loss: number; confusion: number[] }

const { config, norm, params, grads, data } = workerData as WorkerSetup;
const model = new Model(config, params, grads);
const size = config.imageSize;
const bytes = 3 * size * size;
const MAX_SHIFT = 4;

parentPort!.on('message', ({ split, indices, training, seed }: Task) => {
  const { pixels, labels } = data[split];
  const result: Result = { loss: 0, confusion: [0, 0, 0, 0] };
  if (training) grads.fill(0);
  for (const i of indices) {
    const image = pixels.subarray(i * bytes, (i + 1) * bytes);
    const label = labels[i];
    let logit: number, loss: number;
    if (training) {
      const rng = createRng(seed + i * 7919);
      const shift = () => Math.floor(rng() * (2 * MAX_SHIFT + 1)) - MAX_SHIFT;
      const x = toInput(image, size, norm, rng() < 0.5, shift(), shift());
      ({ loss, logit } = model.accumulate(x, label, rng));
    } else {
      logit = model.forward(toInput(image, size, norm));
      loss = bceWithLogit(logit, label).loss;
    }
    result.loss += loss;
    result.confusion[label * 2 + (logit >= 0 ? 1 : 0)]++;
  }
  parentPort!.postMessage(result);
});
