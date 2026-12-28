import { readFileSync, writeFileSync } from 'node:fs';
import { Conv2D, Dense, Dropout, MaxPool2D, ReLU, createRng } from './layers.ts';
import type { Layer, Rng, Vec } from './layers.ts';
import { bceWithLogit, sigmoid } from './loss.ts';

export const CLASSES = ['cat', 'dog'] as const; // índice = label (cat = 0, dog = 1)

export interface ModelConfig {
  imageSize: number;
  /** Filtros de cada bloco Conv -> ReLU -> MaxPool. */
  filters: number[];
  hidden: number;
  dropout: number;
}

/** Média e desvio por canal, calculados somente no conjunto de treino. */
export interface Normalization {
  mean: number[];
  std: number[];
}

export const DEFAULT_CONFIG: ModelConfig = { imageSize: 64, filters: [16, 32, 64, 64], hidden: 64, dropout: 0.5 };

function buildLayers({ imageSize, filters, hidden, dropout }: ModelConfig): Layer[] {
  const layers: Layer[] = [];
  let channels = 3;
  let size = imageSize;
  for (const f of filters) {
    layers.push(new Conv2D(channels, f, size), new ReLU(), new MaxPool2D(f, size));
    channels = f;
    size /= 2;
  }
  layers.push(
    new Dropout(dropout),
    new Dense(channels * size * size, hidden),
    new ReLU(),
    new Dropout(dropout),
    new Dense(hidden, 1),
  );
  return layers;
}

export function countParams(config: ModelConfig): number {
  return buildLayers(config).reduce((n, l) => n + l.paramCount, 0);
}

export class Model {
  readonly config: ModelConfig;
  readonly params: Vec;
  readonly grads: Vec;
  private readonly layers: Layer[];

  /** Todos os pesos vivem em um único vetor, o que simplifica otimizador, workers e gravação. */
  constructor(config: ModelConfig, params?: Vec, grads?: Vec) {
    this.config = config;
    this.layers = buildLayers(config);
    const total = this.layers.reduce((n, l) => n + l.paramCount, 0);
    this.params = params ?? new Float32Array(total);
    this.grads = grads ?? new Float32Array(total);
    if (this.params.length !== total || this.grads.length !== total) {
      throw new Error(`O modelo espera ${total} parâmetros, recebeu ${this.params.length}`);
    }
    let offset = 0;
    for (const l of this.layers) {
      const end = offset + l.paramCount;
      l.bind(this.params.subarray(offset, end), this.grads.subarray(offset, end));
      offset = end;
    }
  }

  init(seed: number): void {
    const rng = createRng(seed);
    for (const l of this.layers) l.init(rng);
  }

  /** Forward: imagem -> camadas -> logit. */
  forward(x: Vec, training = false, rng: Rng = Math.random): number {
    let h = x;
    for (const l of this.layers) h = l.forward(h, training, rng);
    return h[0];
  }

  /** Backward: regra da cadeia da última camada até a primeira. */
  backward(dLogit: number): void {
    let d: Vec = Float32Array.of(dLogit);
    if (this.params instanceof Float64Array) d = Float64Array.of(dLogit);
    for (let i = this.layers.length - 1; i >= 0; i--) d = this.layers[i].backward(d);
  }

  /** Um exemplo completo: forward, loss e backward (acumula em this.grads). */
  accumulate(x: Vec, label: number, rng: Rng): { loss: number; logit: number } {
    const logit = this.forward(x, true, rng);
    const { loss, dLogit } = bceWithLogit(logit, label);
    this.backward(dLogit);
    return { loss, logit };
  }

  /** Probabilidade de ser cachorro. */
  predict(x: Vec): number {
    return sigmoid(this.forward(x));
  }
}

export function saveModel(path: string, config: ModelConfig, norm: Normalization, params: Float32Array, info: object): void {
  const weights = Buffer.from(Float32Array.from(params).buffer).toString('base64');
  writeFileSync(path, JSON.stringify({ classes: CLASSES, config, norm, info, weights }, null, 2));
}

export function loadModel(path: string): { model: Model; norm: Normalization } {
  const file = JSON.parse(readFileSync(path, 'utf8'));
  const bytes = Uint8Array.from(Buffer.from(file.weights, 'base64'));
  return { model: new Model(file.config, new Float32Array(bytes.buffer)), norm: file.norm };
}
