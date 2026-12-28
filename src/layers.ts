/**
 * Camadas da rede. Cada uma sabe fazer duas coisas:
 *   forward(x)     -> calcula a saída e guarda o que o backward vai precisar
 *   backward(dOut) -> recebe dLoss/dSaída, acumula dLoss/dPesos e devolve dLoss/dEntrada
 *
 * Imagens são vetores planos no formato CHW (canal, linha, coluna), uma por vez.
 */
export type Vec = Float32Array | Float64Array;
export type Rng = () => number;

/** Cria um vetor do mesmo tipo (32 ou 64 bits) da referência. */
export function vecLike(ref: Vec, size: number): Vec {
  return ref instanceof Float64Array ? new Float64Array(size) : new Float32Array(size);
}

/** Gerador pseudoaleatório com semente (mulberry32): deixa o treino reprodutível. */
export function createRng(seed: number): Rng {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: Rng): number {
  return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
}

/** Inicialização He: variância 2/fanIn, adequada para ReLU. */
function heInit(weights: Vec, fanIn: number, rng: Rng): void {
  const std = Math.sqrt(2 / fanIn);
  for (let i = 0; i < weights.length; i++) weights[i] = gaussian(rng) * std;
}

export abstract class Layer {
  /** Quantidade de parâmetros treináveis. */
  readonly paramCount: number = 0;
  /** Conecta a camada às suas fatias dos vetores globais de pesos e gradientes. */
  bind(_params: Vec, _grads: Vec): void {}
  init(_rng: Rng): void {}
  abstract forward(x: Vec, training: boolean, rng: Rng): Vec;
  abstract backward(dOut: Vec): Vec;
}

/** Convolução 3x3, stride 1, padding 1 (preserva altura e largura). */
export class Conv2D extends Layer {
  override readonly paramCount: number;
  private readonly inC: number;
  private readonly outC: number;
  private readonly size: number;
  private readonly weightCount: number;
  private w!: Vec; private b!: Vec; private dw!: Vec; private db!: Vec;
  private padded!: Vec; private dPadded!: Vec; private out!: Vec; private dIn!: Vec;

  constructor(inC: number, outC: number, size: number) {
    super();
    this.inC = inC;
    this.outC = outC;
    this.size = size;
    this.weightCount = outC * inC * 9;
    this.paramCount = this.weightCount + outC;
  }

  override bind(params: Vec, grads: Vec): void {
    const { inC, outC, size, weightCount } = this;
    this.w = params.subarray(0, weightCount);
    this.b = params.subarray(weightCount);
    this.dw = grads.subarray(0, weightCount);
    this.db = grads.subarray(weightCount);
    this.padded = vecLike(params, inC * (size + 2) ** 2);
    this.dPadded = vecLike(params, inC * (size + 2) ** 2);
    this.out = vecLike(params, outC * size * size);
    this.dIn = vecLike(params, inC * size * size);
  }

  override init(rng: Rng): void {
    heInit(this.w, this.inC * 9, rng);
    this.b.fill(0);
  }

  // saída[o,y,x] = b[o] + Σ_canal Σ_ky Σ_kx w[o,canal,ky,kx] * entrada[canal, y+ky-1, x+kx-1]
  forward(x: Vec): Vec {
    const { inC, outC, size, w, b, padded, out } = this;
    const P = size + 2;
    for (let c = 0; c < inC; c++) {
      for (let y = 0; y < size; y++) {
        const src = (c * size + y) * size;
        padded.set(x.subarray(src, src + size), (c * P + y + 1) * P + 1);
      }
    }
    for (let o = 0; o < outC; o++) {
      const outBase = o * size * size;
      out.fill(b[o], outBase, outBase + size * size);
      for (let c = 0; c < inC; c++) {
        // As 9 multiplicações do kernel ficam explícitas: é o trecho mais quente do treino.
        const k = (o * inC + c) * 9;
        const w0 = w[k], w1 = w[k + 1], w2 = w[k + 2];
        const w3 = w[k + 3], w4 = w[k + 4], w5 = w[k + 5];
        const w6 = w[k + 6], w7 = w[k + 7], w8 = w[k + 8];
        for (let y = 0; y < size; y++) {
          const q = outBase + y * size;
          const r0 = (c * P + y) * P, r1 = r0 + P, r2 = r1 + P;
          for (let i = 0; i < size; i++) {
            out[q + i] +=
              w0 * padded[r0 + i] + w1 * padded[r0 + i + 1] + w2 * padded[r0 + i + 2] +
              w3 * padded[r1 + i] + w4 * padded[r1 + i + 1] + w5 * padded[r1 + i + 2] +
              w6 * padded[r2 + i] + w7 * padded[r2 + i + 1] + w8 * padded[r2 + i + 2];
          }
        }
      }
    }
    return out;
  }

  // dW = Σ dSaída * entrada      dB = Σ dSaída      dEntrada = Σ dSaída * W
  backward(dOut: Vec): Vec {
    const { inC, outC, size, w, dw, db, padded, dPadded, dIn } = this;
    const P = size + 2;
    dPadded.fill(0);
    for (let o = 0; o < outC; o++) {
      const outBase = o * size * size;
      let sum = 0;
      for (let i = 0; i < size * size; i++) sum += dOut[outBase + i];
      db[o] += sum;
      for (let c = 0; c < inC; c++) {
        for (let ky = 0; ky < 3; ky++) {
          const k = ((o * inC + c) * 3 + ky) * 3;
          const w0 = w[k], w1 = w[k + 1], w2 = w[k + 2];
          let g0 = 0, g1 = 0, g2 = 0;
          for (let y = 0; y < size; y++) {
            const p = (c * P + y + ky) * P;
            const q = outBase + y * size;
            for (let i = 0; i < size; i++) {
              const d = dOut[q + i];
              if (d === 0) continue; // ReLU e max-pool zeram a maior parte dos gradientes
              g0 += d * padded[p + i];
              g1 += d * padded[p + i + 1];
              g2 += d * padded[p + i + 2];
              dPadded[p + i] += d * w0;
              dPadded[p + i + 1] += d * w1;
              dPadded[p + i + 2] += d * w2;
            }
          }
          dw[k] += g0;
          dw[k + 1] += g1;
          dw[k + 2] += g2;
        }
      }
    }
    for (let c = 0; c < inC; c++) {
      for (let y = 0; y < size; y++) {
        const src = (c * P + y + 1) * P + 1;
        dIn.set(dPadded.subarray(src, src + size), (c * size + y) * size);
      }
    }
    return dIn;
  }
}

/** ReLU: max(0, x). O gradiente só passa onde a entrada foi positiva. */
export class ReLU extends Layer {
  private out!: Vec;
  private dIn!: Vec;

  forward(x: Vec): Vec {
    if (this.out?.length !== x.length) {
      this.out = vecLike(x, x.length);
      this.dIn = vecLike(x, x.length);
    }
    for (let i = 0; i < x.length; i++) this.out[i] = x[i] > 0 ? x[i] : 0;
    return this.out;
  }

  backward(dOut: Vec): Vec {
    for (let i = 0; i < dOut.length; i++) this.dIn[i] = this.out[i] > 0 ? dOut[i] : 0;
    return this.dIn;
  }
}

/** Max-pooling 2x2. No backward, só o pixel vencedor recebe gradiente. */
export class MaxPool2D extends Layer {
  private readonly channels: number;
  private readonly size: number;
  private readonly winner: Int32Array;
  private out!: Vec;
  private dIn!: Vec;

  constructor(channels: number, size: number) {
    super();
    this.channels = channels;
    this.size = size;
    this.winner = new Int32Array(channels * (size / 2) ** 2);
  }

  override bind(params: Vec): void {
    this.out = vecLike(params, this.winner.length);
    this.dIn = vecLike(params, this.channels * this.size ** 2);
  }

  forward(x: Vec): Vec {
    const { channels, size, winner, out } = this;
    let q = 0;
    for (let c = 0; c < channels; c++) {
      for (let y = 0; y < size; y += 2) {
        for (let col = 0; col < size; col += 2) {
          const p = (c * size + y) * size + col;
          let best = p;
          if (x[p + 1] > x[best]) best = p + 1;
          if (x[p + size] > x[best]) best = p + size;
          if (x[p + size + 1] > x[best]) best = p + size + 1;
          winner[q] = best;
          out[q++] = x[best];
        }
      }
    }
    return out;
  }

  backward(dOut: Vec): Vec {
    this.dIn.fill(0);
    for (let i = 0; i < dOut.length; i++) this.dIn[this.winner[i]] = dOut[i];
    return this.dIn;
  }
}

/** Camada densa: cada saída é um neurônio, y = w·x + b. */
export class Dense extends Layer {
  override readonly paramCount: number;
  private readonly nIn: number;
  private readonly nOut: number;
  private w!: Vec; private b!: Vec; private dw!: Vec; private db!: Vec;
  private x!: Vec; private out!: Vec; private dIn!: Vec;

  constructor(nIn: number, nOut: number) {
    super();
    this.nIn = nIn;
    this.nOut = nOut;
    this.paramCount = nIn * nOut + nOut;
  }

  override bind(params: Vec, grads: Vec): void {
    const n = this.nIn * this.nOut;
    this.w = params.subarray(0, n);
    this.b = params.subarray(n);
    this.dw = grads.subarray(0, n);
    this.db = grads.subarray(n);
    this.out = vecLike(params, this.nOut);
    this.dIn = vecLike(params, this.nIn);
  }

  override init(rng: Rng): void {
    heInit(this.w, this.nIn, rng);
    this.b.fill(0);
  }

  forward(x: Vec): Vec {
    this.x = x;
    for (let o = 0; o < this.nOut; o++) {
      let sum = this.b[o];
      const row = o * this.nIn;
      for (let i = 0; i < this.nIn; i++) sum += this.w[row + i] * x[i];
      this.out[o] = sum;
    }
    return this.out;
  }

  backward(dOut: Vec): Vec {
    this.dIn.fill(0);
    for (let o = 0; o < this.nOut; o++) {
      const d = dOut[o];
      if (d === 0) continue;
      const row = o * this.nIn;
      this.db[o] += d;
      for (let i = 0; i < this.nIn; i++) {
        this.dw[row + i] += d * this.x[i];
        this.dIn[i] += d * this.w[row + i];
      }
    }
    return this.dIn;
  }
}

/** Dropout invertido: desliga entradas ao acaso no treino e não faz nada na inferência. */
export class Dropout extends Layer {
  private readonly rate: number;
  private mask: Vec | null = null;

  constructor(rate: number) {
    super();
    this.rate = rate;
  }

  forward(x: Vec, training: boolean, rng: Rng): Vec {
    this.mask = null;
    if (!training || this.rate === 0) return x;
    const mask = vecLike(x, x.length);
    const out = vecLike(x, x.length);
    for (let i = 0; i < x.length; i++) {
      mask[i] = rng() < this.rate ? 0 : 1 / (1 - this.rate);
      out[i] = x[i] * mask[i];
    }
    this.mask = mask;
    return out;
  }

  backward(dOut: Vec): Vec {
    if (!this.mask) return dOut;
    return dOut.map((d, i) => d * this.mask![i]) as Vec;
  }
}
