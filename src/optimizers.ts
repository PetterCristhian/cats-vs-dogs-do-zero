import type { Vec } from './layers.ts';

export interface Optimizer {
  /** Atualiza os pesos no lugar, usando o gradiente médio do batch. */
  step(params: Vec, grads: Vec, lr: number): void;
}

/** SGD com momentum: v = μv + g ; w = w - lr*v */
export class SGD implements Optimizer {
  private readonly momentum: number;
  private readonly v: Float32Array;

  constructor(size: number, momentum = 0.9) {
    this.momentum = momentum;
    this.v = new Float32Array(size);
  }

  step(params: Vec, grads: Vec, lr: number): void {
    for (let i = 0; i < params.length; i++) {
      this.v[i] = this.momentum * this.v[i] + grads[i];
      params[i] -= lr * this.v[i];
    }
  }
}

/** Adam: passo adaptativo por peso, com média (m) e variância (v) móveis do gradiente. */
export class Adam implements Optimizer {
  private readonly m: Float32Array;
  private readonly v: Float32Array;
  private t = 0;

  constructor(size: number) {
    this.m = new Float32Array(size);
    this.v = new Float32Array(size);
  }

  step(params: Vec, grads: Vec, lr: number): void {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    this.t++;
    const c1 = 1 - b1 ** this.t; // correção de viés das primeiras iterações
    const c2 = 1 - b2 ** this.t;
    for (let i = 0; i < params.length; i++) {
      const g = grads[i];
      this.m[i] = b1 * this.m[i] + (1 - b1) * g;
      this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
      params[i] -= (lr * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + eps);
    }
  }
}
