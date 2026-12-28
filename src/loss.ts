export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

/**
 * Entropia cruzada binária calculada direto do logit z (evita log(0)):
 *   L = max(z, 0) - z*y + log(1 + e^-|z|)
 * A derivada de sigmoid + BCE simplifica para: dL/dz = p - y
 */
export function bceWithLogit(z: number, y: number): { loss: number; dLogit: number } {
  return {
    loss: Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z))),
    dLogit: sigmoid(z) - y,
  };
}
