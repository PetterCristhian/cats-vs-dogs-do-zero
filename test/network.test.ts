import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createRng } from '../src/layers.ts';
import { bceWithLogit } from '../src/loss.ts';
import { Model, countParams } from '../src/model.ts';
import type { ModelConfig } from '../src/model.ts';
import { Adam, SGD } from '../src/optimizers.ts';

const config: ModelConfig = { imageSize: 8, filters: [3, 4], hidden: 5, dropout: 0.3 };

function randomImage(seed: number): Float64Array {
  const rng = createRng(seed);
  return Float64Array.from({ length: 3 * 8 * 8 }, () => rng() * 2 - 1);
}

test('o backward bate com o gradiente numérico em todos os parâmetros', () => {
  const n = countParams(config);
  const model = new Model(config, new Float64Array(n), new Float64Array(n));
  model.init(1);
  const x = randomImage(2);
  // A mesma semente repete a mesma máscara de dropout em cada avaliação.
  const loss = () => bceWithLogit(model.forward(x, true, createRng(3)), 1).loss;
  model.accumulate(x, 1, createRng(3));
  const eps = 1e-6;
  let nonZero = 0;
  for (let i = 0; i < n; i++) {
    const original = model.params[i];
    model.params[i] = original + eps;
    const up = loss();
    model.params[i] = original - eps;
    const down = loss();
    model.params[i] = original;
    const numeric = (up - down) / (2 * eps);
    assert.ok(Math.abs(numeric - model.grads[i]) < 1e-6, `parâmetro ${i}: numérico ${numeric}, backward ${model.grads[i]}`);
    if (Math.abs(numeric) > 1e-8) nonZero++;
  }
  assert.ok(nonZero > n / 4, `só ${nonZero} de ${n} gradientes são não nulos`);
});

for (const [name, create, lr] of [
  ['SGD', (n: number) => new SGD(n), 0.02],
  ['Adam', (n: number) => new Adam(n), 0.01],
] as const) {
  test(`${name} decora um conjunto minúsculo`, () => {
    const model = new Model({ ...config, dropout: 0 });
    model.init(1);
    const optimizer = create(model.params.length);
    const images = Array.from({ length: 6 }, (_, i) => Float32Array.from(randomImage(10 + i)));
    let loss = 0;
    for (let step = 0; step < 300; step++) {
      model.grads.fill(0);
      loss = 0;
      images.forEach((x, i) => { loss += model.accumulate(x, i % 2, Math.random).loss / images.length; });
      for (let i = 0; i < model.grads.length; i++) model.grads[i] /= images.length;
      optimizer.step(model.params, model.grads, lr);
    }
    assert.ok(loss < 0.05, `loss final ${loss}`);
  });
}
