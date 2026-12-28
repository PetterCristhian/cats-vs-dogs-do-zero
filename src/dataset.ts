import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { decodeImage, resize } from './image.ts';
import { CLASSES } from './model.ts';
import type { Normalization } from './model.ts';

export type Split = 'train' | 'validation' | 'test';

/** Pixels e labels em memória compartilhada, para os workers lerem sem copiar. */
export interface Dataset { pixels: Uint8Array; labels: Uint8Array; count: number }

/** O nome da pasta é o label: dataset/<split>/<cat|dog>/<arquivo>. */
export function loadSplit(split: Split, imageSize: number, limitPerClass = Infinity): Dataset {
  const files = CLASSES.flatMap((name, label) => {
    const dir = join('dataset', split, name);
    if (!existsSync(dir)) throw new Error(`Pasta ${dir} não existe. Rode primeiro: npm run dataset`);
    return readdirSync(dir).filter((f) => /\.(png|jpe?g)$/i.test(f)).slice(0, limitPerClass).map((f) => ({ path: join(dir, f), label }));
  });
  if (files.length === 0) throw new Error(`Nenhuma imagem em dataset/${split}`);
  const bytes = 3 * imageSize * imageSize;
  const pixels = new Uint8Array(new SharedArrayBuffer(files.length * bytes));
  const labels = new Uint8Array(new SharedArrayBuffer(files.length));
  files.forEach(({ path, label }, i) => {
    pixels.set(resize(decodeImage(readFileSync(path)), imageSize), i * bytes);
    labels[i] = label;
  });
  return { pixels, labels, count: files.length };
}

export function computeNormalization({ pixels, count }: Dataset): Normalization {
  const plane = pixels.length / count / 3;
  const mean = [0, 0, 0];
  const std = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    let sum = 0, squares = 0;
    for (let i = 0; i < count; i++) {
      const base = (i * 3 + c) * plane;
      for (let p = 0; p < plane; p++) {
        const v = pixels[base + p] / 255;
        sum += v;
        squares += v * v;
      }
    }
    mean[c] = sum / (count * plane);
    std[c] = Math.sqrt(squares / (count * plane) - mean[c] ** 2);
  }
  return { mean, std };
}
