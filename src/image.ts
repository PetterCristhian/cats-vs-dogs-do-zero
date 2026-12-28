import jpeg from 'jpeg-js';
import { PNG } from 'pngjs';
import type { Normalization } from './model.ts';

interface Rgba { width: number; height: number; data: Uint8Array }

export function decodeImage(bytes: Buffer): Rgba {
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return jpeg.decode(bytes, { useTArray: true, maxMemoryUsageInMB: 2048 });
  if (bytes.toString('latin1', 1, 4) === 'PNG') return PNG.sync.read(bytes);
  throw new Error('Formato não suportado: use JPEG ou PNG');
}

/** Redimensiona para size x size pela média da área e devolve RGB em CHW (0..255). */
export function resize({ width, height, data }: Rgba, size: number): Uint8Array {
  const out = new Uint8Array(3 * size * size);
  for (let y = 0; y < size; y++) {
    const y0 = Math.floor((y * height) / size);
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * height) / size));
    for (let x = 0; x < size; x++) {
      const x0 = Math.floor((x * width) / size);
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * width) / size));
      const n = (y1 - y0) * (x1 - x0);
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let sy = y0; sy < y1; sy++) {
          for (let sx = x0; sx < x1; sx++) sum += data[(sy * width + sx) * 4 + c];
        }
        out[(c * size + y) * size + x] = Math.round(sum / n);
      }
    }
  }
  return out;
}

export function encodePng(chw: Uint8Array, size: number): Buffer {
  const png = new PNG({ width: size, height: size });
  const plane = size * size;
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) png.data[i * 4 + c] = chw[c * plane + i];
    png.data[i * 4 + 3] = 255;
  }
  return PNG.sync.write(png, { colorType: 2 });
}

/**
 * Bytes -> entrada da rede: (pixel/255 - média) / desvio.
 * No treino recebe espelhamento e deslocamento aleatórios (data augmentation).
 */
export function toInput(
  pixels: Uint8Array, size: number, { mean, std }: Normalization, flip = false, dx = 0, dy = 0,
): Float32Array {
  const out = new Float32Array(pixels.length);
  const clamp = (v: number) => Math.min(size - 1, Math.max(0, v));
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < size; y++) {
      const row = (c * size + clamp(y + dy)) * size;
      for (let x = 0; x < size; x++) {
        const sx = clamp(x + dx);
        out[(c * size + y) * size + x] = (pixels[row + (flip ? size - 1 - sx : sx)] / 255 - mean[c]) / std[c];
      }
    }
  }
  return out;
}
