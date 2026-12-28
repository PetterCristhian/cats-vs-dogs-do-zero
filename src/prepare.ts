/**
 * Prepara o dataset: baixa o zip oficial da Microsoft (se ainda não existir), remove
 * duplicatas, separa 80/10/10 e grava em dataset/{train,validation,test}/{cat,dog}.
 */
import { createWriteStream, closeSync, existsSync, mkdirSync, openSync, readSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { inflateRawSync } from 'node:zlib';
import { decodeImage, encodePng, resize } from './image.ts';
import { createRng } from './layers.ts';
import { DEFAULT_CONFIG } from './model.ts';

const URL_ZIP = 'https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip';
const ZIP = '.cache/kagglecatsanddogs_5340.zip';
const SAMPLES_PER_CLASS = 4;

interface Entry { name: string; label: 'cat' | 'dog'; crc: number; packed: number; size: number; offset: number; method: number }
interface Job extends Entry { split: string; path: string; sample: boolean }

function readAt(fd: number, position: number, length: number): Buffer {
  const buf = Buffer.alloc(length);
  let done = 0;
  while (done < length) {
    const n = readSync(fd, buf, done, length - done, position + done);
    if (n === 0) throw new Error('Zip truncado: apague .cache/ e rode de novo');
    done += n;
  }
  return buf;
}

/** Lê o índice do zip e devolve as fotos de PetImages/Cat e PetImages/Dog. */
function listImages(fd: number, fileSize: number): Entry[] {
  const tailSize = Math.min(fileSize, 65557);
  const tail = readAt(fd, fileSize - tailSize, tailSize);
  const end = tail.lastIndexOf(Buffer.from('PK\x05\x06', 'latin1'));
  if (end < 0) throw new Error('Zip inválido: apague .cache/ e rode de novo');
  const dir = readAt(fd, tail.readUInt32LE(end + 16), tail.readUInt32LE(end + 12));
  const entries: Entry[] = [];
  for (let p = 0; p + 46 <= dir.length && dir.readUInt32LE(p) === 0x02014b50;) {
    const nameLen = dir.readUInt16LE(p + 28);
    const name = dir.toString('utf8', p + 46, p + 46 + nameLen);
    const match = /^PetImages\/(Cat|Dog)\/\d+\.jpg$/.exec(name);
    if (match) {
      entries.push({
        name,
        label: match[1].toLowerCase() as Entry['label'],
        method: dir.readUInt16LE(p + 10),
        crc: dir.readUInt32LE(p + 16),
        packed: dir.readUInt32LE(p + 20),
        size: dir.readUInt32LE(p + 24),
        offset: dir.readUInt32LE(p + 42),
      });
    }
    p += 46 + nameLen + dir.readUInt16LE(p + 30) + dir.readUInt16LE(p + 32);
  }
  return entries;
}

function readEntry(fd: number, e: Entry): Buffer {
  const header = readAt(fd, e.offset, 30);
  const data = readAt(fd, e.offset + 30 + header.readUInt16LE(26) + header.readUInt16LE(28), e.packed);
  return e.method === 0 ? data : inflateRawSync(data);
}

function convert(jobs: Job[]): string[] {
  const fd = openSync(ZIP, 'r');
  const failed: string[] = [];
  for (const job of jobs) {
    try {
      const original = readEntry(fd, job);
      const size = DEFAULT_CONFIG.imageSize;
      writeFileSync(job.path, encodePng(resize(decodeImage(original), size), size));
      if (job.sample) writeFileSync(`samples/${job.label}-${job.name.split('/').pop()}`, original);
    } catch {
      failed.push(job.name); // o dataset oficial tem GIF, BMP e PSD com extensão .jpg
    }
  }
  closeSync(fd);
  return failed;
}

async function main(): Promise<void> {
  mkdirSync('.cache', { recursive: true });
  if (!existsSync(ZIP)) {
    console.log('Baixando o dataset (787 MB)...');
    const res = await fetch(URL_ZIP);
    if (!res.ok || !res.body) throw new Error(`Download falhou: HTTP ${res.status}`);
    await pipeline(Readable.fromWeb(res.body as never), createWriteStream(`${ZIP}.part`));
    renameSync(`${ZIP}.part`, ZIP);
  }

  const fd = openSync(ZIP, 'r');
  const all = listImages(fd, statSync(ZIP).size);
  closeSync(fd);

  // Conteúdo repetido em treino e teste inflaria a métrica: mantém uma cópia de cada arquivo.
  const seen = new Set<string>();
  const unique = all.filter((e) => {
    const key = `${e.crc}:${e.size}`;
    return e.size > 0 && !seen.has(key) && seen.add(key);
  });
  console.log(`${all.length} imagens no zip, ${all.length - unique.length} vazias ou duplicadas removidas`);

  for (const dir of ['samples', 'dataset/train', 'dataset/validation', 'dataset/test']) rmSync(dir, { recursive: true, force: true });
  mkdirSync('samples', { recursive: true });

  const rng = createRng(42);
  const jobs: Job[] = [];
  for (const label of ['cat', 'dog'] as const) {
    const items = unique.filter((e) => e.label === label);
    for (let i = items.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [items[i], items[j]] = [items[j], items[i]];
    }
    const nEval = Math.floor(items.length * 0.1);
    items.forEach((e, i) => {
      const split = i < nEval ? 'test' : i < 2 * nEval ? 'validation' : 'train';
      const path = `dataset/${split}/${label}/${e.name.split('/').pop()!.replace('.jpg', '.png')}`;
      jobs.push({ ...e, split, path, sample: i < SAMPLES_PER_CLASS });
    });
    for (const split of ['train', 'validation', 'test']) mkdirSync(`dataset/${split}/${label}`, { recursive: true });
  }

  const n = availableParallelism();
  const failed = new Set((await Promise.all(Array.from({ length: n }, (_, w) => new Promise<string[]>((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: jobs.filter((_, i) => i % n === w) });
    worker.once('message', resolve);
    worker.once('error', reject);
  })))).flat());

  const ok = jobs.filter((j) => !failed.has(j.name));
  writeFileSync('dataset/manifest.csv', ['split,label,path,source', ...ok.map((j) => `${j.split},${j.label},${j.path},${j.name}`)].join('\n') + '\n');
  console.log(`${failed.size} imagens ignoradas (não são JPEG/PNG de verdade ou não abrem)`);
  for (const split of ['train', 'validation', 'test']) {
    const rows = ok.filter((j) => j.split === split);
    console.log(`${split.padEnd(10)} ${rows.length} (cat ${rows.filter((j) => j.label === 'cat').length}, dog ${rows.filter((j) => j.label === 'dog').length})`);
  }
}

if (isMainThread) await main();
else parentPort!.postMessage(convert(workerData));
