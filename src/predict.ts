/** Classifica imagens novas: npm run predict -- foto.jpg [outra.png ...] [--model caminho] */
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { decodeImage, resize, toInput } from './image.ts';
import { loadModel } from './model.ts';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { model: { type: 'string', default: 'models/cats-dogs.json' } },
});
if (positionals.length === 0) {
  console.error('Uso: npm run predict -- caminho/da/foto.jpg [outra.png ...]');
  process.exit(1);
}

const { model, norm } = loadModel(values.model);
const size = model.config.imageSize;
for (const path of positionals) {
  try {
    const dog = model.predict(toInput(resize(decodeImage(readFileSync(path)), size), size, norm));
    const label = dog >= 0.5 ? 'cachorro' : 'gato';
    console.log(`${path}: ${label} (${(Math.max(dog, 1 - dog) * 100).toFixed(1)}%)  [gato ${(1 - dog).toFixed(3)} | cachorro ${dog.toFixed(3)}]`);
  } catch (err) {
    console.error(`${path}: erro - ${(err as Error).message}`);
    process.exitCode = 1;
  }
}
