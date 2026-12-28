# Gatos vs Cachorros: CNN do zero em TypeScript

Micro-Capstone M5D1. Uma CNN pequena escrita à mão em TypeScript/Node, sem PyTorch, TensorFlow ou biblioteca de álgebra. As únicas dependências de execução são `jpeg-js` e `pngjs`, usadas para abrir arquivos de imagem.

**Resultado: 85,78% de accuracy em 2.468 imagens de teste**, com 126 mil parâmetros e cerca de 18 minutos de treino em CPU (i7-13700).

## Como rodar

Requer Node 22.18 ou mais novo, que executa TypeScript direto, sem build.

```bash
npm install
npm run dataset                        # baixa 787 MB e monta dataset/
npm test                               # confere o backward contra o gradiente numérico
npm run train                          # treina, avalia no teste e salva o modelo
npm run predict -- samples/dog-1444.jpg
```

O modelo treinado já está em `models/cats-dogs.json`, então o `predict` funciona logo após o `npm install`. Ele aceita qualquer JPEG ou PNG, e várias imagens de uma vez.

Opções do treino: `--epochs`, `--optimizer adam|sgd`, `--lr`, `--batch`, `--limit` (imagens por classe), `--seed`, `--workers`, `--name`. Para um teste rápido: `npm run train -- --epochs 2 --limit 500 --name rapido`.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/layers.ts` | Conv2D, ReLU, MaxPool, Dense (neurônios) e Dropout, com forward e backward |
| `src/loss.ts` | Sigmoid e entropia cruzada binária |
| `src/optimizers.ts` | SGD com momentum e Adam |
| `src/model.ts` | Montagem da rede, forward/backward completos, salvar e carregar |
| `src/image.ts`, `src/dataset.ts` | Decodificação, redimensionamento, normalização e leitura das pastas |
| `src/prepare.ts` | Download, limpeza e separação do dataset |
| `src/train.ts`, `src/worker.ts` | Loop de treino e cálculo paralelo dos gradientes |
| `src/predict.ts` | Predição de imagens novas |
| `logs/`, `models/` | Métricas por época e pesos treinados |

## Dataset

Origem: [Cats vs Dogs da Microsoft](https://www.microsoft.com/en-us/download/details.aspx?id=54765). O label é o nome da pasta: `cat` = 0, `dog` = 1.

```
dataset/
├── manifest.csv      split, label, arquivo e origem de cada imagem
├── train/{cat,dog}
├── validation/{cat,dog}
└── test/{cat,dog}
```

| Split | Gatos | Cachorros | Total | Uso |
|---|---|---|---|---|
| train | 9912 | 9893 | 19805 | Ajusta os pesos e calcula média/desvio da normalização |
| validation | 1239 | 1234 | 2473 | Escolhe a melhor época |
| test | 1237 | 1231 | 2468 | Só mede o resultado no fim do treino; não influencia nenhuma escolha |

Das 25.000 imagens, 32 vazias ou idênticas a outra foram removidas **antes** da separação, para que a mesma foto não apareça em dois splits. Outras 222 foram ignoradas porque são GIF, BMP ou PSD com extensão `.jpg`. A separação usa semente fixa. As imagens são gravadas em 64x64 e ficam fora do git; `npm run dataset` recria as mesmas pastas.

## Arquitetura

```
imagem 3x64x64
 → Conv 3x3 (16) → ReLU → MaxPool    16x32x32
 → Conv 3x3 (32) → ReLU → MaxPool    32x16x16
 → Conv 3x3 (64) → ReLU → MaxPool    64x8x8
 → Conv 3x3 (64) → ReLU → MaxPool    64x4x4 = 1024
 → Dropout → Dense (64) → ReLU → Dropout → Dense (1) → logit
```

São 126.177 parâmetros. A saída é um único número `z` (logit), e `sigmoid(z)` é a probabilidade de ser cachorro.

## Forward e backward

### Forward: da imagem até a loss

1. **Entrada:** cada pixel vira `(valor/255 - média) / desvio`, por canal.
2. **Convolução:** um filtro 3x3 desliza pela imagem, e cada posição da saída é `Σ peso · pixel + bias`. Os mesmos pesos valem para a imagem toda, então o filtro reconhece o padrão em qualquer lugar.
3. **ReLU:** `max(0, x)`. Sem uma não linearidade, várias camadas seguidas equivaleriam a uma só.
4. **MaxPool 2x2:** mantém o maior valor de cada bloco e reduz a imagem pela metade.
5. **Densa:** cada neurônio calcula `w · x + b` sobre todas as características extraídas.
6. **Loss:** entropia cruzada binária, `L = -[y·log(p) + (1-y)·log(1-p)]`, com `p = sigmoid(z)`. O código calcula direto a partir de `z` para nunca chegar em `log(0)`.

### Backward: da loss até cada peso

O backward aplica a regra da cadeia de trás para frente. Cada camada recebe `dL/dsaída`, soma `dL/dpesos` ao gradiente acumulado e devolve `dL/dentrada` para a camada anterior.

| Camada | Gradiente |
|---|---|
| Loss + sigmoid | `dL/dz = p - y` (erro da predição) |
| Densa | `dL/dw = dL/dsaída · x`, `dL/db = dL/dsaída`, `dL/dx = Σ dL/dsaída · w` |
| ReLU | Passa o gradiente onde a entrada foi positiva e zera o resto |
| MaxPool | Envia o gradiente só para o pixel vencedor do bloco |
| Convolução | Igual à densa, somando as contribuições de todas as posições em que o peso foi usado |
| Dropout | Aplica a mesma máscara usada no forward |

Exemplo: se a foto é de um cachorro (`y = 1`) e a rede deu `p = 0,3`, então `dL/dz = -0,7`. O otimizador anda contra o gradiente, `z` sobe e a rede fica mais próxima de "cachorro".

### Um passo de treino

1. Sorteia 64 imagens e aplica espelhamento e deslocamento de até 4 pixels.
2. Divide as imagens entre os workers; cada um faz forward e backward e acumula seus gradientes.
3. A thread principal tira a média dos gradientes e o otimizador atualiza os pesos.

`npm test` compara cada gradiente com `(L(w+ε) - L(w-ε)) / 2ε` em uma rede pequena que usa todas as camadas. A diferença precisa ficar abaixo de 1e-6 em todos os parâmetros.

## Evidência de treino

Adam, lr 0,001 com decaimento cosseno, batch 64, 15 épocas. Log completo em [logs/cats-dogs.log](logs/cats-dogs.log).

| Época | Loss treino | Acc. treino | Loss validação | Acc. validação |
|---|---|---|---|---|
| 1 | 0,6829 | 58,70% | 0,5603 | 72,54% |
| 2 | 0,5876 | 69,57% | 0,5248 | 76,43% |
| 3 | 0,5371 | 73,59% | 0,5138 | 72,75% |
| 4 | 0,4870 | 76,92% | 0,4039 | 81,56% |
| 5 | 0,4501 | 79,26% | 0,4242 | 81,36% |
| 6 | 0,4253 | 81,07% | 0,3728 | 84,07% |
| 8 | 0,3738 | 83,49% | 0,3208 | 85,81% |
| 10 | 0,3475 | 85,18% | 0,3072 | 86,58% |
| 12 | 0,3243 | 86,09% | 0,2930 | 87,51% |
| 13 | 0,3140 | 86,75% | 0,2945 | 87,34% |
| 14 | 0,3094 | 87,00% | 0,2869 | 87,34% |
| 15 | 0,3047 | 87,07% | 0,2821 | 87,95% |

Resultado final, com os pesos da época 15 (menor loss de validação):

| Conjunto | Loss | Accuracy |
|---|---|---|
| Treino (sem dropout e augmentation) | 0,2673 | 88,48% |
| Validação | 0,2821 | 87,95% |
| **Teste** | **0,3248** | **85,78%** |

Matriz de confusão no teste:

| | Previsto gato | Previsto cachorro |
|---|---|---|
| **Gato** | 1046 | 191 |
| **Cachorro** | 160 | 1071 |

## Evidência de predict

As fotos de `samples/` são originais, em resolução cheia, sorteadas do conjunto de teste. O modelo nunca treinou com elas. Acertou 6 de 8:

```
samples/cat-2716.jpg: gato (100.0%)  [gato 1.000 | cachorro 0.000]
samples/cat-4172.jpg: gato (90.9%)  [gato 0.909 | cachorro 0.091]
samples/cat-7557.jpg: gato (95.5%)  [gato 0.955 | cachorro 0.045]
samples/cat-8186.jpg: cachorro (52.3%)  [gato 0.477 | cachorro 0.523]
samples/dog-10492.jpg: cachorro (98.6%)  [gato 0.014 | cachorro 0.986]
samples/dog-10592.jpg: cachorro (99.6%)  [gato 0.004 | cachorro 0.996]
samples/dog-1444.jpg: cachorro (88.7%)  [gato 0.113 | cachorro 0.887]
samples/dog-8180.jpg: gato (53.4%)  [gato 0.534 | cachorro 0.466]
```

Os dois erros (`cat-8186` e `dog-8180`) são fotos nítidas, fáceis para uma pessoa. O modelo ficou perto de 50% nelas, ou seja, em dúvida.

## Decisões técnicas

**SGD ou Adam.** Comparados com a mesma semente e a mesma rede, em 4.000 imagens por 8 épocas:

| Otimizador | Loss validação | Acc. validação | Acc. teste |
|---|---|---|---|
| Adam, lr 0,001 | 0,5430 | 73,31% | 71,03% |
| SGD com momentum 0,9, lr 0,01 | 0,5978 | 70,00% | 67,71% |

O Adam adapta o passo de cada peso e avançou mais rápido, por isso foi o escolhido. Foi uma execução de cada, com um learning rate por otimizador, então isso não prova que o Adam seja sempre melhor: o SGD poderia se aproximar com mais ajuste ou mais épocas.

**Overfitting.** O sinal clássico é a loss de validação subir enquanto a de treino continua caindo. Isso não aconteceu: a de validação oscilou, mas terminou no menor valor. A diferença entre treino e teste é de 2,7 pontos, um overfitting leve. Ajudam a contê-lo o dropout de 50%, o data augmentation e a escolha da melhor época pela validação. Durante o treino, a accuracy de treino fica *abaixo* da de validação porque só ela é medida com dropout e augmentation.

**Mais dados.** Com 4.000 imagens e 8 épocas, o teste ficou em 71%; com 19.805 imagens e 15 épocas, em 86%. Como os dois fatores mudaram juntos, o ganho não é só dos dados.

**Entrada de 64x64.** Reduz muito o cálculo em relação a imagens maiores, mas perde detalhes como focinho e olhos quando o animal aparece pequeno.

**Workers.** O batch é dividido entre threads com memória compartilhada. Nesta CPU o ganho parou em 8 threads, que é o padrão.

## Limitações

- **Só conhece gato e cachorro.** Uma foto de carro também recebe um dos dois labels, às vezes com confiança alta.
- **A porcentagem não foi calibrada.** Ela indica a preferência do modelo, não uma probabilidade garantida.
- **O teste vem da mesma fonte do treino.** Fotos de outra origem, como câmera noturna ou desenhos, podem ter resultado pior.
- **A foto é achatada para um quadrado**, o que distorce imagens muito largas ou altas.
- **Só duplicatas idênticas foram removidas.** Fotos quase iguais ou com label errado na origem podem ter ficado.
- **A rotação EXIF é ignorada.** Fotos de celular podem ser lidas de lado; nesse caso, gire e salve antes.
- **Uma única semente.** O resultado pode variar um pouco em outro treino.

Para produção, o caminho natural seria um framework com GPU e transfer learning. Este projeto serve para entender e auditar cada etapa.
