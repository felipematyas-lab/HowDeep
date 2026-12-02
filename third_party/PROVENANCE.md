# Proveniência do código de terceiros

Os diretórios abaixo são snapshots de fontes oficiais, reduzidos ao código
necessário para inferência e com as respectivas licenças preservadas.

| Snapshot | Origem oficial | Commit | Uso local |
|---|---|---|---|
| `MiDaS/` | https://github.com/isl-org/MiDaS | `454597711a62eabcbf7d1e89f3fb9f569051ac9b` | MiDaS v2.1 Small |
| `gen-efficientnet-pytorch/` | https://github.com/rwightman/gen-efficientnet-pytorch | `771ce082b2ce6d033f55b3d47c1f77389ad3c180` | Backbone EfficientNet-Lite3 |
| `fast-depth/` | https://github.com/dwofk/fast-depth | `e68492011609c9bfb7de6d402da5d1d201d95bd9` | FastDepth MobileNet-NNConv5dw pruned |

## Alterações locais

- `MiDaS/midas/blocks.py`: a função `_make_pretrained_efficientnet_lite3` usa o
  snapshot local `geffnet` em vez de `torch.hub.load`, eliminando acesso de rede
  em runtime. A arquitetura e a inicialização permanecem as oficiais.
- `fast-depth/`: foram mantidos `models.py`, `metrics.py` e
  `imagenet/mobilenet.py`, necessários para desserializar e executar o
  checkpoint publicado. Demos, datasets, TVM e artefatos de demonstração foram
  removidos.

## Pesos

Os pesos não são versionados. Os adapters baixam uma vez, validam SHA-256 e
armazenam em `weights/`:

- MiDaS: `midas_v21_small_256.pt`, SHA-256
  `70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca`.
- FastDepth: snapshot publicado `mobilenet-nnconv5dw-skipadd-pruned.pth.tar`,
  SHA-256 `6bcaed246a9424f3c9cf16e554529a87e98cc72c3e93080ce3f77631974665b0`.

O host oficial MIT do FastDepth estava indisponível durante a integração. O
adapter tenta primeiro a URL oficial e depois um espelho em fork direto do
repositório oficial; ambos são sujeitos à mesma validação de hash. O snapshot
espelhado reproduz as métricas oficiais publicadas (RMSE 0,604 m e delta1
0,771 no conjunto de avaliação FastDepth).
