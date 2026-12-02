# Profundidade monocular para avaliação científica offline

Projeto reprodutível de estimativa de profundidade monocular com **Depth Anything V2 Small**, **MiDaS v2.1 Small** e **FastDepth (MobileNet-NNConv5dw + skip-add pruned)** sobre **NYU Depth V2 labeled**. Inclui avaliação métrica, robustez, profiling e testes automatizados.


## Escopo

- Modelos: Depth Anything V2 Small (`vits`), MiDaS v2.1 Small e FastDepth pruned oficial.
- Pesos: checkpoints oficiais com validação SHA-256.
- Dados: `data/nyu_depth_v2_labeled.mat` (1.449 amostras, profundidade ground truth em metros).
- Métricas: AbsRel, SqRel, RMSE, RMSElog, δ1, δ2, δ3 e faixas de distância.
- Robustez: 12 corruptions RGB com severidades.

## Estrutura

```text
configs/config.yaml         Configuração única e perfis dos modelos
src/data/                   Loader lazy do NYU HDF5
src/models/                 Wrappers unificados dos três modelos
src/evaluation/             Calibrador, métricas e acumuladores
src/robustness/             Corruptions controladas
src/profiling/              Latência, FPS, memória e backends
src/visualization/          Figuras de avaliação, robustez e profiling
third_party/                Snapshots oficiais, licenças e provenance
evaluate.py                 Avaliação métrica
robustness.py               Stress test
profiling.py                Benchmark por resolução/backend
```

## Instalação

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`onnx`, `onnxruntime` e `openvino` são opcionais para o profiling, mas estão listados para permitir a comparação completa. No ambiente validado, as versões `onnx 1.18.0` e `openvino 2025.4.1` funcionaram com Python 3.13; sem esses pacotes, as linhas correspondentes ficam marcadas como `unavailable`.

## Execução

O modelo é selecionado por `--model`. Sem essa opção, o comportamento legado
é preservado: Depth Anything V2 Small.

```powershell
# Smoke da avaliação de um modelo
python evaluate.py --model midas_v21_small_256 --num-samples 10 `
  --calibration-samples 5 --output-dir outputs/smoke/evaluation/midas_v21_small_256

# Smoke de robustez
python robustness.py --model fastdepth_mobilenet_nnconv5dw_skipadd_pruned `
  --num-samples 5 --calibration-samples 5 --corruptions gaussian_noise low_light `
  --output-dir outputs/smoke/robustness/fastdepth_mobilenet_nnconv5dw_skipadd_pruned

# Profiling mínimo
python profiling.py --model midas_v21_small_256 --runs 5 --warmup 2 `
  --backends pytorch --output-dir outputs/smoke/profiling/midas_v21_small_256
```

Nomes aceitos por `--model`:

- `depth_anything_v2_small`
- `midas_v21_small_256`
- `fastdepth_mobilenet_nnconv5dw_skipadd_pruned`

Para execução completa, remova os limites de `--num-samples`/`--calibration-samples`. A calibração usa exclusivamente o split `calibration`; `validation` e `test` permanecem sem vazamento.

## Saídas

- `outputs/evaluation/<model>/`: `metrics.json`, `per_sample_metrics.csv`, `distance_metrics.csv`, `calibrator.json`, log e PNGs.
- `outputs/robustness/<model>/`: `robustness_results.json/csv`, degradação por corrupção, exemplares e `calibrator.json`.
- `outputs/profiling/<model>/`: `profile_results.json/csv`, `profiling.png` e modelos exportados em `exported/` quando o backend está disponível.

Os JSONs incluem protocolo, modelo real, seed, número de amostras, ambiente e status explícito de backends indisponíveis.

## Pesos offline e fontes oficiais

Os adapters baixam os checkpoints uma vez para `weights/` e validam o SHA-256.
Para uma instalação sem rede, coloque antes os arquivos:

```text
weights/midas_v21_small_256.pt
weights/mobilenet-nnconv5dw-skipadd-pruned.pth.tar
```

O código-fonte oficial está versionado em `third_party/`, com licenças e
proveniência em `third_party/PROVENANCE.md`. O host MIT oficial do FastDepth
estava indisponível durante a integração; por isso o adapter tenta primeiro a
URL oficial e depois um espelho do mesmo checkpoint, sempre com o mesmo hash.
