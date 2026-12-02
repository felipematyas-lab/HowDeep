# Desvio de obstáculos com estimativa de profundidade

Imagem RGB → modelo de profundidade → **comando `(v, w)`**.

```
vídeo/imagem ──► depth_models.py ──► profundidade (m) ──► avoid.py ──► v, w
                    (MiDaS/DA2)                               └─► send_command()
```

## Arquivos

| Arquivo | O que faz |
|---|---|
| `avoid.py` | **O controlador**. `Avoider.step(depth) -> Command(v, w, action)` |
| `depth_models.py` | `load_model("midas" \| "depth_anything")` → `.predict(rgb)` em metros |
| `run.py` | Executa: vídeo, imagem ou pasta; janela com visualização; grava vídeo |
| `calibrate.py` | Gera o calibrador métrico para MiDaS / Depth Anything (uma vez) |
| `eval_tum.py` | Avalia numa sequência do TUM RGB-D: modelo × Kinect, vídeo, CSV, gráfico |
| `eval_hammer.py`, `hammer_data.py` | O mesmo, para o HAMMER (HuggingFace, só RGB + profundidade de sensor industrial) |
| `eval_tartanair.py`, `tartanair_data.py` | O mesmo, para uma trajetória do TartanAir (simulador, verdade exata) |
| `align.py` | Diagnóstico (`--align`): alinha o modelo à verdade por quadro, separa erro de calibração de erro de forma |
| `eval_common.py` | Parte comum (argumentos, vídeo, CSV, resumo, gráfico) dos avaliadores HAMMER/TartanAir |
| `test_avoid.py`, `test_eval_*.py`, `test_setores_align.py` | Testes: decisões, malha fechada, leitura/métricas do TUM |


### Usar MiDaS ou Depth Anything (PyTorch)

Esses modelos dão profundidade *relativa*, então precisam de um calibrador afim:

```bash
python calibrate.py --model midas --depth-project ../DepthEstimation   # uma vez
python run.py --source 0 --model midas --depth-project ../DepthEstimation
```

## Como o controlador decide

1. Pega uma **faixa horizontal** da imagem (30%–60% da altura): ignora o chão e o teto.
2. Divide em 7 setores; distância do setor = percentil 10 da profundidade (robusto a ruído).
3. Para cada rumo (centro de cada setor) calcula o **espaço livre**: distância até o primeiro
   obstáculo a menos de `half_width` da linha do rumo (largura do robô + folga).
4. Vai para o rumo livre (> `clear_dist`) mais próximo da frente (ou de `goal_bearing`, opcional),
   com histerese para não ziguezaguear. Velocidade cai a zero quando o espaço livre chega a
   `stop_dist`; parado, o robô gira no lugar para o lado mais aberto.
5. Profundidade inválida (NaN) conta como obstáculo.

Todos os parâmetros estão em `Params` (`avoid.py`) e viram flags em `run.py`
(`--clear-dist 1.5 --half-width 0.25 --hfov-deg 70 ...`). **Ajuste `--hfov-deg` ao campo de
visão da sua câmera e `half_width` à largura do robô** (0,12 m de meia largura + ~0,18 m de folga).

## Avaliar com um vídeo do TUM RGB-D

1. Na [página de download do TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) baixe **uma** sequência
   `.tgz` e extraia. Sugestões: `fr2/pioneer_360` (0,73 GB) ou `fr2/pioneer_slam` (1,8 GB), gravadas com o
   Kinect num robô Pioneer;
2. Rode (dentro de `ObstacleAvoidance/`):

```bash
python eval_tum.py --seq rgbd_dataset_freiburg2_pioneer_360 --model fastdepth --out resultados
```

Saída em `resultados/<sequência>_<modelo>/`:

| Arquivo | O que é |
|---|---|
| `video.mp4` | `[RGB + decisão do modelo \| profundidade do modelo \| profundidade do Kinect]`; a faixa no topo fica **vermelha** quando o sensor vê obstáculo à frente e o modelo não. Os **três painéis** mostram a mesma faixa (ROI), as divisórias dos setores e uma caixa por setor com a distância usada pelo controlador (verde livre, amarelo < `clear_dist`, vermelho < `stop_dist`, contorno branco = setor escolhido) |
| `front_distance.png` | espaço livre à frente ao longo do tempo, modelo × Kinect (traços pretos = modelo perdeu obstáculo) |
| `frames.csv` | uma linha por quadro: decisões, distâncias, status, AbsRel e, por setor `i` (0 = esquerda): `gt_s<i>` e `mdl_s<i>` (distância do setor, igual à caixa do vídeo), `gt_valid_s<i>` (fração de pixels com medida do sensor na faixa daquele setor; buraco do sensor vira `max_range`, então valor baixo = setor suspeito) e `gt_target_sector` / `mdl_target_sector` (-1 = nenhum livre) |
| `summary.json` | as métricas abaixo |

Métricas principais do `summary.json` (definições completas dentro do arquivo):

- `missed_obstacle_pct`: dos quadros em que o Kinect vê obstáculo à frente, % em que o modelo viu livre (**o erro perigoso**).
- `missed_critical_pct`: o mesmo, para obstáculo a menos de `stop_dist` (o modelo não pararia).
- `false_alarm_pct`: % de quadros livres em que o modelo inventou obstáculo (robô para à toa).
- `same_action_group_pct`: % de quadros com o mesmo tipo de ação (seguir / virar / parar).
- `median_pred_over_gt`: viés de escala. Abaixo de 1 = o modelo subestima a distância.
- `absrel_0.5_4m`, `delta1_0.5_4m`: erro de profundidade na faixa em que o Kinect é confiável.

**`--align` (diagnóstico, só para análise):** alinha a saída do modelo à verdade quadro a quadro
(MiDaS/Depth Anything: `1/verdade ≈ s·saída + b`) e acrescenta ao CSV/resumo
`align_scale`, `align_shift`, `absrel_aligned`, `delta1_aligned`.
Leitura: `absrel_aligned` **baixo** com `absrel` alto = a forma está boa e o problema é escala/deslocamento
(calibração); `absrel_aligned` **alto** = o modelo não tem boa informação de profundidade nesse ambiente.
Se o `align_scale` ajustado varia muito entre quadros/cenas, nenhum calibrador único resolve. O robô real
não tem a verdade, então isto não é um método de navegação.

Cuidados: a "verdade" é a profundidade do Kinect, **não um rótulo de obstáculo**; o chão, se aparecer na
faixa, entra nos dois lados. Quadros em que a faixa tem mais de 30% de buracos do Kinect são excluídos
(`--min-valid`) e contados em `frames_excluded_gt_invalid`; como obstáculos muito perto também geram buracos.


## Avaliar com o HAMMER (versão HuggingFace)

Para o zip `HAMMER.zip` de [Ruicheng/monocular-geometry-evaluation](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation)
(formato do MoGe). Extraia e rode:

```bash
unzip HAMMER.zip
python eval_hammer.py --data HAMMER --model fastdepth --out resultados
```

## Avaliar com o TartanAir

Baixe **uma** trajetória com o script oficial ([`tartanair_tools`](https://github.com/castacks/tartanair_tools):
`download_training.py --rgb --depth --only-left --only-easy --unzip`, ou as amostras do site). Depois:

```bash
python eval_tartanair.py --seq tartanair/abandonedfactory/Easy/P000 --model fastdepth --out resultados
```

`--seq` aceita a pasta da trajetória (a que tem `image_left/` e `depth_left/`) ou uma pasta acima, se só houver
uma trajetória embaixo. Se houver várias, ele lista as opções.


## Limitações

- **Compressão de faixa (observada em dados reais, HAMMER e TartanAir):** MiDaS e Depth Anything
  calibrados no NYU tendem a devolver ~1,5–2,7 m na frente quase independentemente da distância real
  (0,2 m ou 10 m). Cenas mais curtas que o NYU saem superestimadas (×2–3 no HAMMER), cenas mais longas saem
  subestimadas (×0,5 numa trajetória externa do TartanAir). A ordem/variação da profundidade é bem
  acompanhada (correlação ~0,8), mas os metros absolutos não valem fora de um ambiente parecido com o do
  calibrador.

-