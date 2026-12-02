"""Desvio de obstáculos reativo a partir de um mapa de profundidade em metros.


1. Pega uma faixa horizontal da imagem de profundidade.
2. Divide a faixa em N setores verticais (esquerda -> direita).
3. A distância de cada setor é um percentil baixo.
4. Para cada rumo candidato (o centro de cada setor) calcula o "comprimento livre":
   a distância até o primeiro obstáculo que cai a menos de `half_width` da linha
   do rumo (largura do robô + folga). Rumo livre = comprimento livre > clear_dist.
5. Escolhe o rumo livre mais próximo da direção desejada (frente, ou o objetivo) e
   gira para ele. A velocidade cai linearmente até zero conforme o comprimento
   livre se aproxima de stop_dist.

Convenção do comando (igual ao ROS):  v > 0 = frente (m/s);  w > 0 = girar
para a ESQUERDA (rad/s).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Params:
    # --- câmera / faixa da imagem ---------------------------------------
    hfov_deg: float = 65.0      # campo de visão horizontal da câmera
    band_top: float = 0.30      # faixa de linhas usada (fração da altura)
    band_bottom: float = 0.60   # evita o chão (embaixo) e o teto (em cima)
    n_sectors: int = 7
    percentile: float = 10.0    # percentil da distância dentro de cada setor
    max_range: float = 10.0
    # --- distâncias (m) --------------------------------------------------
    half_width: float = 0.30    # meia largura do robô + folga ~0.15-0.2 m
    stop_dist: float = 0.45     # comprimento livre menor que isso: para e gira no lugar
    clear_dist: float = 1.20    # rumo com obstáculo mais perto que isso não é "livre"
    # --- velocidades -----------------------------------------------------
    v_max: float = 0.30         # m/s
    w_max: float = 1.00         # rad/s
    turn_gain: float = 1.5      # w = turn_gain * ângulo_alvo (rad)
    # --- estabilidade ----------------------------------------------------
    smoothing: float = 0.5      # EMA nas distâncias (0 = sem suavização)
    hysteresis_rad: float = 0.20  # penalidade por trocar de lado (evita zigue-zague)


@dataclass
class Command:
    v: float                    # m/s
    w: float                    # rad/s (+ = esquerda)
    action: str                 # FORWARD | LEFT | RIGHT | STOP_LEFT | STOP_RIGHT | STOP
    sector_dist: np.ndarray = field(repr=False)   # distância por setor (m)
    front_dist: float = 0.0
    target_sector: int | None = None


class Avoider:
    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self._smooth: np.ndarray | None = None
        self._side = 0   # último lado escolhido: -1 esquerda, +1 direita (na imagem)

    def reset(self) -> None:
        self._smooth = None
        self._side = 0

    def sector_angles(self, width: int) -> np.ndarray:
        """Ângulo (rad) do centro de cada setor; negativo = esquerda na imagem."""
        fx = (width / 2) / np.tan(np.deg2rad(self.p.hfov_deg) / 2)
        edges = np.linspace(0, width, self.p.n_sectors + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        return np.arctan((centers - width / 2) / fx)

    def sector_distances(self, depth: np.ndarray) -> np.ndarray:
        """Distância (m) por setor a partir do mapa de profundidade HxW em metros."""
        p = self.p
        h, w = depth.shape
        band = depth[int(h * p.band_top): max(int(h * p.band_bottom), int(h * p.band_top) + 1)]
        band = np.nan_to_num(band, nan=0.0, posinf=p.max_range, neginf=0.0)  # inválido = perto
        edges = np.linspace(0, w, p.n_sectors + 1).astype(int)
        out = np.empty(p.n_sectors, dtype=np.float32)
        for i in range(p.n_sectors):
            out[i] = np.percentile(band[:, edges[i]:edges[i + 1]], p.percentile)
        return np.clip(out, 0.0, p.max_range)

    def step(self, depth: np.ndarray, goal_bearing: float = 0.0) -> Command:
        """Calcula o comando para um frame.

        goal_bearing: direção desejada em rad (0 = seguir em frente, + = direita
        na imagem). Pode ser o rumo até um objetivo; por padrão só "ir em frente".
        """
        p = self.p
        d = self.sector_distances(depth)
        if self._smooth is None or p.smoothing <= 0:
            self._smooth = d
        else:
            self._smooth = p.smoothing * self._smooth + (1 - p.smoothing) * d
        d = self._smooth
        angles = self.sector_angles(depth.shape[1])
        n = p.n_sectors
        c = n // 2

        # comprimento livre de cada rumo candidato k (centro do setor k):
        # obstáculo j atrapalha se estiver à frente e a < half_width da linha do rumo
        rho = d / np.cos(angles)                          # distância radial do setor j
        delta = angles[None, :] - angles[:, None]         # [k, j]
        along = rho[None, :] * np.cos(delta)
        across = rho[None, :] * np.abs(np.sin(delta))
        hit = (across < p.half_width) & (along >= 0)
        free_len = np.where(hit, along, p.max_range).min(axis=1)
        free = free_len > p.clear_dist
        front = float(free_len[c])

        # --- escolha da direção -----------------------------------------
        if free.any():
            cost = np.abs(angles - goal_bearing)
            if self._side != 0:
                switches = (np.sign(angles) != 0) & (np.sign(angles) != self._side)
                cost = cost + p.hysteresis_rad * switches
            cost = np.where(free, cost, np.inf)
            target = int(np.argmin(cost))
        else:
            target = int(np.argmax(free_len + 0.1 * d))  # nada livre: o rumo mais aberto (desempata pelo setor)

        a = float(angles[target])                    # + = direita na imagem
        self._side = int(np.sign(a)) if abs(a) > 1e-6 else 0

        # --- velocidades -------------------------------------------------
        w = float(np.clip(-p.turn_gain * a, -p.w_max, p.w_max))   # + = esquerda
        room = min(front, float(free_len[target]))   # espaço à frente E no rumo escolhido
        v = p.v_max * float(np.clip((room - p.stop_dist) / (p.clear_dist - p.stop_dist), 0, 1))
        v *= max(0.0, 1.0 - abs(a) / np.deg2rad(60))              # curva fechada = devagar
        if v == 0.0 and abs(w) < 0.3:                # parado: gire de verdade
            w = 0.6 * p.w_max * (1 if a <= 0 else -1)

        if v == 0.0:
            action = "STOP_LEFT" if w > 0 else "STOP_RIGHT"
        elif abs(w) < 0.1:
            action = "FORWARD"
        else:
            action = "LEFT" if w > 0 else "RIGHT"
        return Command(v=v, w=w, action=action, sector_dist=d.copy(),
                       front_dist=front, target_sector=target)
