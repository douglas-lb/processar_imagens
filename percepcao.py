"""
Percepção: do quadro de vídeo aos recortes 28x28 no padrão MNIST.

Etapas (enunciado, seção 4.4):

    1. pré-processamento  - região de interesse (ROI), tons de cinza, redução,
                            suavização, limiarização adaptativa invertida
                            (traço branco sobre fundo preto) e morfologia;
    2. segmentação        - componentes conexos, filtros (área, altura,
                            proporção, borda, contraste), junção de fragmentos
                            e agrupamento em linhas ordenadas da esquerda para
                            a direita;
    3. normalização MNIST - recorte, engrossar o traço até a espessura típica
                            do MNIST, maior lado = 20 px preservando a
                            proporção, centro de massa no centro do 28x28,
                            escala [0, 1].

Uso:

    from percepcao import ParametrosPercepcao, perceber

    params = ParametrosPercepcao()
    resultado = perceber(quadro_bgr, params)
    resultado.recortes()      # (N, 28, 28) float32, pronto para a CNN
    resultado.linhas()        # [[Deteccao, ...], ...] uma lista por linha
"""

import json

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np


TAMANHO_MNIST = 28
LADO_DIGITO_MNIST = 20

# No MNIST o traço tem cerca de 1/7 da altura do dígito (≈ 3 px em 20 px).
# A três metros, o pincel fica com ~1/40 da altura: sem engrossar, o dígito
# chega à rede como um rabisco de meio pixel.
RAZAO_ESPESSURA_MNIST = 1.0 / 7.0


@dataclass
class ParametrosPercepcao:
    """Parâmetros ajustáveis na montagem (salvos em JSON)."""

    # ROI em coordenadas do quadro original: [x, y, largura, altura] ou None.
    roi: list = None

    # A segmentação roda numa versão reduzida da ROI (velocidade).
    largura_processamento: int = 640

    # Limiarização adaptativa: tamanho da vizinhança (ímpar) e constante C.
    # C maior = só traços bem mais escuros que a vizinhança viram tinta.
    bloco: int = 41
    c: int = 12

    # Filtros, em pixels da imagem reduzida.
    altura_min: int = 14
    altura_max_fracao: float = 0.6     # da altura da ROI
    area_min: int = 25
    proporcao_max: float = 1.6         # largura / altura acima disso = "largo"

    # Contraste mínimo do traço, como fração do brilho do fundo:
    # (fundo - traço) / fundo. Relativo para valer com a sala clara ou com a
    # webcam escurecendo a imagem. Medido nas fotos do quadro: dígitos de
    # 0,09 a 0,22; resquícios e ruído até ~0,07.
    contraste_min: float = 0.08
    # Além do mínimo absoluto: descarta o que tiver menos que esta fração do
    # contraste mediano da cena (resquício ao lado de escrita nova).
    contraste_relativo: float = 0.45

    # Uniformidade do fundo dentro da caixa (percentil 20 / mediana do que não
    # é traço). Abaixo disso, a caixa pega mão, roupa, celular ou moldura.
    fundo_min: float = 0.85

    def salvar(self, caminho):
        Path(caminho).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def carregar(cls, caminho):
        caminho = Path(caminho)
        if not caminho.exists():
            return cls()
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        campos = {k: v for k, v in dados.items() if k in cls.__dataclass_fields__}
        return cls(**campos)


@dataclass
class Deteccao:
    caixa: tuple                 # (x, y, w, h) no quadro original
    recorte: np.ndarray          # 28x28 float32 em [0, 1]
    largo: bool = False          # provavelmente dígitos encostados
    linha: int = -1
    ordem: int = -1


@dataclass
class Percepcao:
    binaria: np.ndarray          # imagem binária da ROI reduzida (depuração)
    deteccoes: list = field(default_factory=list)
    roi: tuple = (0, 0, 0, 0)

    def recortes(self):
        if not self.deteccoes:
            return np.zeros((0, TAMANHO_MNIST, TAMANHO_MNIST), np.float32)
        return np.stack([d.recorte for d in self.deteccoes]).astype(np.float32)

    def linhas(self):
        n = max((d.linha for d in self.deteccoes), default=-1) + 1
        linhas = [[] for _ in range(n)]
        for d in self.deteccoes:
            linhas[d.linha].append(d)
        for linha in linhas:
            linha.sort(key=lambda d: d.ordem)
        return linhas


# ---------------------------------------------------------------------------
# 1. Pré-processamento
# ---------------------------------------------------------------------------

def para_cinza(quadro_bgr):
    """
    Usa o MENOR dos três canais em vez da média ponderada.

    O quadro branco é claro nos três canais; o pincel preto é escuro nos três
    e o azul é escuro no vermelho e no verde. O mínimo deixa os dois pincéis
    com o mesmo contraste.
    """
    if quadro_bgr.ndim == 2:
        return quadro_bgr
    return quadro_bgr.min(axis=2)


def roi_valida(roi, altura, largura):
    if not roi:
        return 0, 0, largura, altura
    x, y, w, h = (int(v) for v in roi)
    x = min(max(x, 0), largura - 1)
    y = min(max(y, 0), altura - 1)
    w = min(max(w, 1), largura - x)
    h = min(max(h, 1), altura - y)
    return x, y, w, h


def reduzir_preservando_traco(cinza, escala):
    """
    Reduz a imagem sem perder traços finos.

    Uma redução comum (média dos pixels) mistura um traço de 1-2 px com o
    branco em volta e ele quase desaparece; a 3 m o pincel tem essa
    espessura. Antes de reduzir, aplicamos um filtro de MÍNIMO (erosão em
    tons de cinza) do tamanho do fator de redução: o traço escuro se espalha
    o suficiente para sobreviver à média.
    """
    if escala >= 1.0:
        return cinza
    k = int(round(1.0 / escala))
    if k >= 2:
        cinza = cv2.erode(cinza, np.ones((k, k), np.uint8))
    return cv2.resize(cinza, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)


def mascara_reflexos(cinza, limiar=245):
    """
    Regiões estouradas (reflexo de lâmpada ou janela), um pouco dilatadas.

    Só faz sentido quando o fundo NÃO está estourado: se a maior parte da
    imagem já é branco puro (papel muito iluminado), não há reflexo a separar.
    """
    if np.median(cinza) >= limiar - 10:
        return None
    estouro = (cinza >= limiar).astype(np.uint8)
    if not estouro.any():
        return None
    return cv2.dilate(estouro, np.ones((9, 9), np.uint8)) > 0


def binarizar(cinza, params):
    """Traço branco (255) sobre fundo preto (0)."""
    suave = cv2.GaussianBlur(cinza, (3, 3), 0)

    bloco = max(3, int(params.bloco) | 1)
    binaria = cv2.adaptiveThreshold(
        suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, bloco, int(params.c),
    )

    # A borda de um reflexo estourado é "mais escura que a vizinhança" e a
    # limiarização adaptativa a marca como tinta: apagamos essas regiões.
    reflexo = mascara_reflexos(cinza)
    if reflexo is not None:
        binaria[reflexo] = 0

    # Fechamento 2x2: emenda falhas do pincel gasto dentro do traço.
    # (Sem abertura: ela apagaria o traço de 1 px dos dígitos a 3 m. O ruído
    # de pontinhos é eliminado depois pelo filtro de área.)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return binaria


# ---------------------------------------------------------------------------
# 2. Segmentação
# ---------------------------------------------------------------------------

def _contraste(cinza_traco, cinza_fundo, rotulos, indice, x, y, w, h):
    """
    Devolve ((fundo - traço) / fundo, uniformidade).

    - traço: mediana de `cinza_traco` (reduzida com filtro de mínimo, onde o
      traço fino sobrevive) nos pixels do componente;
    - fundo: pixels da caixa (com 3 px de folga) que não são traço nem vizinhos
      dele, em `cinza_fundo` (redução comum, sem o escurecimento do filtro);
    - uniformidade = percentil 20 / mediana do fundo: num dígito o fundo é só
      quadro branco (≈ 1); na borda de uma mão ou de um celular, parte do
      fundo é escura (bem < 1). Por ser relativa à própria caixa, não depende
      da iluminação variar ao longo do quadro.
    """
    H, W = rotulos.shape
    x0, y0 = max(0, x - 3), max(0, y - 3)
    x1, y1 = min(W, x + w + 3), min(H, y + h + 3)
    mascara = rotulos[y0:y1, x0:x1] == indice
    if not mascara.any():
        return 0.0, 0.0
    perto = cv2.dilate(mascara.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    resto = cinza_fundo[y0:y1, x0:x1][~perto]
    if resto.size < 5:
        return 0.0, 0.0
    fundo = float(np.median(resto))
    traco = float(np.median(cinza_traco[y0:y1, x0:x1][mascara]))
    contraste = (fundo - traco) / max(fundo, 1.0)
    return contraste, float(np.percentile(resto, 20)) / max(fundo, 1.0)


def _juntar(a, b):
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    return (x1, y1, x2 - x1, y2 - y1)


def _devem_juntar(a, b):
    """
    Fragmentos do mesmo dígito: um sobre o outro (muita sobreposição
    horizontal) e perto na vertical. Ex.: a barra de cima do 5, o "chapéu"
    do 7, o traço do 4 que não encostou.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    sobre_x = min(ax + aw, bx + bw) - max(ax, bx)
    if sobre_x <= 0:
        return False
    if sobre_x < 0.5 * min(aw, bw):
        return False
    vao_y = max(ay, by) - min(ay + ah, by + bh)       # negativo = se sobrepõem
    return vao_y <= 0.25 * max(ah, bh)


def segmentar(binaria, cinza, params, cinza_fundo=None):
    """
    cinza:       ROI reduzida com filtro de mínimo (a mesma da binarização);
    cinza_fundo: ROI reduzida do jeito comum (para medir o fundo).

    Devolve uma lista de (caixa, [índices dos componentes], largo) na imagem
    reduzida.
    """
    altura, largura = binaria.shape
    if cinza_fundo is None:
        cinza_fundo = cinza
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)

    # Candidatos: tudo que tem um mínimo de tinta, contraste e não toca a borda.
    grupos = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < max(4, params.area_min // 3):
            continue
        if x <= 0 or y <= 0 or x + w >= largura or y + h >= altura:
            continue
        contraste, uniformidade = _contraste(cinza, cinza_fundo, rotulos, i, x, y, w, h)
        if contraste < params.contraste_min:
            continue
        # Em volta do traço tem que haver quadro branco; senão é borda de
        # mão, braço, roupa, celular ou da moldura do quadro.
        if uniformidade < params.fundo_min:
            continue
        grupos.append([(int(x), int(y), int(w), int(h)), [i], int(area), contraste])

    # Contraste relativo, medido só entre componentes do tamanho de um dígito.
    grandes = [g[3] for g in grupos if g[0][3] >= params.altura_min]
    if len(grandes) >= 3:
        corte = params.contraste_relativo * float(np.median(grandes))
        grupos = [g for g in grupos if g[3] >= corte]
    grupos = [g[:3] for g in grupos]

    # Junção de fragmentos (repete até estabilizar).
    mudou = True
    while mudou:
        mudou = False
        for i in range(len(grupos)):
            for j in range(i + 1, len(grupos)):
                if _devem_juntar(grupos[i][0], grupos[j][0]):
                    grupos[i][0] = _juntar(grupos[i][0], grupos[j][0])
                    grupos[i][1] += grupos[j][1]
                    grupos[i][2] += grupos[j][2]
                    del grupos[j]
                    mudou = True
                    break
            if mudou:
                break

    altura_max = params.altura_max_fracao * altura
    candidatos = []
    for caixa, indices, area in grupos:
        x, y, w, h = caixa
        if h < params.altura_min or h > altura_max or area < params.area_min:
            continue
        # Mancha sólida (mão, apagador, reflexo escuro): tinta demais na caixa.
        if w > 0.4 * h and area > 0.65 * w * h:
            continue
        # Faixa muito larga (risco horizontal, borda de reflexo, moldura):
        # nem dois dígitos encostados chegam a 3x a altura.
        if w > 3.0 * h:
            continue
        largo = w > params.proporcao_max * h
        candidatos.append((caixa, indices, largo))

    # Descarta "pontinhos" muito menores que os dígitos típicos da cena.
    if len(candidatos) >= 3:
        mediana_h = float(np.median([c[0][3] for c in candidatos]))
        candidatos = [c for c in candidatos if c[0][3] >= 0.4 * mediana_h]

    return candidatos, rotulos


def agrupar_linhas(caixas):
    """
    Agrupa as caixas em linhas pelo centro vertical e ordena cada linha da
    esquerda para a direita. Devolve [(linha, ordem)] alinhado com `caixas`.
    """
    if not caixas:
        return []

    mediana_h = float(np.median([c[3] for c in caixas]))
    tolerancia = 0.6 * mediana_h
    ordem_y = sorted(range(len(caixas)), key=lambda i: caixas[i][1] + caixas[i][3] / 2)

    linhas = []          # cada linha: [centro_médio, [índices]]
    for i in ordem_y:
        cy = caixas[i][1] + caixas[i][3] / 2
        if linhas and abs(cy - linhas[-1][0]) <= tolerancia:
            linhas[-1][1].append(i)
            centros = [caixas[k][1] + caixas[k][3] / 2 for k in linhas[-1][1]]
            linhas[-1][0] = float(np.mean(centros))
        else:
            linhas.append([cy, [i]])

    resultado = [None] * len(caixas)
    for numero_linha, (_, indices) in enumerate(linhas):
        for ordem, i in enumerate(sorted(indices, key=lambda k: caixas[k][0])):
            resultado[i] = (numero_linha, ordem)
    return resultado


# ---------------------------------------------------------------------------
# 3. Normalização no estilo MNIST
# ---------------------------------------------------------------------------

def _espessura_traco(mascara):
    """Espessura média do traço = 2 x média da distância ao fundo no esqueleto
    aproximado (pixels com distância máxima local)."""
    dist = cv2.distanceTransform(mascara, cv2.DIST_L2, 3)
    if dist.max() <= 0:
        return 1.0
    maximo_local = cv2.dilate(dist, np.ones((3, 3), np.uint8))
    crista = (dist > 0) & (dist >= maximo_local)
    return float(2.0 * np.mean(dist[crista])) if crista.any() else 1.0


def centralizar_mnist(tinta):
    """
    tinta: float32 [0, 1], traço claro sobre fundo 0, já recortado.

    Maior lado = 20 px preservando a proporção (um 1 continua fino) e centro
    de massa no centro (14, 14) de um campo 28x28. Mesmo procedimento de
    redes_pytorch/src/base_quadro.normalizar_mnist.
    """
    pontos = cv2.findNonZero((tinta > 0.05).astype(np.uint8))
    if pontos is None:
        return np.zeros((TAMANHO_MNIST, TAMANHO_MNIST), np.float32)
    x, y, w, h = cv2.boundingRect(pontos)
    tinta = tinta[y:y + h, x:x + w]

    escala = LADO_DIGITO_MNIST / max(w, h)
    nw, nh = max(1, round(w * escala)), max(1, round(h * escala))
    digito = cv2.resize(tinta, (nw, nh), interpolation=cv2.INTER_AREA)

    m = cv2.moments(digito)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        cx, cy = nw / 2, nh / 2
    x0 = min(max(int(round(14 - cx)), 0), TAMANHO_MNIST - nw)
    y0 = min(max(int(round(14 - cy)), 0), TAMANHO_MNIST - nh)

    campo = np.zeros((TAMANHO_MNIST, TAMANHO_MNIST), np.float32)
    campo[y0:y0 + nh, x0:x0 + nw] = digito
    return np.clip(campo, 0.0, 1.0)


def normalizar(cinza_roi, mascara_roi, folga=3):
    """
    cinza_roi:   recorte em tons de cinza (resolução original) da caixa.
    mascara_roi: máscara do dígito no mesmo tamanho (só os componentes dele,
                 sem pedaços dos vizinhos).
    folga:       quanto a máscara é dilatada para não cortar a borda do traço
                 (maior quando a máscara veio de uma imagem reduzida).

    1. intensidade da tinta = quanto o pixel é mais escuro que o fundo,
       escalada para [0, 1] (traço branco, fundo preto, como no MNIST);
    2. engrossa o traço até ~1/7 da altura (espessura do MNIST);
    3. centraliza no 28x28.
    """
    cinza = cinza_roi.astype(np.float32)
    mascara = mascara_roi > 0
    if not mascara.any():
        return np.zeros((TAMANHO_MNIST, TAMANHO_MNIST), np.float32)

    fundo = float(np.median(cinza[~mascara])) if (~mascara).any() else 255.0
    traco = float(np.percentile(cinza[mascara], 10))
    faixa = max(fundo - traco, 1.0)
    tinta = np.clip((fundo - cinza) / faixa, 0.0, 1.0)

    # Só a tinta do próprio dígito (máscara levemente dilatada para manter a
    # borda suave do traço).
    folga = max(3, int(folga) | 1)
    zona = cv2.dilate(mascara.astype(np.uint8), np.ones((folga, folga), np.uint8)) > 0
    tinta[~zona] = 0.0

    # Espessura medida na resolução original (a máscara veio da imagem
    # reduzida e é mais grossa que o traço de verdade).
    traco_real = (tinta > 0.5).astype(np.uint8)
    if not traco_real.any():
        traco_real = mascara.astype(np.uint8)
    _, _, w, h = cv2.boundingRect(traco_real)
    espessura = _espessura_traco(traco_real)
    alvo = RAZAO_ESPESSURA_MNIST * max(h, w)
    falta = int(round(alvo - espessura))
    if falta >= 2:
        nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (falta, falta))
        # Dilatação em tons de cinza: a tinta "espalha" sem perder a borda suave.
        margem = falta
        tinta = cv2.copyMakeBorder(tinta, margem, margem, margem, margem,
                                   cv2.BORDER_CONSTANT, value=0)
        tinta = cv2.dilate(tinta, nucleo)

    return centralizar_mnist(tinta)


# ---------------------------------------------------------------------------
# Tudo junto
# ---------------------------------------------------------------------------

def perceber(quadro_bgr, params):
    altura, largura = quadro_bgr.shape[:2]
    rx, ry, rw, rh = roi_valida(params.roi, altura, largura)

    cinza_cheio = para_cinza(quadro_bgr[ry:ry + rh, rx:rx + rw])

    escala = min(1.0, params.largura_processamento / float(rw))
    cinza = reduzir_preservando_traco(cinza_cheio, escala)
    if escala < 1.0:
        cinza_fundo = cv2.resize(cinza_cheio, (cinza.shape[1], cinza.shape[0]),
                                 interpolation=cv2.INTER_AREA)
    else:
        cinza_fundo = cinza

    binaria = binarizar(cinza, params)
    candidatos, rotulos = segmentar(binaria, cinza, params, cinza_fundo)

    caixas = [c[0] for c in candidatos]
    posicoes = agrupar_linhas(caixas)

    deteccoes = []
    for (caixa, indices, largo), (linha, ordem) in zip(candidatos, posicoes):
        x, y, w, h = caixa
        mascara_red = np.isin(rotulos[y:y + h, x:x + w], indices).astype(np.uint8)

        # Volta para a resolução original para normalizar com mais detalhe.
        X0 = int(np.floor(x / escala))
        Y0 = int(np.floor(y / escala))
        X1 = min(rw, int(np.ceil((x + w) / escala)))
        Y1 = min(rh, int(np.ceil((y + h) / escala)))
        mascara_caixa = cv2.resize(mascara_red, (X1 - X0, Y1 - Y0),
                                   interpolation=cv2.INTER_NEAREST)

        # Margem ao redor da caixa: garante pixels de fundo para estimar o
        # branco do quadro (essencial no "1", cuja caixa é quase só traço).
        m = max(4, int(0.15 * (Y1 - Y0)))
        A0, B0 = max(0, X0 - m), max(0, Y0 - m)
        A1, B1 = min(rw, X1 + m), min(rh, Y1 + m)
        cinza_caixa = cinza_cheio[B0:B1, A0:A1]
        mascara = np.zeros_like(cinza_caixa, dtype=np.uint8)
        mascara[Y0 - B0:Y1 - B0, X0 - A0:X1 - A0] = mascara_caixa

        deteccoes.append(Deteccao(
            caixa=(rx + X0, ry + Y0, X1 - X0, Y1 - Y0),
            recorte=normalizar(cinza_caixa, mascara, folga=int(round(2 / escala)) + 1),
            largo=largo,
            linha=linha,
            ordem=ordem,
        ))

    deteccoes.sort(key=lambda d: (d.linha, d.ordem))
    return Percepcao(binaria=binaria, deteccoes=deteccoes, roi=(rx, ry, rw, rh))
