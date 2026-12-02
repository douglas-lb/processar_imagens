"""
Base do Quadro: leitura do CSV, normalização no estilo MNIST e montagem do CSV
a partir de pastas.

Formato do CSV (uma linha por dígito físico em cada condição):

    arquivo,rotulo,escritor,condicao,conjunto
    E1/ref/3/img_001.png,3,E1,ref,treino
    E5/3m/7/img_042.png,7,E5,3m,teste
    simbolos/E2/A_01.png,X,E2,ref,teste

- arquivo:  caminho da imagem, relativo à pasta onde está o CSV;
- rotulo:   0..9 para dígitos, X para símbolo que não é dígito;
- escritor: código do escritor (E1, E2, ...), nunca o nome;
- condicao: ref (1,5 m frontal), 3m, luz, angulo;
- conjunto: treino, validacao ou teste. A divisão é POR ESCRITOR
            (enunciado, seção 3.3): o mesmo escritor nunca aparece em dois
            conjuntos.

As imagens podem ser:
  (a) recortes já normalizados pela percepção (28x28, traço branco sobre
      fundo preto): são usados como estão;
  (b) recortes "crus" da câmera (traço escuro sobre fundo claro, qualquer
      tamanho): passam por `normalizar_mnist` antes de ir para a rede.

Saída de `carregar_base`: imagens float32 (N, 28, 28) em [0, 1], a mesma
escala do MNIST usada no treino (src/dados.py).
"""

import csv
import os
from pathlib import Path

import cv2
import numpy as np

CONJUNTOS = ("treino", "validacao", "teste")
ROTULO_SIMBOLO = "X"          # símbolo que não é dígito (letra ou sinal)
ROTULO_SIMBOLO_INT = -1       # símbolo usado apenas para rejeição


# ---------------------------------------------------------------------------
# Normalização no estilo MNIST
# ---------------------------------------------------------------------------

def _para_cinza(img):
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        # PNG com transparência: o fundo transparente vira branco.
        alfa = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32) * alfa + 255.0 * (1 - alfa)
        return cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def ja_esta_no_formato_mnist(cinza):
    """28x28 com fundo escuro: já veio normalizado pela percepção."""
    return cinza.shape == (28, 28) and cinza.mean() < 127


def normalizar_mnist(cinza):
    """
    Recorte cru (traço escuro, fundo claro) -> 28x28 no padrão MNIST.

    1. suaviza e binariza com Otsu, invertendo (traço branco, fundo preto);
    2. recorta a caixa justa do traço;
    3. redimensiona para que o MAIOR lado tenha 20 px, preservando a
       proporção (um "1" continua fino, não vira um quadrado);
    4. cola em um campo 28x28 com o centro de massa no centro (14, 14);
    5. escala de intensidade pixel/255, igual ao treino.
    """
    suave = cv2.GaussianBlur(cinza, (3, 3), 0)
    _, binaria = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    pontos = cv2.findNonZero(binaria)
    if pontos is None:
        return np.zeros((28, 28), np.float32)
    x, y, w, h = cv2.boundingRect(pontos)
    digito = binaria[y:y + h, x:x + w]

    escala = 20.0 / max(w, h)
    nw, nh = max(1, round(w * escala)), max(1, round(h * escala))
    # INTER_AREA ao reduzir gera bordas em tons de cinza, como no MNIST.
    digito = cv2.resize(digito, (nw, nh), interpolation=cv2.INTER_AREA)

    campo = np.zeros((28, 28), np.float32)
    m = cv2.moments(digito)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        cx, cy = nw / 2, nh / 2
    x0 = int(round(14 - cx))
    y0 = int(round(14 - cy))
    # Garante que o dígito inteiro cabe no campo (o centro de massa pode
    # empurrá-lo para fora em dígitos muito assimétricos, como o 7).
    x0 = min(max(x0, 0), 28 - nw)
    y0 = min(max(y0, 0), 28 - nh)
    campo[y0:y0 + nh, x0:x0 + nw] = digito
    return campo / 255.0


def ler_imagem_mnist(caminho):
    img = cv2.imread(str(caminho), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"não consegui ler {caminho}")
    cinza = _para_cinza(img)
    if ja_esta_no_formato_mnist(cinza):
        return cinza.astype(np.float32) / 255.0
    return normalizar_mnist(cinza)


# ---------------------------------------------------------------------------
# Leitura do CSV
# ---------------------------------------------------------------------------

def carregar_base(caminho_csv):
    """
    Lê a Base do Quadro inteira.

    Devolve um dicionário com arrays alinhados:
      x (N,28,28) float32, y (N,) int64 (-1 = símbolo),
      escritor, condicao, conjunto, arquivo (arrays de str).
    """
    caminho_csv = Path(caminho_csv)
    pasta = caminho_csv.parent
    xs, ys, escritores, condicoes, conjuntos, arquivos = [], [], [], [], [], []
    with open(caminho_csv, newline="", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            rotulo = linha["rotulo"].strip().upper()
            conjunto = linha["conjunto"].strip().lower()
            if conjunto not in CONJUNTOS:
                raise ValueError(f"conjunto inválido '{conjunto}' em {linha['arquivo']}")
            xs.append(ler_imagem_mnist(pasta / linha["arquivo"]))
            ys.append(ROTULO_SIMBOLO_INT if rotulo == ROTULO_SIMBOLO else int(rotulo))
            escritores.append(linha["escritor"].strip())
            condicoes.append(linha["condicao"].strip())
            conjuntos.append(conjunto)
            arquivos.append(linha["arquivo"])

    base = {
        "x": np.stack(xs).astype(np.float32),
        "y": np.array(ys, dtype=np.int64),
        "escritor": np.array(escritores),
        "condicao": np.array(condicoes),
        "conjunto": np.array(conjuntos),
        "arquivo": np.array(arquivos),
    }
    conferir_separacao_por_escritor(base)
    conferir_simbolos_rejeicao(base)
    return base


def conferir_separacao_por_escritor(base):
    """Falha se algum escritor aparecer em mais de um conjunto."""
    for escritor in np.unique(base["escritor"]):
        usados = set(base["conjunto"][base["escritor"] == escritor])
        if len(usados) > 1:
            raise ValueError(f"escritor {escritor} aparece em {sorted(usados)}: "
                             "a divisão precisa ser por escritor")


def conferir_simbolos_rejeicao(base):
    """Impede que símbolos sejam usados no treino das 10 classes."""
    simbolos_treino = (base["y"] < 0) & (base["conjunto"] == "treino")
    if np.any(simbolos_treino):
        arquivos = sorted(str(a) for a in base["arquivo"][simbolos_treino])
        raise ValueError(
            "símbolos não numéricos aparecem no conjunto de treino: "
            + ", ".join(arquivos)
        )


def verificar_requisitos_rejeicao(base):
    """
    Verifica os requisitos mínimos de símbolos para o teste de rejeição.

    Retorna uma lista de avisos em vez de impedir a execução, pois a base pode
    estar sendo construída durante a coleta.
    """
    simbolos = base["y"] < 0
    n_simbolos = int(simbolos.sum())
    n_escritores = int(len(np.unique(base["escritor"][simbolos])))
    avisos = []
    if n_simbolos < 50:
        avisos.append(
            f"Base tem {n_simbolos} símbolos; são necessários pelo menos 50."
        )
    if n_escritores < 3:
        avisos.append(
            f"Base tem {n_escritores} escritores de símbolos; são necessários pelo menos 3."
        )
    return avisos


def selecionar(base, conjunto=None, digitos=True, condicao=None):
    """Máscara booleana: filtra por conjunto, dígito/símbolo e condição."""
    m = np.ones(len(base["y"]), dtype=bool)
    if conjunto is not None:
        m &= base["conjunto"] == conjunto
    if digitos is True:
        m &= base["y"] >= 0
    elif digitos is False:
        m &= base["y"] < 0
    if condicao is not None:
        m &= base["condicao"] == condicao
    return m


def resumo(base):
    """Texto com contagens, para conferir a base antes dos experimentos."""
    linhas = []
    for conj in CONJUNTOS:
        m = base["conjunto"] == conj
        esc = sorted(str(e) for e in set(base["escritor"][m]))
        n_dig = int((m & (base["y"] >= 0)).sum())
        n_sim = int((m & (base["y"] < 0)).sum())
        linhas.append(f"{conj:9s}: {n_dig:4d} dígitos, {n_sim:3d} símbolos, escritores {esc}")
    por_classe = np.bincount(base["y"][base["y"] >= 0], minlength=10)
    linhas.append("por classe: " + " ".join(f"{c}:{n}" for c, n in enumerate(por_classe)))
    linhas.append("condições: " + ", ".join(
        f"{c}={int((base['condicao'] == c).sum())}" for c in np.unique(base["condicao"])))
    return "\n".join(linhas)


# ---------------------------------------------------------------------------
# Montagem do CSV a partir de pastas
# ---------------------------------------------------------------------------

EXTENSOES = {".png", ".jpg", ".jpeg", ".bmp"}


def montar_csv(pasta_base, escritores_teste, escritores_validacao, saida=None):
    """
    Gera o CSV a partir de pastas organizadas assim:

        pasta_base/<escritor>/<condicao>/<rotulo>/*.png
        ex.: base_quadro/E3/3m/7/foto_12.png      (rótulo 0..9 ou X)

    Escritores em `escritores_teste` vão para o teste, os de
    `escritores_validacao` para a validação, e todos os demais para o treino.
    """
    pasta_base = Path(pasta_base)
    saida = Path(saida) if saida else pasta_base / "base_quadro.csv"
    teste, valid = set(escritores_teste), set(escritores_validacao)
    if teste & valid:
        raise ValueError(f"escritor em teste e validação ao mesmo tempo: {teste & valid}")

    linhas = []
    for arq in sorted(pasta_base.rglob("*")):
        if arq.suffix.lower() not in EXTENSOES:
            continue
        partes = arq.relative_to(pasta_base).parts
        if len(partes) != 4:
            print(f"ignorado (fora do padrão escritor/condicao/rotulo/arquivo): {arq}")
            continue
        escritor, condicao, rotulo, _ = partes
        conjunto = "teste" if escritor in teste else "validacao" if escritor in valid else "treino"
        relativo = Path(os.path.relpath(arq, saida.parent)).as_posix()
        linhas.append([relativo, rotulo.upper(),
                       escritor, condicao, conjunto])

    with open(saida, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arquivo", "rotulo", "escritor", "condicao", "conjunto"])
        w.writerows(linhas)
    print(f"{len(linhas)} linhas -> {saida}")
    return saida


if __name__ == "__main__":
    # python -m src.base_quadro <pasta_base> --teste E5,E6 --validacao E4
    import argparse
    p = argparse.ArgumentParser(description="Monta o CSV da Base do Quadro a partir de pastas.")
    p.add_argument("pasta_base")
    p.add_argument("--teste", required=True, help="escritores de teste, ex.: E5,E6")
    p.add_argument("--validacao", required=True, help="escritores de validação, ex.: E4")
    p.add_argument("--saida", default=None)
    a = p.parse_args()
    csv_gerado = montar_csv(a.pasta_base, a.teste.split(","), a.validacao.split(","), a.saida)
    print(resumo(carregar_base(csv_gerado)))
