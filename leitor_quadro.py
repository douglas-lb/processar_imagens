"""
Leitor de sequências de dígitos no quadro branco, em tempo real.

Uso:

    python leitor_quadro.py                     # câmera 0
    python leitor_quadro.py --camera 1          # outra câmera
    python leitor_quadro.py --video aula.mp4    # vídeo gravado (mesmo código)
    python leitor_quadro.py --imagem foto.jpg   # uma foto (para testar)
    python leitor_quadro.py --imagem foto.jpg --teste saida.png
                                                # sem janela: imprime a leitura
                                                # e salva a imagem anotada

Ciclo por quadro (enunciado, seção 3.2):

    captura -> percepção (percepcao.py) -> CNN em um único lote
            -> decisão (regra de Chow) -> exibição

Teclas:
    r       marcar a região do quadro (ROI) com o mouse; Enter confirma
    x       voltar a usar a imagem inteira
    d       modo depuração (imagem binarizada + recortes 28x28)
    + / -   limiarização mais / menos exigente (constante C)
    ] / [   contraste mínimo maior / menor (ignora resquícios de escrita)
    espaço  pausar / continuar
    s       salvar o quadro anotado em capturas/
    q, Esc  sair

Os ajustes (ROI, C, contraste) ficam salvos em config_leitor.json.

Textos da janela sem acento: as fontes do OpenCV não têm esses caracteres.
"""

import argparse
import sys
import time

from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from percepcao import ParametrosPercepcao, perceber


PASTA = Path(__file__).resolve().parent
CONFIG_PADRAO = PASTA / "config_leitor.json"
PASTA_CAPTURAS = PASTA / "capturas"

# Regra de Chow com os custos da Tabela 3 do enunciado:
#   acerto = +1, rejeição = 0, erro = -1
#   => custo do erro  λe = 1 - (-1) = 2,  custo da rejeição λr = 1 - 0 = 1
#   anunciar c* se P(c*|x) >= 1 - λr/λe = 0,5
LIMIAR_CHOW = 0.5

# A leitura exibida só muda quando a mesma leitura aparece em pelo menos
# VOTOS_MINIMOS dos últimos JANELA_ESTABILIDADE quadros (evita "piscar").
JANELA_ESTABILIDADE = 7
VOTOS_MINIMOS = 4

LARGURA_MAXIMA = 1280

TITULO = "Leitor do quadro"
TITULO_BINARIA = "Depuracao - binaria"
TITULO_RECORTES = "Depuracao - recortes 28x28"

FONTE = cv2.FONT_HERSHEY_SIMPLEX
VERDE = (0, 200, 0)
VERMELHO = (0, 0, 230)
AZUL = (255, 160, 0)
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)


# ---------------------------------------------------------------------------
# Fontes de imagem: câmera, vídeo ou foto, com a mesma interface
# ---------------------------------------------------------------------------

def reduzir(quadro):
    h, w = quadro.shape[:2]
    if w <= LARGURA_MAXIMA:
        return quadro
    f = LARGURA_MAXIMA / w
    return cv2.resize(quadro, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


class Fonte:
    def __init__(self, argumentos):
        self.imagem = None
        self.captura = None
        self.ao_vivo = False

        if argumentos.imagem:
            imagem = cv2.imread(str(argumentos.imagem))
            if imagem is None:
                raise RuntimeError(f"não foi possível ler a imagem {argumentos.imagem}")
            self.imagem = reduzir(imagem)
            self.descricao = f"imagem {Path(argumentos.imagem).name}"
            return

        if argumentos.video:
            self.captura = cv2.VideoCapture(str(argumentos.video))
            self.descricao = f"video {Path(argumentos.video).name}"
        else:
            self.ao_vivo = True
            self.captura = self._abrir_camera(argumentos.camera)
            self.descricao = f"camera {argumentos.camera}"

        if self.captura is None or not self.captura.isOpened():
            raise RuntimeError(f"não foi possível abrir: {self.descricao}")

    @staticmethod
    def _abrir_camera(indice):
        # No Windows, o DirectShow abre a câmera bem mais rápido.
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            captura = cv2.VideoCapture(indice, backend)
            if not captura.isOpened():
                captura.release()
                continue
            captura.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            captura.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, _ = captura.read()
            if ok:
                return captura
            captura.release()
        return None

    def ler(self):
        if self.imagem is not None:
            return self.imagem.copy()
        ok, quadro = self.captura.read()
        return reduzir(quadro) if ok and quadro is not None else None

    def fechar(self):
        if self.captura is not None:
            self.captura.release()


# ---------------------------------------------------------------------------
# Reconhecimento + decisão
# ---------------------------------------------------------------------------

def classificar(modelo, percepcao, limiar):
    """
    Classifica TODOS os recortes do quadro em um único lote.
    Devolve, para cada detecção, (rotulo_ou_None, confianca).
    """
    recortes = percepcao.recortes()
    if len(recortes) == 0:
        return []
    p = modelo.prever_lote(recortes)
    decisoes = []
    for det, probs in zip(percepcao.deteccoes, p):
        c = int(np.argmax(probs))
        conf = float(probs[c])
        # Dígitos encostados (caixa larga demais) não são anunciados.
        if det.largo or conf < limiar:
            decisoes.append((None, conf))
        else:
            decisoes.append((c, conf))
    return decisoes


def leitura_das_linhas(percepcao, decisoes):
    """Texto de cada linha, ex.: ('0 1 2 ? 4', '9 8')."""
    por_linha = {}
    for det, (rotulo, _) in zip(percepcao.deteccoes, decisoes):
        por_linha.setdefault(det.linha, []).append(
            (det.ordem, "?" if rotulo is None else str(rotulo)))
    return tuple(" ".join(s for _, s in sorted(itens))
                 for _, itens in sorted(por_linha.items()))


class Estabilizador:
    """Mostra a leitura que mais apareceu nos últimos quadros."""

    def __init__(self):
        self.historico = deque(maxlen=JANELA_ESTABILIDADE)
        self.atual = ()

    def atualizar(self, leitura):
        self.historico.append(leitura)
        mais_comum, votos = Counter(self.historico).most_common(1)[0]
        if votos >= VOTOS_MINIMOS:
            self.atual = mais_comum
        return self.atual


# ---------------------------------------------------------------------------
# Desenho
# ---------------------------------------------------------------------------

def escrever(img, texto, pos, escala, cor, esp=2):
    cv2.putText(img, texto, pos, FONTE, escala, PRETO, esp + 3, cv2.LINE_AA)
    cv2.putText(img, texto, pos, FONTE, escala, cor, esp, cv2.LINE_AA)


def desenhar(quadro, percepcao, decisoes, leitura, info):
    rx, ry, rw, rh = percepcao.roi
    cv2.rectangle(quadro, (rx, ry), (rx + rw - 1, ry + rh - 1), AZUL, 1)

    for det, (rotulo, conf) in zip(percepcao.deteccoes, decisoes):
        x, y, w, h = det.caixa
        cor = VERDE if rotulo is not None else VERMELHO
        cv2.rectangle(quadro, (x, y), (x + w, y + h), cor, 2)
        texto = f"{rotulo} {conf * 100:.0f}%" if rotulo is not None else "?"
        escrever(quadro, texto, (x, max(14, y - 6)), 0.55, cor, 1)

    escrever(quadro, info, (10, 22), 0.5, BRANCO, 1)
    escrever(quadro, "r:ROI x:sem ROI d:depuracao +/-:C [/]:contraste espaco:pausa s:salvar q:sair",
             (10, 44), 0.45, BRANCO, 1)


def mosaico(percepcao, decisoes, lado=84, colunas=10):
    """Recortes 28x28 que entram na CNN, com o rótulo decidido embaixo."""
    n = len(percepcao.deteccoes)
    if n == 0:
        return np.zeros((lado + 22, lado * 4, 3), np.uint8)
    linhas = int(np.ceil(n / colunas))
    tela = np.zeros((linhas * (lado + 22), min(n, colunas) * lado, 3), np.uint8)
    for i, (det, (rotulo, conf)) in enumerate(zip(percepcao.deteccoes, decisoes)):
        r, c = divmod(i, colunas)
        img = cv2.resize((det.recorte * 255).astype(np.uint8), (lado, lado),
                         interpolation=cv2.INTER_NEAREST)
        y, x = r * (lado + 22), c * lado
        tela[y:y + lado, x:x + lado] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tela, (x, y), (x + lado - 1, y + lado - 1), (80, 80, 80), 1)
        texto = f"{rotulo} {conf:.2f}" if rotulo is not None else f"? {conf:.2f}"
        cor = VERDE if rotulo is not None else VERMELHO
        cv2.putText(tela, texto, (x + 4, y + lado + 16), FONTE, 0.5, cor, 1, cv2.LINE_AA)
    return tela


# ---------------------------------------------------------------------------
# Programa
# ---------------------------------------------------------------------------

def processar(quadro, modelo, params, limiar):
    t0 = time.perf_counter()
    percepcao = perceber(quadro, params)
    t1 = time.perf_counter()
    decisoes = classificar(modelo, percepcao, limiar)
    t2 = time.perf_counter()
    return percepcao, decisoes, (t1 - t0) * 1000, (t2 - t1) * 1000


def modo_teste(argumentos, modelo, params):
    """Processa uma única imagem sem abrir janelas (útil para conferir)."""
    quadro = Fonte(argumentos).ler()
    percepcao, decisoes, ms_p, ms_c = processar(quadro, modelo, params, argumentos.limiar)
    leitura = leitura_das_linhas(percepcao, decisoes)
    print(f"{len(percepcao.deteccoes)} detecções | percepção {ms_p:.1f} ms | CNN {ms_c:.1f} ms")
    for i, texto in enumerate(leitura):
        print(f"Linha {i + 1}: {texto}")
    saida = Path(argumentos.teste)
    desenhar(quadro, percepcao, decisoes, leitura, f"{len(percepcao.deteccoes)} digitos")
    cv2.imwrite(str(saida), quadro)
    cv2.imwrite(str(saida.with_name(saida.stem + "_recortes.png")), mosaico(percepcao, decisoes))
    cv2.imwrite(str(saida.with_name(saida.stem + "_binaria.png")), percepcao.binaria)
    print(f"Imagens salvas em {saida.parent}")
    return 0


def executar(argumentos):
    from modelo_pytorch import ModeloPyTorch

    params = ParametrosPercepcao.carregar(argumentos.config)
    modelo = ModeloPyTorch()
    print(f"Modelo: {modelo.caminho.name} | limiar de Chow: {argumentos.limiar:.2f}")

    if argumentos.teste:
        return modo_teste(argumentos, modelo, params)

    try:
        fonte = Fonte(argumentos)
    except RuntimeError as erro:
        print(f"Erro: {erro}")
        if not (argumentos.video or argumentos.imagem):
            print("Confira se a câmera está livre ou tente outro índice: --camera 1")
        return 1

    print(f"Fonte: {fonte.descricao}. Aperte r para marcar a área do quadro.")
    cv2.namedWindow(TITULO, cv2.WINDOW_NORMAL)

    estabilizador = Estabilizador()
    depuracao = False
    pausado = False
    fps = 0.0
    anterior = time.perf_counter()
    quadro = None

    try:
        while True:
            if not pausado or quadro is None:
                novo = fonte.ler()
                if novo is None:
                    print("Fim do vídeo." if argumentos.video else "A câmera parou de enviar imagens.")
                    break
                quadro = novo

            percepcao, decisoes, ms_p, ms_c = processar(quadro, modelo, params, argumentos.limiar)
            leitura = estabilizador.atualizar(leitura_das_linhas(percepcao, decisoes))

            agora = time.perf_counter()
            instantaneo = 1.0 / max(agora - anterior, 1e-6)
            fps = instantaneo if fps == 0 else 0.9 * fps + 0.1 * instantaneo
            anterior = agora

            tela = quadro.copy()
            info = (f"{fps:4.1f} FPS | percepcao {ms_p:4.1f} ms | CNN {ms_c:4.1f} ms | "
                    f"C={params.c} contraste>={params.contraste_min:.2f}"
                    + (" | PAUSADO" if pausado else ""))
            desenhar(tela, percepcao, decisoes, leitura, info)
            cv2.imshow(TITULO, tela)

            if depuracao:
                cv2.imshow(TITULO_BINARIA, percepcao.binaria)
                cv2.imshow(TITULO_RECORTES, mosaico(percepcao, decisoes))

            tecla = cv2.waitKey(1 if fonte.imagem is None else 30) & 0xFF

            if tecla in (ord("q"), 27):
                break
            if cv2.getWindowProperty(TITULO, cv2.WND_PROP_VISIBLE) < 1:
                break

            mudou = False
            if tecla == ord("r"):
                x, y, w, h = cv2.selectROI("Marque o quadro e aperte Enter", quadro, False)
                cv2.destroyWindow("Marque o quadro e aperte Enter")
                if w > 10 and h > 10:
                    params.roi = [int(x), int(y), int(w), int(h)]
                    mudou = True
            elif tecla == ord("x"):
                params.roi = None
                mudou = True
            elif tecla in (ord("+"), ord("=")):
                params.c += 1
                mudou = True
            elif tecla in (ord("-"), ord("_")):
                params.c = max(1, params.c - 1)
                mudou = True
            elif tecla == ord("]"):
                params.contraste_min = round(params.contraste_min + 0.01, 2)
                mudou = True
            elif tecla == ord("["):
                params.contraste_min = round(max(0.0, params.contraste_min - 0.01), 2)
                mudou = True
            elif tecla == ord("d"):
                depuracao = not depuracao
                if not depuracao:
                    for titulo in (TITULO_BINARIA, TITULO_RECORTES):
                        try:
                            cv2.destroyWindow(titulo)
                        except cv2.error:
                            pass
            elif tecla == ord(" "):
                pausado = not pausado
            elif tecla == ord("s"):
                PASTA_CAPTURAS.mkdir(exist_ok=True)
                base = PASTA_CAPTURAS / time.strftime("leitura_%Y%m%d_%H%M%S")
                cv2.imwrite(str(base) + "_original.png", quadro)
                cv2.imwrite(str(base) + "_anotado.png", tela)
                cv2.imwrite(str(base) + "_recortes.png", mosaico(percepcao, decisoes))
                print(f"Salvo: {base}_*.png | leitura: {list(leitura)}")

            if mudou:
                params.salvar(argumentos.config)
                estabilizador = Estabilizador()

    except KeyboardInterrupt:
        pass
    finally:
        fonte.fechar()
        cv2.destroyAllWindows()

    return 0


def ler_argumentos():
    p = argparse.ArgumentParser(description="Lê sequências de dígitos escritas no quadro.")
    origem = p.add_mutually_exclusive_group()
    origem.add_argument("--camera", type=int, default=0, help="índice da câmera (padrão 0)")
    origem.add_argument("--video", type=Path, help="processar um vídeo gravado")
    origem.add_argument("--imagem", type=Path, help="processar uma foto")
    p.add_argument("--limiar", type=float, default=LIMIAR_CHOW,
                   help=f"confiança mínima para anunciar (padrão {LIMIAR_CHOW}, regra de Chow)")
    p.add_argument("--config", type=Path, default=CONFIG_PADRAO,
                   help="arquivo com ROI e parâmetros (padrão config_leitor.json)")
    p.add_argument("--teste", type=Path,
                   help="com --imagem: não abre janela, imprime a leitura e salva a imagem anotada aqui")
    a = p.parse_args()
    if a.teste and not a.imagem:
        p.error("--teste precisa de --imagem")
    return a


if __name__ == "__main__":
    sys.exit(executar(ler_argumentos()))
