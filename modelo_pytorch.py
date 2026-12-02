"""
Adaptador da CNN da equipe (PyTorch, pasta redes_pytorch/) para a câmera.

Tem a mesma interface de prever.ModeloDigitos (prever / prever_lote), então
o camera_webcam.py pode usar qualquer um dos dois sem mudar o resto do código.

Entrada: imagens uint8 (N, 28, 28) no padrão MNIST (traço branco 255 sobre
fundo preto 0). A rede foi treinada com pixel/255 em [0, 1], então é só
dividir por 255.
"""

import sys
from pathlib import Path

import numpy as np
import torch

PASTA_REDES = Path(__file__).resolve().parent / "redes_pytorch"
sys.path.insert(0, str(PASTA_REDES))
from src.modelos import carregar_modelo  # noqa: E402

PESOS_PADRAO = PASTA_REDES / "pesos" / "cnn.pt"


class ModeloPyTorch:
    def __init__(self, caminho=None, arquitetura="cnn"):
        caminho = Path(caminho) if caminho else PESOS_PADRAO
        # Usa os pesos ajustados ao quadro, se já existirem.
        ajustado = PASTA_REDES / "pesos" / "cnn_ajustada.pt"
        if caminho == PESOS_PADRAO and ajustado.exists():
            caminho = ajustado
        self.caminho = caminho
        self.modelo = carregar_modelo(arquitetura, caminho)   # já em modo eval

    def prever_lote(self, imagens):
        """
        imagens (N, 28, 28) -> probabilidades P(c|x) (N, 10).

        Aceita uint8 em 0..255 ou float em [0, 1] (saída de percepcao.py).
        """
        imagens = np.asarray(imagens)
        if len(imagens) == 0:
            return np.zeros((0, 10), np.float32)
        if imagens.dtype == np.uint8:
            x = imagens.astype(np.float32) / 255.0
        else:
            x = imagens.astype(np.float32)
        with torch.no_grad():
            z = self.modelo(torch.from_numpy(x).unsqueeze(1))
            return torch.softmax(z, dim=1).numpy()

    def prever(self, imagem_28x28):
        """(digito, confianca, probabilidades) para uma imagem 28x28."""
        p = self.prever_lote(imagem_28x28[np.newaxis])[0]
        digito = int(np.argmax(p))
        return digito, float(p[digito]), p
