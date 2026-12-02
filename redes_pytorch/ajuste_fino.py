"""
Ajuste fino da CNN da equipe com a Base do Quadro.

Uso:
    python ajuste_fino.py --base ../base_quadro/base_quadro.csv

Ideia: a CNN já sabe o que é um dígito (treinada no MNIST), mas nunca viu a
caligrafia de pincel filmada por uma câmera. Continuamos o treino a partir dos
pesos do MNIST, com uma taxa de aprendizado 10x menor, usando os recortes dos
escritores de TREINO da Base do Quadro.

Cuidados:
  - Só os escritores de treino entram no gradiente. A época é escolhida pela
    acurácia nos escritores de VALIDAÇÃO. Os escritores de TESTE não são
    tocados aqui (só no E2).
  - A Base do Quadro é pequena (centenas de recortes). Para a rede não
    "esquecer" o MNIST nem decorar os poucos escritores de treino, cada época
    mistura os recortes do quadro (repetidos `--repeticoes` vezes, cada vez
    com um aumento diferente) com uma amostra nova do MNIST.
  - Símbolos não numéricos (rótulo X) ficam de fora do ajuste das 10 classes.

Saídas:
  pesos/cnn_ajustada.pt
  resultados/historico_cnn_ajustada.json
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from src.aumento import AumentoQuadro
from src.base_quadro import carregar_base, resumo, selecionar
from src.dados import SEMENTE, carregar_mnist, criar_loader
from src.modelos import carregar_modelo
from treinar import PASTA_PESOS, PASTA_RESULTADOS, avaliar, fixar_semente


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="CSV da Base do Quadro")
    p.add_argument("--pesos", default=str(PASTA_PESOS / "cnn.pt"), help="ponto de partida")
    p.add_argument("--epocas", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lote", type=int, default=64)
    p.add_argument("--paciencia", type=int, default=4)
    p.add_argument("--repeticoes", type=int, default=10,
                   help="quantas vezes cada recorte do quadro aparece por época")
    p.add_argument("--mnist-por-epoca", type=int, default=5000)
    args = p.parse_args()

    fixar_semente(SEMENTE)
    rng = np.random.default_rng(SEMENTE)

    base = carregar_base(args.base)
    print(resumo(base))
    m_tr = selecionar(base, "treino")
    m_val = selecionar(base, "validacao")
    if m_tr.sum() == 0 or m_val.sum() == 0:
        raise SystemExit("A base precisa ter escritores de treino e de validação.")
    x_q, y_q = base["x"][m_tr], base["y"][m_tr]
    x_val, y_val = base["x"][m_val], base["y"][m_val]

    mnist = carregar_mnist()
    x_mn, y_mn = mnist["treino"]

    modelo = carregar_modelo("cnn", args.pesos)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=args.lr)
    loader_val = criar_loader(x_val, y_val, 256)

    # Ponto de partida: quanto a CNN do MNIST acerta nos escritores de validação.
    perda0, acc0 = avaliar(modelo, loader_val, criterio)
    print(f"antes do ajuste: val (quadro) perda {perda0:.4f} acc {acc0:.4f}")

    historico = {"modelo": "cnn_ajustada", "partida": args.pesos, "lr": args.lr,
                 "lote": args.lote, "repeticoes": args.repeticoes,
                 "mnist_por_epoca": args.mnist_por_epoca, "semente": SEMENTE,
                 "n_treino_quadro": int(m_tr.sum()), "n_val_quadro": int(m_val.sum()),
                 "acc_val_antes": acc0, "perda_val_antes": perda0,
                 "perda_treino": [], "acc_treino": [], "perda_val": [], "acc_val": []}

    caminho = PASTA_PESOS / "cnn_ajustada.pt"
    torch.save(modelo.state_dict(), caminho)       # época 0 = sem ajuste
    melhor_acc, melhor_epoca, sem_melhora = acc0, 0, 0
    aumento = AumentoQuadro(np.random.default_rng(SEMENTE))

    for epoca in range(1, args.epocas + 1):
        inicio = time.time()
        i_mn = rng.choice(len(x_mn), size=args.mnist_por_epoca, replace=False)
        x_ep = np.concatenate([np.repeat(x_q, args.repeticoes, axis=0), x_mn[i_mn]])
        y_ep = np.concatenate([np.repeat(y_q, args.repeticoes), y_mn[i_mn]])
        loader = criar_loader(x_ep, y_ep, args.lote, embaralhar=True,
                              aumento=aumento, semente=SEMENTE + epoca)

        modelo.train()
        perda_total, acertos, n = 0.0, 0, 0
        for x, y in loader:
            z = modelo(x)
            perda = criterio(z, y)
            otimizador.zero_grad()
            perda.backward()
            otimizador.step()
            perda_total += perda.item() * len(y)
            acertos += (z.argmax(1) == y).sum().item()
            n += len(y)

        perda_tr, acc_tr = perda_total / n, acertos / n
        perda_val, acc_val = avaliar(modelo, loader_val, criterio)
        for chave, valor in [("perda_treino", perda_tr), ("acc_treino", acc_tr),
                             ("perda_val", perda_val), ("acc_val", acc_val)]:
            historico[chave].append(valor)

        marca = ""
        if acc_val > melhor_acc:
            melhor_acc, melhor_epoca, sem_melhora = acc_val, epoca, 0
            torch.save(modelo.state_dict(), caminho)
            marca = "  <- melhor"
        else:
            sem_melhora += 1
        print(f"época {epoca:2d} | treino: perda {perda_tr:.4f} acc {acc_tr:.4f} | "
              f"val (quadro): perda {perda_val:.4f} acc {acc_val:.4f} | "
              f"{time.time() - inicio:.0f}s{marca}", flush=True)
        if sem_melhora >= args.paciencia:
            print(f"Parada antecipada: {args.paciencia} épocas sem melhorar.")
            break

    historico["melhor_epoca"] = melhor_epoca
    historico["melhor_acc_val"] = melhor_acc
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    with open(PASTA_RESULTADOS / "historico_cnn_ajustada.json", "w") as f:
        json.dump(historico, f, indent=2)
    print(f"Validação (quadro): {acc0:.4f} antes -> {melhor_acc:.4f} "
          f"(época {melhor_epoca}) -> {caminho}")


if __name__ == "__main__":
    main()
