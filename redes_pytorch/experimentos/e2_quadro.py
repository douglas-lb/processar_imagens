"""
E2 - O abismo entre o MNIST e o quadro.

Uso (da pasta redes_pytorch):
    python -m experimentos.e2_quadro --base ../base_quadro/base_quadro.csv

Mede, nos escritores de TESTE da Base do Quadro:
  - acurácia de cada modelo (MLP, LeNet-5, CNN, CNN ajustada), no geral e
    por condição (ref, 3m, luz, angulo);
  - com a regra de rejeição de Chow (anunciar só se P(c*|x) >= limiar):
    taxa de rejeição, acurácia entre os aceitos e a pontuação da Tabela 3
    (+1 acerto, -1 erro, 0 rejeição; símbolo: +1 rejeitado, -1 aceito);
  - matriz de confusão e exemplos de erros da configuração final.

O limiar padrão vem da Tabela 3: acerto 0, erro custa 2 (de +1 para -1),
rejeição custa 1 (de +1 para 0). Chow: anunciar se P >= 1 - λr/λe = 0,5.
A varredura de limiares é feita SÓ nos escritores de validação.

Aqui cada recorte é avaliado em um único quadro (sem fusão temporal):
é uma medida da percepção + rede. A fusão entre quadros entra no E4.

Saídas em resultados/:
  e2_tabela.md, e2_resultados.json, e2_confusao.png, e2_erros.png,
  e2_limiar_validacao.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.base_quadro import (
    carregar_base,
    resumo,
    selecionar,
    verificar_requisitos_rejeicao,
)
from src.modelos import carregar_modelo

RAIZ = Path(__file__).resolve().parent.parent
PESOS = RAIZ / "pesos"
RES = RAIZ / "resultados"
NOMES = {"mlp": "MLP", "lenet5": "LeNet-5", "cnn": "CNN da equipe",
         "cnn_ajustada": "CNN da equipe + ajuste fino"}
ARQUITETURA = {"mlp": "mlp", "lenet5": "lenet5", "cnn": "cnn", "cnn_ajustada": "cnn"}
LIMIAR_CHOW = 0.5


def probabilidades(modelo, x, lote=512):
    """P(c | x) = softmax(z) para todos os recortes."""
    saidas = []
    with torch.no_grad():
        for i in range(0, len(x), lote):
            z = modelo(torch.from_numpy(x[i:i + lote]).unsqueeze(1))
            saidas.append(torch.softmax(z, dim=1).numpy())
    return np.concatenate(saidas) if saidas else np.zeros((0, 10), np.float32)


def pontuacao(p, y, limiar):
    """
    Pontuação da Tabela 3 com a regra de Chow, por recorte.
    y = -1 indica símbolo que não é dígito.
    """
    pred, conf = p.argmax(1), p.max(1)
    aceito = conf >= limiar
    digito = y >= 0
    pontos = np.zeros(len(y))
    pontos[digito & aceito & (pred == y)] = 1       # dígito lido certo
    pontos[digito & aceito & (pred != y)] = -1      # dígito lido como outro
    pontos[~digito & ~aceito] = 1                   # símbolo rejeitado
    pontos[~digito & aceito] = -1                   # símbolo lido como dígito
    return pontos, aceito


def metricas(p, y, limiar):
    dig = y >= 0
    pontos, aceito = pontuacao(p, y, limiar)
    pred = p.argmax(1)
    r = {"n_digitos": int(dig.sum()), "n_simbolos": int((~dig).sum())}
    if dig.any():
        r["acuracia"] = float((pred[dig] == y[dig]).mean())
        r["rejeicao"] = float((~aceito[dig]).mean())
        aceitos = dig & aceito
        r["acuracia_aceitos"] = float((pred[aceitos] == y[aceitos]).mean()) if aceitos.any() else None
    if (~dig).any():
        r["simbolos_aceitos"] = float(aceito[~dig].mean())
    r["pontos"] = float(pontos.sum())
    r["nota"] = float(max(0.0, pontos.sum()) / len(y)) if len(y) else None
    return r


def fmt(v):
    return "–" if v is None else f"{100 * v:.1f}%"


def figura_confusao(p, y, titulo, caminho):
    dig = y >= 0
    m = np.zeros((10, 10), int)
    for verdadeiro, previsto in zip(y[dig], p[dig].argmax(1)):
        m[verdadeiro, previsto] += 1
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.imshow(m, cmap="Blues")
    rotulos = list(range(10))
    for i in range(10):
        for j in range(10):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(10), rotulos)
    ax.set_yticks(range(10), rotulos)
    ax.set_xlabel("previsto")
    ax.set_ylabel("verdadeiro")
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return m


def figura_erros(x, p, y, arquivos, caminho, maximo=24):
    dig = y < 10
    erros = np.where(dig & (p.argmax(1) != y))[0]
    # Primeiro os erros mais confiantes: são os que a rejeição não pega.
    erros = erros[np.argsort(-p[erros].max(1))][:maximo]
    if len(erros) == 0:
        return []
    col = 8
    lin = int(np.ceil(len(erros) / col))
    fig, eixos = plt.subplots(lin, col, figsize=(col * 1.3, lin * 1.6))
    eixos = np.atleast_2d(eixos)
    for ax in eixos.flat:
        ax.axis("off")
    lista = []
    for ax, i in zip(eixos.flat, erros):
        ax.imshow(x[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{y[i]}→{p[i].argmax()} ({p[i].max():.2f})", fontsize=8)
        lista.append({"arquivo": str(arquivos[i]), "verdadeiro": int(y[i]),
                      "previsto": int(p[i].argmax()), "confianca": float(p[i].max())})
    fig.suptitle("Erros (verdadeiro→previsto, confiança)", fontsize=10)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return lista


def figura_limiar(curvas, caminho):
    fig, ax = plt.subplots(figsize=(6, 4))
    for nome, (limiares, notas) in curvas.items():
        ax.plot(limiares, notas, label=NOMES[nome])
    ax.axvline(LIMIAR_CHOW, color="gray", ls="--", lw=1, label="Chow (0,5)")
    ax.set_xlabel("limiar de confiança")
    ax.set_ylabel("pontos / N (validação)")
    ax.set_title("Escolha do limiar nos escritores de validação")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--base", required=True, help="CSV da Base do Quadro")
    a.add_argument("--limiar", type=float, default=LIMIAR_CHOW)
    args = a.parse_args()

    base = carregar_base(args.base)
    print(resumo(base))
    avisos_rejeicao = verificar_requisitos_rejeicao(base)
    if avisos_rejeicao:
        print("\nAvisos da base de rejeição:")
        for aviso in avisos_rejeicao:
            print(f"- {aviso}")
    RES.mkdir(exist_ok=True)

    m_teste = base["conjunto"] == "teste"            # dígitos E símbolos do teste
    m_val = base["conjunto"] == "validacao"
    condicoes = sorted(set(base["condicao"][m_teste]))

    modelos = [n for n in NOMES if (PESOS / f"{n}.pt").exists()]
    resultados, probs_teste, curvas = {}, {}, {}
    for nome in modelos:
        modelo = carregar_modelo(ARQUITETURA[nome], PESOS / f"{nome}.pt")
        p = probabilidades(modelo, base["x"][m_teste])
        y = base["y"][m_teste]
        probs_teste[nome] = p
        r = {"geral": metricas(p, y, args.limiar), "por_condicao": {}}
        for c in condicoes:
            mc = base["condicao"][m_teste] == c
            r["por_condicao"][c] = metricas(p[mc], y[mc], args.limiar)
        resultados[nome] = r

        # Varredura do limiar só na validação (escolha de parâmetro).
        if m_val.any():
            pv = probabilidades(modelo, base["x"][m_val])
            yv = base["y"][m_val]
            limiares = np.linspace(0, 0.99, 100)
            notas = [pontuacao(pv, yv, t)[0].sum() / len(yv) for t in limiares]
            curvas[nome] = (limiares, notas)
            r["melhor_limiar_validacao"] = float(limiares[int(np.argmax(notas))])

    # Configuração final: a ajustada, se existir; senão a CNN do MNIST.
    final = "cnn_ajustada" if "cnn_ajustada" in probs_teste else "cnn"
    y_teste = base["y"][m_teste]
    matriz = figura_confusao(probs_teste[final], y_teste,
                             f"{NOMES[final]} — teste da Base do Quadro",
                             RES / "e2_confusao.png")
    erros = figura_erros(base["x"][m_teste], probs_teste[final], y_teste,
                         base["arquivo"][m_teste], RES / "e2_erros.png")
    if curvas:
        figura_limiar(curvas, RES / "e2_limiar_validacao.png")

    # Tabela em Markdown para o relatório.
    t = [f"Escritores de teste: {sorted(str(e) for e in set(base['escritor'][m_teste]))} | "
         f"limiar = {args.limiar}", "",
         "| Modelo | Acurácia | Rejeição | Acurácia dos aceitos | Símbolos aceitos | Nota (Tab. 3) |",
         "|---|---:|---:|---:|---:|---:|"]
    for nome in modelos:
        g = resultados[nome]["geral"]
        t.append(f"| {NOMES[nome]} | {fmt(g.get('acuracia'))} | {fmt(g.get('rejeicao'))} | "
                 f"{fmt(g.get('acuracia_aceitos'))} | {fmt(g.get('simbolos_aceitos'))} | "
                 f"{fmt(g.get('nota'))} |")
    t += ["", "Acurácia por condição (sem rejeição):", "",
          "| Modelo | " + " | ".join(condicoes) + " |",
          "|---|" + "---:|" * len(condicoes)]
    for nome in modelos:
        pc = resultados[nome]["por_condicao"]
        t.append(f"| {NOMES[nome]} | " +
                 " | ".join(fmt(pc[c].get("acuracia")) for c in condicoes) + " |")
    if curvas:
        t += ["", "Melhor limiar na validação: " + ", ".join(
            f"{NOMES[n]} {resultados[n]['melhor_limiar_validacao']:.2f}" for n in curvas)]
    tabela = "\n".join(t)
    (RES / "e2_tabela.md").write_text(tabela + "\n", encoding="utf-8")
    with open(RES / "e2_resultados.json", "w") as f:
        json.dump({"limiar": args.limiar, "configuracao_final": final,
                   "resultados": resultados, "matriz_confusao": matriz.tolist(),
                   "erros": erros}, f, indent=2)
    print("\n" + tabela)


if __name__ == "__main__":
    main()
