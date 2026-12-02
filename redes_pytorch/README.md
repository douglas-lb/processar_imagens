# Redes em PyTorch: MLP, LeNet-5 e CNN (experimento E1)

Todos os comandos abaixo são executados de dentro da pasta `redes_pytorch/`.

## Instalação
```
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```
Para instalar o PyTorch só de CPU (menor):
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

## Parte 1 – Modelos (MLP, LeNet-5, CNN da equipe)
```
python treinar.py                          # treina os três no MNIST (baixa o MNIST na 1ª vez)
python -m experimentos.e1_modelos          # E1: tabela, curvas, teste de deslocamento
python -m experimentos.figura_aumento      # figura do aumento de dados
```
- Semente fixa: 42 (divisão treino/validação, inicialização, aumento).
- MNIST: 55.000 treino / 5.000 validação / 10.000 teste (teste usado só no E1).
- Pesos em `pesos/`, históricos e figuras em `resultados/`.

## Parte 2 – Base do Quadro: ajuste fino e E2
O CSV da base tem as colunas `arquivo,rotulo,escritor,condicao,conjunto`
(rótulo `X` = símbolo que não é dígito; divisão **por escritor**). Detalhes em `src/base_quadro.py`.

Se os recortes estiverem em pastas `base_quadro/<escritor>/<condicao>/<rotulo>/*.png`, o CSV sai com:
```
python -m src.base_quadro ../base_quadro --teste E5,E6 --validacao E4
```
Depois:
```
python ajuste_fino.py --base ../base_quadro/base_quadro.csv            # -> pesos/cnn_ajustada.pt
python -m experimentos.e2_quadro --base ../base_quadro/base_quadro.csv # -> resultados/e2_*
```
Recortes crus (traço escuro, fundo claro) são normalizados no estilo MNIST automaticamente;
recortes 28×28 já normalizados pela percepção são usados como estão.

Símbolos não numéricos continuam fazendo parte do modelo como dados de rejeição,
não como uma 11ª classe. Use `rotulo=X` no CSV da Base do Quadro e coloque os
símbolos somente em escritores de validação ou teste. O sistema de montagem do
CSV rejeita automaticamente qualquer símbolo associado a um escritor de treino.
Os símbolos são usados para medir falsos positivos e a regra de Chow; os três
modelos permanecem com exatamente 10 saídas.

## Convenção de entrada dos modelos (IMPORTANTE para a percepção)
Todos os modelos recebem `float32` com forma `(N, 1, 28, 28)`:
- traço **branco (1.0)** sobre fundo **preto (0.0)**, valores em [0, 1] (pixel/255);
- dígito redimensionado para caber em 20×20 preservando a proporção;
- centralizado no 28×28 pelo **centro de massa**.

A LeNet-5 coloca internamente a margem de 2 px (28→32).

## Estrutura
```
src/modelos.py     MLP, LeNet5, CNNEquipe
src/aumento.py     aumento de dados orientado ao quadro (só no treino)
src/dados.py       carregamento e divisão do MNIST
treinar.py         treino com validação e parada antecipada
experimentos/      E1 e figuras
```
