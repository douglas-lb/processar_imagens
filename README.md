# Reconhecimento de dígitos manuscritos (0–9)

Pipeline em Python: **dataset próprio** → **CNN** → **inferência e webcam**. As imagens são normalizadas para o padrão **MNIST** (28×28, fundo preto, número branco).

O repositório tem dois conjuntos de modelos:

- **CNN da equipe (PyTorch)**, em `redes_pytorch/`: é a usada pelo **leitor do quadro** (`leitor_quadro.py`), o sistema final.
- **CNN em TensorFlow/Keras** (`treinar_modelo.py`): pipeline inicial de dataset, avaliação e webcam de um dígito (`camera_webcam.py`).

## Leitor do quadro (sistema ao vivo)

Lê **sequências de dígitos** escritas no quadro branco (várias linhas, vários dígitos por linha) usando a CNN da equipe (`redes_pytorch/pesos/cnn.pt`, ou `cnn_ajustada.pt` se existir).

Instalação mínima (não precisa de TensorFlow):

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install numpy opencv-python
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Uso:

```bash
python leitor_quadro.py                    # câmera 0
python leitor_quadro.py --camera 1         # outra câmera
python leitor_quadro.py --video aula.mp4   # vídeo gravado (mesmo código do ao vivo)
python leitor_quadro.py --imagem foto.jpg  # uma foto
python leitor_quadro.py --imagem foto.jpg --teste capturas/saida.png   # sem janela
```

Na tela: caixa em cada dígito com rótulo e confiança (`?` em vermelho quando rejeitado), a leitura de cada linha embaixo, o FPS e os tempos da percepção e da CNN.

| Tecla | Ação |
| --- | --- |
| `r` | marcar com o mouse a área do quadro (ROI) e confirmar com Enter |
| `x` | voltar para a imagem inteira |
| `d` | modo depuração: imagem binarizada + recortes 28×28 entregues à CNN |
| `+` / `-` | limiarização mais/menos exigente (constante C) |
| `]` / `[` | contraste mínimo maior/menor (ignorar resquícios de escrita) |
| espaço | pausar |
| `s` | salvar quadro original, anotado e recortes em `capturas/` |
| `q` / Esc | sair |

Os ajustes ficam em `config_leitor.json` e são reaproveitados na próxima execução.

Como funciona (`percepcao.py`): ROI → menor canal de cor (pincel preto e azul ficam igualmente escuros) → limiarização adaptativa invertida → abertura/fechamento → componentes conexos → filtros (tamanho, borda, contraste, manchas) → junção de fragmentos → agrupamento em linhas → normalização MNIST (engrossa o traço até ~1/7 da altura, maior lado 20 px preservando a proporção, centro de massa em 28×28). Decisão (`leitor_quadro.py`): anuncia o dígito se `P(c*|x) ≥ 0,99` (`LIMIAR_CHOW`, ajustável com `--limiar`); abaixo disso mostra `?`. Dígitos encostados (caixa larga demais) também não são anunciados. O limiar teórico da regra de Chow com os custos da Tabela 3 seria 0,5, mas o código usa 0,99 porque as probabilidades da rede não são calibradas. A leitura de cada linha só muda quando se repete em pelo menos 4 dos últimos 7 quadros.

Acurácias da CNN da equipe no teste do MNIST (`redes_pytorch/resultados/e1_tabela.md`): MLP 98,41%, LeNet-5 98,90%, CNN sem aumento de dados 99,37% e **CNN da equipe 99,64%**. Os resultados do ajuste fino e do E2 na Base do Quadro são gerados localmente (ver `redes_pytorch/README.md`) e não estão versionados.

## Visão geral

| Etapa | O que faz | Scripts principais |
| --- | --- | --- |
| **1. Dataset** | Fotografias → rotulagem → `dataset/` + `metadata.csv` + `splits.json` | `processar.py`, `preprocess.py` |
| **2. Modelo** | Treino, avaliação, previsão em arquivo; export **TFLite** para uso futuro em mobile | `treinar_modelo.py`, `avaliar.py`, `prever.py` |
| **3. Câmera** | Reconhecimento em tempo real de um dígito pela webcam | `camera_webcam.py` |
| **4. Leitor do quadro** | Sequências de dígitos no quadro, com CNN da equipe (PyTorch) | `leitor_quadro.py`, `percepcao.py`, `modelo_pytorch.py` |
| **5. Redes e experimentos** | MLP, LeNet-5, CNN, ajuste fino e experimentos E1/E2 | `redes_pytorch/` |

Símbolos não numéricos não são treinados como uma 11ª classe. Na Base do Quadro,
use `X` como rótulo e coloque esses recortes somente em escritores reservados
para validação ou teste. A saída da rede continua tendo 10 classes e a rejeição
é feita pela regra de Chow, pelo limiar de confiança e pela fusão temporal.

> **Escopo:** o export TFLite (`modelos/digitos.tflite`) prepara um app mobile no futuro; **desenvolvimento de app mobile está fora do escopo** deste repositório.

## Requisitos

- **Python 3.12** recomendado (ambiente do projeto testado com 3.12).
- **TensorFlow 2.21** suporta Python **3.10–3.13**; **não instala em Python 3.14** (e versões futuras podem demorar).
- Webcam: desktop com interface gráfica; no Linux, usuário no grupo `video`.

Dependências listadas em `requirements.txt`: OpenCV, NumPy, TensorFlow, scikit-learn, Matplotlib e PyTorch (`torch`, usado pela CNN da equipe no leitor do quadro e em `camera_webcam.py --cnn-equipe`). Para só rodar o `leitor_quadro.py`, bastam NumPy, OpenCV e PyTorch (ver a seção do leitor).

## Configuração do ambiente

Na pasta `processar_imagens/`, use o ambiente virtual **`.venv`** (já usado no projeto):

### Criar o `.venv`

| Sistema | Comando |
| --- | --- |
| Linux / macOS | `python3.12 -m venv .venv` (ou `python3 -m venv .venv`) |
| Windows (PowerShell) | `py -3.12 -m venv .venv` |

### Ativar

| Sistema | Comando |
| --- | --- |
| Linux / macOS | `source .venv/bin/activate` |
| Windows (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| Windows (CMD) | `.venv\Scripts\activate.bat` |

### Instalar dependências

```bash
pip install -r requirements.txt
```

Sem ativar o venv, use o interpretador direto: `.venv/bin/python` (Linux/macOS) ou `.venv\Scripts\python.exe` (Windows).

## Fluxo de uso

```text
fotos/  →  processar.py  →  dataset/ + splits.json
                ↓
        treinar_modelo.py  (MNIST ou --dataset dataset/)
                ↓
        modelos/digitos.keras, digitos.tflite, digitos_info.json
                ↓
        avaliar.py  →  métricas e modelos/matriz_confusao.png
                ↓
        prever.py <imagem>  |  camera_webcam.py

redes_pytorch/pesos/cnn.pt  →  leitor_quadro.py  (sequências de dígitos no quadro)
```

### 1. Dataset a partir de fotos

1. Coloque fotos em `fotos/` (JPG, PNG, BMP; números **escuros em papel claro**).
2. Execute:

```bash
python processar.py
python processar.py --refazer          # recria tudo (confirmação)
python processar.py --apenas-splits    # só regera splits.json
```

Cada foto gera até cinco variações (data augmentation) em `dataset/0` … `dataset/9`, com rastreamento em `dataset/metadata.csv`.

**Pré-processamento compartilhado** (dataset, `prever.py` e câmera):

```python
from preprocess import preprocessar_digito

imagem = preprocessar_digito("fotos/7_foto.jpg")  # ou ndarray BGR do OpenCV
# 28×28 uint8, fundo 0 e número 255; None se não achar o dígito
```

### 2. Treinar o modelo

```bash
python treinar_modelo.py                    # MNIST (padrão)
python treinar_modelo.py --dataset dataset/ # dataset próprio (usa splits.json)
python treinar_modelo.py --dataset dataset/ --com-mnist
python treinar_modelo.py --epocas 10 --lote 64
```

Artefatos em `modelos/`:

- `digitos.keras` — modelo Keras (local; ver `.gitignore`)
- `digitos.tflite` — inferência leve (webcam / mobile futuro)
- `digitos_info.json` — metadados do último treino (épocas, acurácia, etc.)

A acurácia reportada deve vir de `digitos_info.json` ou de `avaliar.py`, não de estimativas manuais.

O `digitos_info.json` versionado descreve o último treino em Keras, feito no **dataset próprio** (4.500 treino / 540 validação / 540 teste, 30 épocas): acurácia de teste de **97,78%**. Esse valor não é o da CNN da equipe em PyTorch avaliada no MNIST (99,64%, ver `redes_pytorch/resultados/e1_tabela.md`).

### 3. Avaliar

```bash
python avaliar.py
python avaliar.py --dataset dataset/
python avaliar.py --tflite
```

Gera relatório por classe e salva `modelos/matriz_confusao.png`.

### 4. Prever em uma imagem

```bash
python prever.py foto.jpg
python prever.py foto.jpg --tflite
python prever.py foto.jpg --salvar-preprocessada /tmp/entrada.png
```

Aceita foto (número escuro em fundo claro) ou PNG já 28×28 estilo MNIST.

### 5. Webcam

Escreva um dígito com caneta escura em papel claro e enquadre na área indicada.

```bash
python camera_webcam.py
python camera_webcam.py --camera 1 --limiar 0.80
python camera_webcam.py --keras    # força Keras; --tflite força TFLite
python camera_webcam.py --cnn-equipe # usa a CNN da equipe em PyTorch (redes_pytorch/pesos/cnn.pt)
python camera_webcam.py --roi 0.80 # quadro inicial maior/menor (0.40–0.92)
```

- Teclas: `q` sai; `s` salva; `h` liga/desliga espelho; `+` / `-` ajusta o tamanho do quadro verde.
- Por padrão usa TFLite se `modelos/digitos.tflite` existir.
- O limiar de confiança padrão desta câmera é **0,80** (`--limiar`); o do leitor do quadro (`leitor_quadro.py`) é **0,99**.
- A imagem começa **sem espelho** (espelhar inverte os dígitos); use `h` ou `--espelho` para espelhar. `--sem-espelho` é mantido só por compatibilidade.
- O quadro verde começa maior (~75% do menor lado). Coloque o **dígito inteiro** dentro dele — se só o haste do 4 entrar, o modelo vê um 1.
- Prefira **papel claro + caneta escura**. A câmera detecta a folha, binariza com limiar adaptativo e só confirma após frames estáveis. Confira a miniatura **entrada 28x28**: o dígito precisa aparecer inteiro.

### Atalho no menu do Linux

O lançador **Reconhecedor de Dígitos** fica em `~/.local/share/applications/reconhecedor-digitos.desktop` e chama `launch-reconhecedor-digitos.sh`. Busque pelo nome no menu de aplicativos (Hyprland / rofi / wofi etc.) ou execute:

```bash
gtk-launch reconhecedor-digitos
# ou
./launch-reconhecedor-digitos.sh
```

## Estrutura de pastas

```text
processar_imagens/
├── .venv/                    # ambiente virtual (não versionado)
├── fotos/                    # fotografias brutas
├── dataset/                  # imagens 28×28 por classe
│   ├── 0/ … 9/
│   ├── metadata.csv
│   └── splits.json
├── modelos/
│   ├── digitos.keras         # gerado no treino (ignorado no Git)
│   ├── digitos.tflite
│   ├── digitos_info.json
│   └── matriz_confusao.png
├── nao_formatada/            # fotos originais (números e símbolos) ainda não processadas
├── capturas/                 # salvamentos da webcam e do leitor (ignorado no Git)
├── redes_pytorch/            # MLP, LeNet-5, CNN da equipe, ajuste fino e experimentos E1/E2
│   ├── pesos/                # cnn.pt, cnn_sem_aumento.pt, lenet5.pt, mlp.pt
│   ├── resultados/           # tabelas, históricos e figuras do E1
│   ├── src/ e experimentos/
│   └── README.md
├── config_leitor.json        # gerado pelo leitor do quadro (ROI, C, contraste)
├── preprocess.py
├── processar.py
├── treinar_modelo.py
├── avaliar.py
├── prever.py
├── camera_webcam.py
├── percepcao.py              # percepção do quadro (binarização, componentes, recortes 28×28)
├── leitor_quadro.py          # leitor ao vivo de sequências de dígitos
├── modelo_pytorch.py         # adaptador da CNN da equipe para a câmera/leitor
├── launch-reconhecedor-digitos.sh
├── ia_2026_2_PP02.pdf        # enunciado do trabalho
├── requirements.txt
└── README.md
```

## Splits e vazamento de dados

As cinco variações de uma mesma foto são quase idênticas. **Nunca** divida o dataset sorteando arquivos `.png` soltos: isso coloca variações da mesma foto em treino e teste e **infla a acurácia**.

O `splits.json` agrupa por **`source_id`** (nome da foto em `fotos/`): original e augmentations ficam no **mesmo** conjunto (treino / validação / teste), com divisão estratificada por classe (80% / 10% / 10%, semente 42). Classes com poucas fotos podem ficar só no treino.

Para métricas mais realistas na validação/teste, avalie preferencialmente imagens com `eh_aumento = 0` no `metadata.csv`.

Estrutura resumida do `splits.json`:

```json
{
  "estrategia": "por_source_id_estratificado_por_classe",
  "source_ids": { "treino": ["..."], "validacao": ["..."], "teste": ["..."] },
  "treino": ["0/0_00001.png", "..."],
  "validacao": ["..."],
  "teste": ["..."]
}
```

## Dicas de captura

- Boa iluminação; contraste alto (tinta escura, papel claro).
- Confira visualmente as amostras em `dataset/` após `processar.py`.
- Imagens antigas sem `metadata.csv` não entram nos splits; use `processar.py --refazer` se necessário.

## Clone (opcional)

```bash
git clone https://github.com/douglas-lb/processar_imagens.git
cd processar_imagens
```

Em seguida, crie/ative o `.venv` e instale `requirements.txt` como acima.