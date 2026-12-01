# Carimbo Inteligente

Prova de Conceito (PoC) da disciplina INE5448 (UFSC) que automatiza a conferência de carimbos em certidões do registro civil. O sistema localiza os carimbos de um documento digitalizado, isola a tinta de cada um, lê os dados do cartório com OCR e os compara com os mesmos dados impressos no documento, emitindo um veredito com alertas e avisos sobre possíveis adulterações.

**Autores:** Luiz Felipe Cabral Lima e Gabriel Holstein Meireles
**Relatório final:** [`relatorio/relatorio_final.tex`](relatorio/relatorio_final.tex)

> Todos os documentos deste repositório são **sintéticos**: os dados de pessoas e de cartórios são fictícios, gerados com a biblioteca Faker. As certidões trazem a marca "documento sintético / sem validade legal".

## Como funciona

O pipeline está na classe `SmartStamp` (`smartstamp.py`) e é executado pelo `main.py` em seis passos. Cada passo grava a sua saída em `steps/step N/`, o que permite inspecionar o resultado de cada etapa.

| Step | O que faz | Saída em `steps/` |
|---|---|---|
| 0 | Padroniza a entrada: imagens são copiadas; PDFs são convertidos em JPEG a 200 DPI (só a primeira página segue no pipeline) | `step 0/` |
| 1 | Detecta os carimbos com YOLO11 (`weights.pt`) e recorta os detectados com confiança acima de 0,75 | `step 1/` (imagem anotada) e `step 1/carimbos/` (recortes) |
| 2 | Isola a tinta do carimbo por separação de tintas (lei de Beer-Lambert) e a binariza | `step 2/*_bin.png` |
| 3 | Lê o documento com o Tesseract e extrai o tipo da certidão e os dados do cartório | `step 3/<doc>_conteudo.json` |
| 4 | Lê cada carimbo com o RapidOCR; carimbos redondos são "desenrolados" antes da leitura | `step 4/<doc>_carimbos.json` |
| 5 | Cruza o documento e os carimbos campo a campo e emite o veredito | `step 5/<doc>_validacao.txt` e `.json` |

Os campos comparados são: nome do cartório, CNS, matrícula, oficial, escrevente, cargo, cidade, UF, endereço e data de emissão. O veredito pode ser **consistente**, **consistente com ressalvas** (só avisos), **inconclusivo** (nenhum campo confirmado por duas fontes) ou **inconsistente** (há alertas). O sistema é uma ferramenta de apoio à decisão: o veredito é um indício, não uma prova de fraude ou de autenticidade.

## Estrutura do repositório

```
.
├── main.py                    # executa o pipeline (steps 0 a 5) para um documento
├── smartstamp.py              # classe SmartStamp: implementação de todas as etapas
├── weights.pt                 # pesos do YOLO11n usados no pipeline
├── best.pt                    # pesos da primeira versão do detector (histórico)
├── requirements.txt           # dependências do pipeline e da avaliação
├── requirements-gerador.txt   # dependências do gerador da base sintética
├── saida_fluxo/
│   ├── docs/                  # 90 certidões carimbadas de exemplo (entrada do main.py)
│   └── Stamps/                # carimbos gerados e metadados (gabarito da avaliação)
├── documentos_sinteticos/     # certidões sintéticas em PDF, ainda sem carimbo
├── Carimbos/                  # gerador da base sintética
├── avaliacao/
│   ├── avaliar_pipeline.py    # avaliação em lote contra o gabarito
│   └── resultados/            # resultados usados no relatório
├── relatorio/                 # código LaTeX do relatório final
├── runs/detect/train/         # registros do treino da primeira versão do detector
└── test_docs/                 # certidões de exemplo de uma versão anterior do gerador
```

## Requisitos

- **Python 3.14**, 64 bits: é a versão em que a instalação do zero foi testada (Windows 11, CPU), reproduzindo de forma idêntica os resultados do relatório. As versões fixadas em `requirements.txt` podem não ter pacotes para versões antigas do Python.
- **Tesseract OCR 5 com o idioma português**, instalado à parte:
  - Windows: instalador da UB-Mannheim (<https://github.com/UB-Mannheim/tesseract/wiki>), marcando **Portuguese** em *Additional language data*. O pipeline procura o executável no `PATH` e em `C:\Program Files\Tesseract-OCR`; se ele estiver em outro lugar, informe o caminho na constante `TESSERACT_CMD` de `smartstamp.py`.
  - Linux (Debian/Ubuntu): `sudo apt install tesseract-ocr tesseract-ocr-por`
- **Não é necessária GPU**: todo o pipeline roda em CPU.
- **Conexão com a internet na primeira execução**: além da instalação dos pacotes, o RapidOCR baixa o seu modelo de reconhecimento latino (cerca de 8 MB) e o Ultralytics baixa uma fonte, caso ainda não a tenha.

O repositório tem cerca de 900 MB, por causa das certidões de exemplo, e o ambiente virtual com as dependências ocupa cerca de 1,5 GB.

## Instalação

Windows (PowerShell):

```powershell
git clone https://github.com/C4prae/Carimbo-Inteligente.git
cd Carimbo-Inteligente
py -3.14 -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Se o PowerShell bloquear a ativação do ambiente, execute antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

Linux ou macOS:

```bash
git clone https://github.com/C4prae/Carimbo-Inteligente.git
cd Carimbo-Inteligente
python3.14 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

No Linux, o PyTorch publicado no PyPI inclui as bibliotecas de GPU e é bem maior. Como o pipeline roda em CPU, é possível instalar antes a versão só para CPU, pelo índice do próprio PyTorch: `pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`.

## Execução

Execute na **raiz do repositório** (o modelo `weights.pt` é procurado na pasta atual):

```bash
python main.py "teste (104)_carimbado.png"
```

O documento é procurado em `saida_fluxo/docs/`, que contém 90 certidões de exemplo; para analisar outro documento (PDF, PNG ou JPEG), copie-o para essa pasta e informe o nome do arquivo. O veredito é mostrado no terminal, e o relatório completo, com as leituras de cada fonte para cada campo, fica em `steps/step 5/<documento>_validacao.txt`.

**Apague a pasta `steps/` antes de analisar outro documento.** As etapas de limpeza e de OCR dos carimbos leem todos os recortes presentes nessas pastas, e recortes de um documento anterior seriam lidos junto com os do atual:

```powershell
Remove-Item -Recurse -Force steps    # Windows (PowerShell)
```

```bash
rm -rf steps                         # Linux ou macOS
```

Os parâmetros do pipeline (limiares de confiança, ampliação, regras de comparação de cada campo etc.) são constantes no início de `smartstamp.py`, agrupadas por step.

## Avaliação em lote

O script `avaliacao/avaliar_pipeline.py` executa o pipeline sobre uma base sintética e compara cada etapa com o gabarito gravado pelo gerador (posição e texto de cada carimbo e as alterações feitas de propósito). Ele isola as pastas de cada documento, por isso não é preciso apagar `steps/`. Para a base de exemplo (base A do relatório, cerca de 10 minutos em CPU):

```bash
python avaliacao/avaliar_pipeline.py rodar --saida saida_fluxo --nome A --trabalho <pasta_temporaria>
python avaliacao/avaliar_pipeline.py resumir --nome A
```

O primeiro comando grava um registro por documento em `avaliacao/resultados/A.jsonl`; o segundo gera as métricas em `avaliacao/resultados/resumo.json`. A pasta `avaliacao/resultados/` já contém os resultados usados no relatório, das bases A e B. A base B (39 certidões novas, com variantes de carimbo sobre o texto e de dados alterados) não está incluída no repositório.

## Gerador da base sintética

A pasta `Carimbos/` gera certidões carimbadas a partir dos PDFs de `documentos_sinteticos/`: um modelo de visão e linguagem (Qwen2.5-VL, executado localmente pelo Ollama) lê os dados do cartório da certidão, e o gerador cria carimbos coerentes com eles, com layout sorteado, desgaste realista e, opcionalmente, dados alterados de propósito.

```bash
pip install -r requirements-gerador.txt
ollama pull qwen2.5vl:7b
cd Carimbos
python rodar_lote.py --pasta ../documentos_sinteticos --todos --saida ../saida_nova --prob-erro 0.3
```

Use uma pasta de saída nova (como `../saida_nova`) para não sobrescrever a base de exemplo em `saida_fluxo/`.

## Resultados

Avaliação sobre 129 certidões sintéticas com gabarito (detalhes no relatório):

- **Detecção:** todos os carimbos aplicados em espaço livre foram detectados (IoU médio de 0,96 e 0,94 nas duas bases); carimbos aplicados sobre o texto impresso foram detectados em 28 de 42 casos.
- **OCR do documento (Tesseract):** 90,7% e 74,4% dos campos lidos exatamente.
- **OCR dos carimbos (RapidOCR):** o desenrolamento dos carimbos redondos reduziu o erro de caracteres (CER) de 54,6% para 17,8%; apenas cerca de um terço dos campos impressos nos carimbos é lido.
- **Análise cruzada:** quando o campo adulterado é lido, ele gera alerta em 28 de 29 casos; no nível do documento, a revocação foi de 59,1% e 78,9%, com falsos alertas em cerca de metade dos documentos corretos.
- **Tempo:** de 6 a 7 segundos por documento, em média, apenas em CPU.

## Limitações conhecidas

- O endireitamento dos carimbos retangulares estima a inclinação pelo maior contorno de tinta e, quando a moldura está gasta, gira o carimbo de forma errada, o que quase dobra o erro de leitura.
- A extração dos campos dos carimbos depende de rótulos lidos corretamente: o cargo ou a cidade podem ser tomados pelo nome do oficial, a principal origem dos falsos alertas.
- Carimbos aplicados sobre o texto impresso nem sempre são detectados.
- Só a primeira página de um PDF é analisada, e as pastas de `steps/` são compartilhadas entre execuções.
- O sistema verifica a coerência entre carimbo e documento, e não a autenticidade do carimbo: um carimbo clonado com os mesmos dados passa como consistente.
- A avaliação foi feita apenas com documentos sintéticos.
