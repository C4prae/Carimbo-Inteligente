import sys
from pathlib import Path

from smartstamp import SmartStamp

TEST_DOCS_DIR = Path(__file__).parent / "saida_fluxo" / "docs"

# Nome do documento (imagem ou PDF) dentro da pasta saida_fluxo/docs
DOCUMENTO = "teste (104)_carimbado.png"


def main():
    # Também aceita o nome pela linha de comando: python main.py "teste (2)_carimbado.png"
    nome = sys.argv[1] if len(sys.argv) > 1 else DOCUMENTO
    caminho = TEST_DOCS_DIR / nome

    if not caminho.exists():
        disponiveis = sorted(p.name for p in TEST_DOCS_DIR.iterdir() if p.is_file())
        print(f"Erro: '{nome}' não encontrado em {TEST_DOCS_DIR}")
        print("Arquivos disponíveis:\n  " + "\n  ".join(disponiveis or ["(nenhum)"]))
        raise SystemExit(1)

    doc = SmartStamp(caminho)   # step 0: copia a imagem / converte o PDF para JPEG
    doc.findStamp()             # step 1: detecção dos carimbos com YOLO
    doc.cropStamp()             # step 1: recorte dos carimbos detectados
    doc.limpa_carimbos()        # step 2: limpeza de cada recorte de step 1/carimbos
    doc.pln()                   # step 3: tipo + dados do cartório impressos no documento (Tesseract)
    doc.ocr_carimbo()           # step 4: dados do cartório lidos nos carimbos limpos (RapidOCR)
    doc.validacao_cruzada()     # step 5: cruza os dados do documento (step 3) com os dos carimbos (step 4)


if __name__ == "__main__":
    main()
