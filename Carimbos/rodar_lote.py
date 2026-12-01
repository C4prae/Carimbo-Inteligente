#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rodar_lote.py
=============
Roda o fluxo de carimbos (fluxo_carimbos.py) em vários PDFs de uma vez:
"teste (1).pdf", "teste (2).pdf", ... "teste (20).pdf".

Tudo vai para a mesma pasta de saída:
    saida_fluxo/docs/    -> "teste (n)_carimbado.png", "teste (n)_metadados.json"
    saida_fluxo/Stamps/  -> "teste (n)_carimbo_redondo.png", "teste (n)_carimbo_retangular.png"
                            (ou "_redondo_1/_2", "_retangular_1/_2" quando há dois do mesmo tipo)

Para cada PDF é sorteada uma combinação de carimbos (veja COMBINACOES): só redondo,
só retangular, ambos, dois redondos diferentes ou dois retangulares diferentes.

Exemplos
--------
    python rodar_lote.py                                  # PDFs na pasta atual, n de 1 a 20
    python rodar_lote.py --pasta C:\\meus_pdfs --saida resultado
    python rodar_lote.py --semente 100                    # reprodutível: o doc n usa a semente 100 + n
    python rodar_lote.py --inicio 5 --fim 8               # só "teste (5).pdf" a "teste (8).pdf"
    python rodar_lote.py --pasta ..\\documentos_sinteticos --todos   # todos os PDFs da pasta
    python rodar_lote.py --todos --prob-erro 0.3          # ~30% dos docs com carimbo de dados errados
    python rodar_lote.py --todos --prob-erro 1 --campos-erro cns,data_emissao --erro-em um
    python rodar_lote.py --modelo qwen3-vl:8b
"""
import argparse
import random
import re
import sys
import time
from pathlib import Path

import fluxo_carimbos as fc

# Combinações possíveis de carimbos por documento (uma é sorteada para cada PDF).
# Tipos repetidos geram carimbos diferentes entre si (layout e semente próprios).
COMBINACOES = {
    "so_redondo":       ("redondo",),
    "so_retangular":    ("retangular",),
    "ambos":            ("redondo", "retangular"),
    "dois_redondos":    ("redondo", "redondo"),
    "dois_retangulares": ("retangular", "retangular"),
}


def sortear_combinacao(semente=None):
    """Escolhe aleatoriamente uma das COMBINACOES. Com semente, o sorteio é reprodutível.
    Retorna (nome, tupla_de_tipos)."""
    nome = random.Random(semente).choice(list(COMBINACOES))
    return nome, COMBINACOES[nome]


def main():
    ap = argparse.ArgumentParser(description='Gera carimbos em "teste (n).pdf" para n de 1 a 20.')
    ap.add_argument("--pasta", default=".", help="pasta onde estão os PDFs (padrão: pasta atual)")
    ap.add_argument("--prefixo", default="teste", help='parte fixa do nome: "<prefixo> (n).pdf"')
    ap.add_argument("--todos", action="store_true",
                    help="processa TODOS os PDFs da pasta (ignora --prefixo, --inicio e --fim)")
    ap.add_argument("--inicio", type=int, default=1)
    ap.add_argument("--fim", type=int, default=20)
    ap.add_argument("--saida", default="saida_fluxo", help="pasta de saída (cria docs/ e Stamps/ dentro dela)")
    ap.add_argument("--modelo", default=fc.MODELO)
    ap.add_argument("--host", default=fc.OLLAMA_HOST)
    ap.add_argument("--semente", type=int, default=None,
                    help="semente base: o documento n usa semente+n (padrão: aleatória; fica gravada no JSON)")
    ap.add_argument("--prob-erro", type=float, default=0.0,
                    help="chance (0 a 1) de cada documento ter carimbo com dados ERRADOS de propósito (padrão 0)")
    ap.add_argument("--campos-erro", default=",".join(fc.gc.CAMPOS_ERRO),
                    help="campos que podem ser alterados (padrão: %(default)s)")
    ap.add_argument("--erro-em", choices=["sorteado", "um", "todos"], default="sorteado",
                    help="com 2 carimbos: errar em um só, em todos, ou sortear (padrão)")
    a = ap.parse_args()
    if not 0.0 <= a.prob_erro <= 1.0:
        ap.error("--prob-erro deve estar entre 0 e 1")
    campos_erro = [c.strip() for c in a.campos_erro.split(",") if c.strip()]
    invalidos = [c for c in campos_erro if c not in fc.gc.CAMPOS_ERRO]
    if invalidos:
        ap.error(f"campo(s) inválido(s) em --campos-erro: {invalidos}. Use: {', '.join(fc.gc.CAMPOS_ERRO)}")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    # Confere o Ollama e o modelo uma única vez (evita repetir o mesmo erro 20 vezes)
    try:
        fc.verificar_ollama(a.host, a.modelo)
    except (ConnectionError, RuntimeError) as e:
        print(f"ERRO: {e}", file=sys.stderr)
        raise SystemExit(1)

    if a.todos:                                    # todos os PDFs da pasta, em ordem natural (2 antes de 10)
        chave = lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]
        pdfs = sorted(Path(a.pasta).glob("*.pdf"), key=chave)
        if not pdfs:
            print(f"ERRO: nenhum PDF encontrado em {Path(a.pasta).resolve()}", file=sys.stderr)
            raise SystemExit(1)
    else:
        pdfs = [Path(a.pasta) / f"{a.prefixo} ({n}).pdf" for n in range(a.inicio, a.fim + 1)]

    resultados, t0 = [], time.time()
    for n, pdf in enumerate(pdfs, start=1 if a.todos else a.inicio):
        print(f"\n===== [{len(resultados) + 1}/{len(pdfs)}] {pdf.name} =====", flush=True)
        if not pdf.exists():
            print("  arquivo não encontrado, pulando")
            resultados.append((pdf.name, "NÃO ENCONTRADO", ""))
            continue
        semente_doc = None if a.semente is None else a.semente + n
        combinacao, tipos = sortear_combinacao(semente_doc)
        print(f"  combinação sorteada: {combinacao} -> {', '.join(tipos)}", flush=True)
        try:
            meta = fc.executar_fluxo(pdf, a.saida, modelo=a.modelo, host=a.host,
                                     semente=semente_doc, tipos=tipos, prob_erro=a.prob_erro,
                                     campos_erro=campos_erro, erro_em=a.erro_em)
            nao = [c.get("nome", c["tipo"]) for c in meta["carimbos"] if not c.get("aplicado")]
            errados = [f"{c['nome']}: " + ", ".join(x["campo"] for x in c["alteracoes"])
                       for c in meta["carimbos"] if c.get("alteracoes")]
            status = (f"ok [{combinacao}]"
                      + (" [ERRO PROPOSITAL - " + "; ".join(errados) + "]" if errados else "")
                      + ("" if not nao else " (sem espaço p/ " + ", ".join(nao) + ")"))
            resultados.append((pdf.name, status, ""))
        except ConnectionError as e:                       # Ollama caiu no meio: não adianta continuar
            print(f"ERRO: {e}", file=sys.stderr)
            resultados.append((pdf.name, "ERRO", str(e)))
            break
        except Exception as e:                             # um PDF com problema não derruba o lote
            print(f"  ERRO em {pdf.name}: {e}", file=sys.stderr)
            resultados.append((pdf.name, "ERRO", str(e)))

    print(f"\n===== RESUMO ({time.time() - t0:.0f}s) =====")
    for nome, status, erro in resultados:
        print(f"  {nome}: {status}{' - ' + erro if erro else ''}")
    ok = sum(1 for _, s, _ in resultados if s.startswith("ok"))
    print(f"\n{ok}/{len(resultados)} processados. Saída em: {Path(a.saida).resolve()}")
    raise SystemExit(0 if all(s.startswith("ok") for _, s, _ in resultados) else 1)


if __name__ == "__main__":
    main()