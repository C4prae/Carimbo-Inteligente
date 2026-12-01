"""
avaliar_pipeline.py
===================
Experimentos 2, 3 e 4 do relatório: roda o pipeline (smartstamp.SmartStamp, sem alterá-lo) sobre uma
base sintética que tem GABARITO (metadados gravados pelo gerador em <saida>/Stamps/*_metadados.json)
e mede cada área do pipeline.

  Experimento 2 — Extração do carimbo (Área 1: steps 1 e 2)
      * detecção: IoU entre as caixas do YOLO e a caixa real de cada carimbo; acerto com IoU >= 0,5
        nos limiares de confiança usados pelo código (0,75 = recorte; 0,30 = apagado antes do OCR);
      * limpeza: precisão, revocação e F1 dos pixels de tinta da máscara binarizada (a que vai para o
        OCR) contra a tinta real do carimbo (canal alfa do PNG gerado), comparados a uma binarização
        de Otsu simples do mesmo recorte (linha de base).

  Experimento 3 — OCR (Área 2: steps 3 e 4), para os DOIS motores
      * Tesseract (documento): acerto e CER de cada campo do cartório contra o texto do PDF sintético;
        confiança do Tesseract (média e mínima das palavras que formam o valor);
      * RapidOCR (carimbos): CER de cada linha impressa no carimbo (texto reconstruído com o próprio
        gerador a partir do layout sorteado); acerto e CER de cada campo; confiança do RapidOCR;
        ablação: OCR da máscara inteira, sem desenrolar o carimbo redondo nem endireitar o retangular.

  Experimento 4 — Análise cruzada / PLN (Área 3: step 5)
      * veredito x gabarito de adulteração (matriz de confusão, Precisão, Recall, F1);
      * para cada campo adulterado: alerta, aviso ou não detectado (e por quê);
      * alertas em campos que não foram adulterados (falsos alertas).

Uso (na raiz do projeto, com o venv):
    python avaliacao/avaliar_pipeline.py rodar --saida saida_fluxo --nome A --trabalho <pasta temporária>
    python avaliacao/avaliar_pipeline.py rodar --saida ../certidoes/saida_fluxo --nome B --trabalho <...>
    python avaliacao/avaliar_pipeline.py resumir --nome A --nome B

Os registros por documento vão para avaliacao/resultados/<nome>.jsonl e o resumo para
avaliacao/resultados/resumo.json (e é impresso na tela).
"""
import argparse
import contextlib
import dataclasses
import io
import json
import re
import statistics
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "Carimbos"))

import pymupdf  # noqa: E402
import pytesseract  # noqa: E402

import gerar_carimbo as gc  # noqa: E402
import smartstamp as ss  # noqa: E402

RESULTADOS = Path(__file__).resolve().parent / "resultados"
CAMPOS = ss.CAMPOS_CARTORIO
NOME_GT = {"titulo": "nome_cartorio"}            # nome do campo no gerador -> nome no pipeline
CHAVE_GT = {"nome_cartorio": "titulo"}            # inverso
LIMIAR_ALFA = 96                                  # alfa (0-255) a partir do qual o pixel do PNG é tinta
IOU_ACERTO = 0.5

AUX = ss.SmartStamp.__new__(ss.SmartStamp)        # só para usar as funções de texto do pipeline


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def norm(t):
    return AUX._normaliza(str(t or ""))


def lev(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    ant = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        atual = [i]
        for j, cb in enumerate(b, 1):
            atual.append(min(ant[j] + 1, atual[j - 1] + 1, ant[j - 1] + (ca != cb)))
        ant = atual
    return ant[-1]


def cer(pred, gt):
    """CER entre textos normalizados (minúsculas, sem acento, só letras/dígitos), limitado a 1."""
    p, g = norm(pred), norm(gt)
    return min(1.0, lev(p, g) / max(1, len(g)))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    uniao = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uniao if uniao > 0 else 0.0


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def resolver(caminho, *bases):
    caminho = str(caminho).replace("\\", "/")
    for b in bases:
        p = (Path(b) / caminho).resolve()
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------- #
# Gabarito
# --------------------------------------------------------------------------- #
def gabarito_documento(meta, pdf):
    """Dados do cartório IMPRESSOS no documento, conferidos contra o texto do PDF."""
    dados, origem = meta.get("dados_finais", {}), meta.get("origem_dos_campos", {})
    gt = {}
    for k, v in dados.items():
        campo = NOME_GT.get(k, k)
        if campo in CAMPOS and v and origem.get(k, "extraido") == "extraido":
            gt[campo] = str(v)
    texto = ""
    if pdf:
        with pymupdf.open(pdf) as d:
            texto = d[meta.get("pagina", 0)].get_text().replace("­", "-")
    m = re.search(r"\d{6}\.\d{2}\.\d{2}\.\d{4}\.\d\.\d{5}\.\d{3}\.\d{7}-\d{2}", texto)
    if m:
        gt["matricula"] = m.group(0)
    tn = norm(texto)
    verificado = {}
    for c, v in gt.items():
        if c == "data_emissao":
            verificado[c] = any(AUX.interpretar_data(l) == v for l in texto.splitlines())
        else:
            verificado[c] = bool(norm(v)) and norm(v) in tn
    return {c: v for c, v in gt.items() if verificado[c]}, sorted(c for c in gt if not verificado[c])


def texto_e_campos_do_carimbo(c):
    """Reconstrói, com o próprio gerador, as linhas impressas no carimbo e os campos que ele mostra."""
    d = gc.DadosCartorio.from_dict(c["dados"])
    nomes = {f.name for f in dataclasses.fields(gc.LayoutCarimbo)}
    L = gc.LayoutCarimbo(**{k: (tuple(v) if k == "ordem" else v) for k, v in c["layout"].items() if k in nomes})
    pres = set()
    if c["tipo"] == "retangular":
        itens = gc._linhas_retangular(d, L, 1000, 900, True)
        linhas = [{"texto": t, "parte": "linha"} for tp, t, _, _ in itens if tp == "t"]
        for b in L.ordem:
            if b == "titulo":
                pres.add("nome_cartorio")
            elif b == "serventia":
                pres |= {"cns", "cidade", "uf"}
                if L.data_na_serventia and d.data_emissao:
                    pres.add("data_emissao")
            elif b == "responsavel":
                pres.add("oficial")
                if L.mostrar_cargo:
                    pres.add("cargo")
                if d.escrevente and L.mostrar_escrevente:
                    pres.add("escrevente")
            elif b == "endereco" and d.endereco:
                pres.add("endereco")
            elif b == "data" and d.data_emissao and not L.data_na_serventia:
                pres.add("data_emissao")
        return linhas, pres

    # redondo: mesma lógica de gc._desenhar_redondo para escolher os textos dos arcos
    D = 1000
    R = D / 2 - D * 0.02
    r_txt = R * 0.815
    titulo, oficial = d.titulo.upper(), d.oficial.upper()
    local = gc._fmt_local(d.cidade, d.uf, L.forma_local).upper()
    data = gc._fmt_data(d.data_emissao, "numerico" if L.formato_data == "extenso" else L.formato_data)
    cns = f"{L.rotulo_cns} {d.cns}".upper()
    sep = L.separador_linha
    sup = f"REGISTRO CIVIL - {oficial}" if L.arco_superior == "curto_oficial" else titulo
    fs_sup = min(gc._fs_para_arco(sup, r_txt, 190), R * 0.20)
    if fs_sup < 0.095 * R and sup != titulo:
        sup = titulo
        fs_sup = min(gc._fs_para_arco(sup, r_txt, 190), R * 0.20)
    mapa = {"local": local, "cns_local": f"{cns}{sep}{local}", "oficial": oficial,
            "local_data": f"{local}{sep}{data}", "data": data, "cns": cns}
    chave_inf = L.arco_inferior if L.arco_inferior in mapa else "local"
    inf = mapa[chave_inf]
    if min(fs_sup, gc._fs_para_arco(inf, r_txt, 120)) < 0.085 * R and inf != local:
        inf, chave_inf = local, "local"
    linhas = [{"texto": sup, "parte": "arco_superior"}, {"texto": inf, "parte": "arco_inferior"}]
    linhas += [{"texto": it[1], "parte": "miolo"} for it in gc._itens_centro(d, L, True) if it[0] == "texto"]
    pres |= {"nome_cartorio"} if sup == titulo else {"oficial"}
    pres |= {"local": {"cidade", "uf"}, "cns_local": {"cns", "cidade", "uf"}, "oficial": {"oficial"},
             "local_data": {"cidade", "uf", "data_emissao"}, "data": {"data_emissao"}, "cns": {"cns"}}[chave_inf]
    pres |= {"data": {"data_emissao"}, "cidade": {"cidade", "uf", "cns"}, "cns_cidade": {"cns", "cidade"},
             "cargo": {"cargo", "cns"}}.get(L.centro, {"cns"})
    return linhas, pres


def gabarito_carimbos(meta, raiz_saida):
    out = []
    for c in meta.get("carimbos", []):
        p = c.get("posicao")
        if not c.get("aplicado") or not p:
            continue
        png = cv2.imread(str(raiz_saida / c["arquivo"].replace("\\", "/")), cv2.IMREAD_UNCHANGED)
        alfa = png[..., 3]
        w, h = int(p["largura_px"]), int(p["altura_px"])
        if alfa.shape[:2] != (h, w):
            alfa = cv2.resize(alfa, (w, h), interpolation=cv2.INTER_LINEAR)
        ys, xs = np.nonzero(alfa >= LIMIAR_ALFA)
        x0, y0 = int(p["x"]), int(p["y"])
        alteracoes = c.get("alteracoes") or c.get("erros") or []
        try:
            linhas, presentes = texto_e_campos_do_carimbo(c)
        except Exception:                                    # layout ausente/inesperado
            linhas, presentes = [], set()
        out.append({
            "nome": c.get("nome") or c["tipo"], "tipo": c["tipo"], "x0": x0, "y0": y0, "alfa": alfa,
            "caixa": (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1),
            "dados": c["dados"], "alteracoes": alteracoes,
            "alterados": sorted({NOME_GT.get(a["campo"], a["campo"]) for a in alteracoes}),
            "linhas": linhas, "presentes": sorted(presentes), "ruido": c.get("ruido"),
            "cobertura_texto": p.get("cobertura_texto", 0.0),
        })
    return out


# --------------------------------------------------------------------------- #
# Execução do pipeline com pastas próprias por documento
# --------------------------------------------------------------------------- #
CAPTURA = {}


def preparar_pipeline():
    """Modelo YOLO carregado uma vez; captura a saída do Tesseract e os valores brutos do step 3."""
    modelo = ss.YOLO(str(RAIZ / ss.MODELO_YOLO))
    ss.YOLO = lambda *_a, **_k: modelo
    ss.SALVAR_ETAPAS_LIMPEZA = False

    original_itd = pytesseract.image_to_data

    def image_to_data(*a, **k):
        r = original_itd(*a, **k)
        CAPTURA["tesseract"] = r
        return r
    ss.pytesseract.image_to_data = image_to_data

    original_ext = ss.SmartStamp.extrair_cartorio_do_ocr

    def extrair(self, segmentos):
        r = original_ext(self, segmentos)
        CAPTURA["bruto_doc"] = dict(r)
        return r
    ss.SmartStamp.extrair_cartorio_do_ocr = extrair


def usar_pastas(raiz):
    ss.STEPS_DIR = raiz
    for i in range(6):
        setattr(ss, f"STEP{i}_DIR", raiz / f"step {i}")


def rodar_pipeline(img, pasta):
    usar_pastas(pasta / "steps")
    CAPTURA.clear()
    tempos, t = {}, time.perf_counter()

    def marca(nome):
        nonlocal t
        agora = time.perf_counter()
        tempos[nome] = round(agora - t, 3)
        t = agora

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        doc = ss.SmartStamp(img); marca("step0")
        doc.findStamp(); marca("step1_deteccao")
        doc.cropStamp(); marca("step1_recorte")
        doc.limpa_carimbos(); marca("step2_limpeza")
        doc.pln(); marca("step3_ocr_documento")
        r4 = doc.ocr_carimbo(); marca("step4_ocr_carimbo")
        r5 = doc.validacao_cruzada() if r4 is not None else None; marca("step5_validacao")
    tempos["total"] = round(sum(tempos.values()), 3)
    return doc, tempos, r5


# --------------------------------------------------------------------------- #
# Experimento 2 — detecção e limpeza
# --------------------------------------------------------------------------- #
def avaliar_extracao(doc, gts, img_bgr):
    caixas = [(tuple(map(float, b.xyxy[0].tolist())), float(b.conf[0])) for b in doc.results[0].boxes]
    det = []
    for g in gts:
        cand = [(iou(g["caixa"], cx), cf, i) for i, (cx, cf) in enumerate(caixas)]
        melhor = max(cand, default=(0.0, 0.0, None))
        acima = [c for c in cand if c[1] > ss.CONFIANCA_MINIMA_YOLO and c[0] >= IOU_ACERTO]
        det.append({
            "carimbo": g["nome"], "tipo": g["tipo"], "cobertura_texto": g["cobertura_texto"],
            "iou_melhor": round(melhor[0], 4), "conf_melhor": round(melhor[1], 4),
            "detectado_075": bool(acima), "iou_075": round(max(acima)[0], 4) if acima else None,
            "indice_075": max(acima)[2] if acima else None,
            "detectado_030": any(c[1] > ss.CONFIANCA_OCULTAR and c[0] >= IOU_ACERTO for c in cand),
        })
    usados = {d["indice_075"] for d in det if d["indice_075"] is not None}
    falsos = [i for i, (cx, cf) in enumerate(caixas) if cf > ss.CONFIANCA_MINIMA_YOLO
              and i not in usados and max((iou(g["caixa"], cx) for g in gts), default=0) < IOU_ACERTO]

    limpeza = []
    H, W = img_bgr.shape[:2]
    for d, g in zip(det, gts):
        i = d["indice_075"]
        if i is None:
            continue
        x1, y1, x2, y2 = map(int, caixas[i][0])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        binario = next(iter(sorted(ss.STEP2_DIR.glob(f"carimbo_{i}_conf_*_bin.png"))), None)
        if binario is None:
            limpeza.append({"carimbo": g["nome"], "tipo": g["tipo"], "falhou": True})
            continue
        gt = np.zeros((y2 - y1, x2 - x1), np.uint8)
        a = g["alfa"]
        ax1, ay1 = max(x1, g["x0"]), max(y1, g["y0"])
        ax2, ay2 = min(x2, g["x0"] + a.shape[1]), min(y2, g["y0"] + a.shape[0])
        if ax2 > ax1 and ay2 > ay1:
            gt[ay1 - y1:ay2 - y1, ax1 - x1:ax2 - x1] = a[ay1 - g["y0"]:ay2 - g["y0"], ax1 - g["x0"]:ax2 - g["x0"]]
        gt = gt >= LIMIAR_ALFA
        pred = cv2.resize(cv2.imread(str(binario), cv2.IMREAD_GRAYSCALE), (x2 - x1, y2 - y1),
                          interpolation=cv2.INTER_AREA) < 128
        cinza = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        otsu = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0

        def pixels(m):
            tp = int((m & gt).sum())
            return prf(tp, int((m & ~gt).sum()), int((~m & gt).sum()))
        p, r, f = pixels(pred)
        po, ro, fo = pixels(otsu)
        limpeza.append({"carimbo": g["nome"], "tipo": g["tipo"], "falhou": False,
                        "cobertura_texto": g["cobertura_texto"],
                        "pipeline": {"precisao": p, "recall": r, "f1": f},
                        "otsu": {"precisao": po, "recall": ro, "f1": fo}})
    return {"caixas": [{"conf": round(cf, 4)} for _, cf in caixas], "deteccao": det,
            "falsos_positivos_075": len(falsos), "limpeza": limpeza}


# --------------------------------------------------------------------------- #
# Experimento 3 — OCR (Tesseract e RapidOCR)
# --------------------------------------------------------------------------- #
def confianca_tesseract(dados, valor):
    """Confiança (0-1) das palavras do Tesseract que formam `valor` (menor e média)."""
    palavras = [(t.strip(), float(c)) for t, c in zip(dados["text"], dados["conf"])
                if (t or "").strip() and float(c) >= 0]
    alvo = str(valor).split()
    if not alvo or not palavras:
        return None, None
    melhor, inicio = 0, 0
    for i in range(len(palavras)):
        n = sum(1 for j, tk in enumerate(alvo) if i + j < len(palavras) and palavras[i + j][0] == tk)
        if n > melhor:
            melhor, inicio = n, i
    if not melhor:
        return None, None
    confs = [palavras[inicio + j][1] / 100 for j, tk in enumerate(alvo)
             if inicio + j < len(palavras) and palavras[inicio + j][0] == tk]
    return round(min(confs), 4), round(sum(confs) / len(confs), 4)


def avaliar_ocr_documento(registro3, gt_doc):
    dados, bruto = CAPTURA.get("tesseract"), CAPTURA.get("bruto_doc", {})
    lidos = registro3["cartorio"]
    campos = []
    for c, v in gt_doc.items():
        pred = lidos.get(c, ss.NAO_ENCONTRADO)
        achado = pred != ss.NAO_ENCONTRADO
        cmin = cmed = None
        if dados and bruto.get(c):
            cmin, cmed = confianca_tesseract(dados, bruto[c])
        campos.append({"campo": c, "gt": v, "pred": pred, "lido": achado,
                       "correto": achado and norm(pred) == norm(v),
                       "cer": cer(pred, v) if achado else 1.0, "conf_min": cmin, "conf_media": cmed})
    palavras = [float(cf) / 100 for t, cf in zip(dados["text"], dados["conf"])
                if (t or "").strip() and float(cf) >= 0] if dados else []
    return {"tipo_documento": registro3["tipo"], "campos": campos,
            "conf_media_palavras": round(float(np.mean(palavras)), 4) if palavras else None}


def cer_linhas(gt_linhas, ocr_textos):
    """Para cada linha impressa, o menor CER entre as linhas lidas (ou duas lidas seguidas)."""
    cand = list(ocr_textos) + [a + " " + b for a, b in zip(ocr_textos, ocr_textos[1:])]
    out = []
    for l in gt_linhas:
        g = norm(l["texto"])
        if not g:
            continue
        erro = min((lev(norm(c), g) for c in cand), default=len(g))
        out.append({"parte": l["parte"], "texto": l["texto"], "chars": len(g), "erros": min(erro, len(g))})
    return out


def avaliar_ocr_carimbos(registro4, extracao, gts):
    por_arquivo = {c["arquivo"]: c for c in registro4["carimbos"]} if registro4 else {}
    motor = ss.SmartStamp._motor_ocr_carimbo()
    saida = []
    for d, g in zip(extracao["deteccao"], gts):
        i = d["indice_075"]
        if i is None:
            continue
        lido = next((c for nome, c in por_arquivo.items() if nome.startswith(f"carimbo_{i}_conf_")), None)
        if lido is None:
            continue
        textos = [l["texto"] for l in lido["linhas_lidas"]]
        linhas = cer_linhas(g["linhas"], textos)

        # ablação: a máscara inteira, sem desenrolar (redondo) nem endireitar (retangular)
        binario = ss.STEP2_DIR / lido["arquivo"]
        img = cv2.imread(str(binario), cv2.IMREAD_GRAYSCALE)
        crus = [t for t, _ in ss.SmartStamp._ler_texto(motor, ss.SmartStamp._ajustar_tamanho(img))]
        linhas_sem = cer_linhas(g["linhas"], crus)

        bruto = AUX.extrair_cartorio_do_carimbo(textos)
        validos = AUX.validar_cartorio(bruto)
        confs = AUX._confianca_dos_campos(lido["linhas_lidas"], bruto)
        campos = []
        for c in g["presentes"]:
            v = g["dados"].get(CHAVE_GT.get(c, c), "")
            if not v:
                continue
            pred = lido["dados"].get(c, ss.NAO_ENCONTRADO)
            status = "ilegivel" if pred == ss.ILEGIVEL else "nao_encontrado" if pred == ss.NAO_ENCONTRADO else "lido"
            campos.append({
                "campo": c, "gt": v, "pred": pred, "status": status,
                "correto": status == "lido" and norm(pred) == norm(v),
                "cer": cer(pred, v) if status == "lido" else None,
                "conf": round(confs[c], 4) if c in confs else None,
                # valor que seria aceito se não houvesse limiar de legibilidade
                "sem_limiar_correto": bool(validos.get(c)) and norm(validos[c]) == norm(v),
                "alterado": c in g["alterados"],
            })
        saida.append({"carimbo": g["nome"], "tipo": g["tipo"], "formato_detectado": lido["formato"],
                      "ruido": g["ruido"], "linhas": linhas, "linhas_sem_geometria": linhas_sem,
                      "conf_linhas": [l["confianca"] for l in lido["linhas_lidas"]], "campos": campos})
    return saida


# --------------------------------------------------------------------------- #
# Experimento 4 — análise cruzada (PLN)
# --------------------------------------------------------------------------- #
def avaliar_validacao(r5, gts, extracao, ocr_carimbos):
    alterados = sorted({c for g in gts for c in g["alterados"]})
    campos5 = {c["campo"]: c for c in (r5 or {}).get("campos", [])}
    lidos = {(o["carimbo"]): {c["campo"]: c for c in o["campos"]} for o in ocr_carimbos}
    detectados = {d["carimbo"]: d["detectado_075"] for d in extracao["deteccao"]}
    eventos = []
    for g in gts:
        for c in g["alterados"]:
            impresso = c in g["presentes"]
            leitura = lidos.get(g["nome"], {}).get(c)
            nivel = campos5.get(c, {}).get("nivel")
            if not impresso:
                motivo = "nao_impresso"
            elif not detectados.get(g["nome"]):
                motivo = "carimbo_nao_detectado"
            elif not leitura or leitura["status"] != "lido":
                motivo = "campo_nao_lido" if not leitura or leitura["status"] == "nao_encontrado" else "campo_ilegivel"
            else:
                motivo = "lido"
            eventos.append({"carimbo": g["nome"], "campo": c, "impresso": impresso, "motivo": motivo,
                            "nivel": nivel, "situacao": campos5.get(c, {}).get("situacao")})
    falsos = [c for c, v in campos5.items() if v.get("nivel") == "alerta" and c not in alterados]
    avisos_indevidos = [c for c, v in campos5.items() if v.get("nivel") == "aviso" and c not in alterados]
    return {"adulterado": bool(alterados), "campos_alterados": alterados,
            "veredito": (r5 or {}).get("veredito", "SEM VEREDITO"), "eventos": eventos,
            "falsos_alertas": falsos, "avisos_sem_alteracao": avisos_indevidos}


# --------------------------------------------------------------------------- #
# Laço principal
# --------------------------------------------------------------------------- #
def rodar(args):
    raiz_saida = Path(args.saida).resolve()
    trabalho = Path(args.trabalho).resolve() / args.nome
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    destino = RESULTADOS / f"{args.nome}.jsonl"
    feitos = set()
    if destino.exists() and not args.refazer:
        feitos = {json.loads(l)["documento"] for l in destino.read_text(encoding="utf-8").splitlines() if l}
    else:
        destino.write_text("", encoding="utf-8")
    preparar_pipeline()

    metas = sorted((raiz_saida / "Stamps").glob("*_metadados.json"))
    if args.limite:
        metas = metas[:args.limite]
    for n, arq in enumerate(metas, 1):
        meta = json.loads(arq.read_text(encoding="utf-8"))
        img = resolver(meta["documento_carimbado"], raiz_saida)
        if img is None or img.name in feitos:
            continue
        t0 = time.perf_counter()
        try:
            pdf = resolver(meta["pdf"], raiz_saida.parent, raiz_saida.parent / "Carimbos", RAIZ)
            gt_doc, nao_verificados = gabarito_documento(meta, pdf)
            gts = gabarito_carimbos(meta, raiz_saida)
            doc, tempos, r5 = rodar_pipeline(img, trabalho / img.stem)
            img_bgr = cv2.imread(str(img))
            extracao = avaliar_extracao(doc, gts, img_bgr)
            r3 = json.loads((ss.STEP3_DIR / f"{doc.img_path.stem}_conteudo.json").read_text(encoding="utf-8"))
            a4 = ss.STEP4_DIR / f"{doc.img_path.stem}_carimbos.json"
            r4 = json.loads(a4.read_text(encoding="utf-8")) if a4.exists() else None
            ocr_doc = avaliar_ocr_documento(r3, gt_doc)
            ocr_car = avaliar_ocr_carimbos(r4, extracao, gts)
            validacao = avaliar_validacao(r5, gts, extracao, ocr_car)
            registro = {"documento": img.name, "base": args.nome,
                        "variante": meta.get("variante") or ("adulterado" if validacao["adulterado"] else "correto"),
                        "tipos": [g["tipo"] for g in gts], "gt_doc_nao_verificados": nao_verificados,
                        "tempos": tempos, "extracao": extracao, "ocr_documento": ocr_doc,
                        "ocr_carimbos": ocr_car, "validacao": validacao}
        except Exception as e:
            registro = {"documento": img.name, "base": args.nome, "erro": repr(e),
                        "traceback": traceback.format_exc()[-1500:]}
        with destino.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False, default=float) + "\n")
        print(f"[{n}/{len(metas)}] {img.name}: "
              f"{registro.get('validacao', {}).get('veredito', registro.get('erro'))} "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)


# --------------------------------------------------------------------------- #
# Resumo
# --------------------------------------------------------------------------- #
def media(v):
    v = [x for x in v if x is not None]
    return round(statistics.mean(v), 4) if v else None


def faixa(conf):
    if conf is None:
        return "sem confiança"
    return "< 0,70" if conf < 0.70 else "0,70 a 0,90" if conf < 0.90 else ">= 0,90"


def resumir_base(regs):
    ok = [r for r in regs if "erro" not in r]
    res = {"documentos": len(regs), "com_erro": len(regs) - len(ok)}

    # ---------------- Exp. 2
    det = [d for r in ok for d in r["extracao"]["deteccao"]]
    e2 = {}
    for tipo in ("redondo", "retangular", "todos"):
        ds = [d for d in det if tipo == "todos" or d["tipo"] == tipo]
        if not ds:
            continue
        e2[tipo] = {
            "carimbos": len(ds),
            "recall_075": round(sum(d["detectado_075"] for d in ds) / len(ds), 4),
            "recall_030": round(sum(d["detectado_030"] for d in ds) / len(ds), 4),
            "iou_medio_detectados": media([d["iou_075"] for d in ds]),
            "iou_medio_melhor_caixa": media([d["iou_melhor"] for d in ds]),
            "conf_media_melhor_caixa": media([d["conf_melhor"] for d in ds]),
        }
    tp = sum(d["detectado_075"] for d in det)
    fp = sum(r["extracao"]["falsos_positivos_075"] for r in ok)
    e2["todos"]["precisao_075"] = round(tp / (tp + fp), 4) if tp + fp else None
    sobre = [d for d in det if (d["cobertura_texto"] or 0) > 0]
    livre = [d for d in det if not (d["cobertura_texto"] or 0) > 0]
    e2["sobre_texto"] = {"carimbos": len(sobre), "recall_075": round(sum(d["detectado_075"] for d in sobre) / len(sobre), 4) if sobre else None}
    e2["espaco_livre"] = {"carimbos": len(livre), "recall_075": round(sum(d["detectado_075"] for d in livre) / len(livre), 4) if livre else None}
    limp = [l for r in ok for l in r["extracao"]["limpeza"] if not l["falhou"]]
    e2["limpeza"] = {
        "carimbos": len(limp),
        "falhas": sum(l["falhou"] for r in ok for l in r["extracao"]["limpeza"]),
    }
    for tipo in ("redondo", "retangular", "todos"):
        ls = [l for l in limp if tipo == "todos" or l["tipo"] == tipo]
        if ls:
            e2["limpeza"][tipo] = {m: {k: media([l[m][k] for l in ls]) for k in ("precisao", "recall", "f1")}
                                   for m in ("pipeline", "otsu")}
    ls = [l for l in limp if (l["cobertura_texto"] or 0) > 0]
    if ls:
        e2["limpeza"]["sobre_texto"] = {m: {"f1": media([l[m]["f1"] for l in ls])} for m in ("pipeline", "otsu")}
    res["exp2_extracao"] = e2

    # ---------------- Exp. 3
    cd = [c for r in ok for c in r["ocr_documento"]["campos"]]
    tess = {"campos_avaliados": len(cd),
            "acerto": round(sum(c["correto"] for c in cd) / len(cd), 4) if cd else None,
            "encontrados": round(sum(c["lido"] for c in cd) / len(cd), 4) if cd else None,
            "cer_medio": media([c["cer"] for c in cd]),
            "conf_media_palavras": media([r["ocr_documento"]["conf_media_palavras"] for r in ok]),
            "tipo_nascimento": round(sum(r["ocr_documento"]["tipo_documento"] == "nascimento" for r in ok) / len(ok), 4),
            "por_campo": {}, "por_faixa_conf": {}}
    for c in CAMPOS:
        cs = [x for x in cd if x["campo"] == c]
        if cs:
            tess["por_campo"][c] = {"n": len(cs), "acerto": round(sum(x["correto"] for x in cs) / len(cs), 4),
                                    "cer": media([x["cer"] for x in cs])}
    achados = [x for x in cd if x["lido"]]
    tess["aceitos_pelo_comparador"] = round(sum(AUX.comparar_campo(x["campo"], x["gt"], x["pred"], None, ss.CONFIANCA_ALTA)[0] != "divergente" for x in achados) / max(1, len(achados)), 4)
    for x in cd:
        fx = faixa(x["conf_min"])
        b = tess["por_faixa_conf"].setdefault(fx, {"n": 0, "corretos": 0})
        b["n"] += 1
        b["corretos"] += x["correto"]
    for b in tess["por_faixa_conf"].values():
        b["acerto"] = round(b["corretos"] / b["n"], 4)

    oc = [o for r in ok for o in r["ocr_carimbos"]]
    rap = {"carimbos_lidos": len(oc)}
    for tipo in ("redondo", "retangular", "todos"):
        os_ = [o for o in oc if tipo == "todos" or o["tipo"] == tipo]
        if not os_:
            continue
        com = [l for o in os_ for l in o["linhas"]]
        sem = [l for o in os_ for l in o["linhas_sem_geometria"]]
        rap[tipo] = {
            "carimbos": len(os_),
            "cer_linhas": round(sum(l["erros"] for l in com) / max(1, sum(l["chars"] for l in com)), 4),
            "cer_linhas_sem_geometria": round(sum(l["erros"] for l in sem) / max(1, sum(l["chars"] for l in sem)), 4),
            "linhas_cer_ate_20": round(sum(l["erros"] / l["chars"] <= 0.2 for l in com) / max(1, len(com)), 4),
            "conf_media_linhas": media([c for o in os_ for c in o["conf_linhas"]]),
            "formato_correto": round(sum(o["formato_detectado"] == o["tipo"] for o in os_) / len(os_), 4),
        }
        if tipo == "redondo":
            for parte in ("arco_superior", "arco_inferior", "miolo"):
                p_ = [l for l in com if l["parte"] == parte]
                s_ = [l for l in sem if l["parte"] == parte]
                rap[tipo][f"cer_{parte}"] = round(sum(l["erros"] for l in p_) / max(1, sum(l["chars"] for l in p_)), 4)
                rap[tipo][f"cer_{parte}_sem_geometria"] = round(sum(l["erros"] for l in s_) / max(1, sum(l["chars"] for l in s_)), 4)
    cc = [c for o in oc for c in o["campos"]]
    rap["campos"] = {"n": len(cc)}
    for st in ("lido", "ilegivel", "nao_encontrado"):
        rap["campos"][st] = round(sum(c["status"] == st for c in cc) / max(1, len(cc)), 4)
    lidos = [c for c in cc if c["status"] == "lido"]
    rap["campos"]["acerto_entre_lidos"] = round(sum(c["correto"] for c in lidos) / max(1, len(lidos)), 4)
    rap["campos"]["acerto_total"] = round(sum(c["correto"] for c in cc) / max(1, len(cc)), 4)
    rap["campos"]["cer_medio_lidos"] = media([c["cer"] for c in lidos])
    # o que o comparador do step 5 faria com a leitura, comparada ao valor real do carimbo
    situacoes = [AUX.comparar_campo(c["campo"], c["gt"], c["pred"], c["conf"], ss.CONFIANCA_ALTA)[0] for c in lidos]
    rap["campos"]["lidos_aceitos_pelo_comparador"] = round(sum(s != "divergente" for s in situacoes) / max(1, len(situacoes)), 4)
    rap["campos"]["lidos_divergentes"] = round(sum(s == "divergente" for s in situacoes) / max(1, len(situacoes)), 4)
    rap["por_campo"] = {}
    for c in CAMPOS:
        cs = [x for x in cc if x["campo"] == c]
        if cs:
            ls_ = [x for x in cs if x["status"] == "lido"]
            rap["por_campo"][c] = {"n": len(cs), "lido": round(len(ls_) / len(cs), 4),
                                   "acerto": round(sum(x["correto"] for x in cs) / len(cs), 4),
                                   "aceitos_entre_lidos": round(sum(AUX.comparar_campo(c, x["gt"], x["pred"], x["conf"], ss.CONFIANCA_ALTA)[0] != "divergente" for x in ls_) / len(ls_), 4) if ls_ else None,
                                   "cer_lidos": media([x["cer"] for x in ls_])}
    rap["por_faixa_conf"] = {}
    for x in cc:
        if x["conf"] is None:
            continue
        b = rap["por_faixa_conf"].setdefault(faixa(x["conf"]), {"n": 0, "valor_correto": 0})
        b["n"] += 1
        b["valor_correto"] += x["sem_limiar_correto"]
    for b in rap["por_faixa_conf"].values():
        b["acerto"] = round(b["valor_correto"] / b["n"], 4)
    res["exp3_ocr"] = {"tesseract": tess, "rapidocr": rap}

    # ---------------- Exp. 4
    vs = [r["validacao"] for r in ok]
    pos = [v["veredito"] == "INCONSISTENTE" for v in vs]
    gt = [v["adulterado"] for v in vs]
    tp = sum(p and g for p, g in zip(pos, gt))
    fp = sum(p and not g for p, g in zip(pos, gt))
    fn = sum(g and not p for p, g in zip(pos, gt))
    tn = sum(not p and not g for p, g in zip(pos, gt))
    p, r, f = prf(tp, fp, fn)
    rev = [v["veredito"] != "CONSISTENTE" for v in vs]
    tp2 = sum(a and g for a, g in zip(rev, gt))
    fp2 = sum(a and not g for a, g in zip(rev, gt))
    fn2 = sum(g and not a for a, g in zip(rev, gt))
    p2, r2, f2 = prf(tp2, fp2, fn2)
    vered = {}
    for v in vs:
        k = "adulterados" if v["adulterado"] else "corretos"
        vered.setdefault(k, {}).setdefault(v["veredito"], 0)
        vered[k][v["veredito"]] += 1
    ev = [e for v in vs for e in v["eventos"]]
    motivos = {}
    for e in ev:
        m = motivos.setdefault(e["motivo"], {"n": 0, "alerta": 0, "aviso": 0, "nada": 0})
        m["n"] += 1
        m[e["nivel"] if e["nivel"] in ("alerta", "aviso") else "nada"] += 1
    detectaveis = [e for e in ev if e["motivo"] == "lido"]
    falsos = {}
    for v in vs:
        for c in v["falsos_alertas"]:
            falsos[c] = falsos.get(c, 0) + 1
    res["exp4_pln"] = {
        "documentos": len(vs), "adulterados": sum(gt), "corretos": len(gt) - sum(gt),
        "matriz_inconsistente": {"vp": tp, "fp": fp, "fn": fn, "vn": tn},
        "inconsistente": {"precisao": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)},
        "qualquer_ressalva": {"vp": tp2, "fp": fp2, "fn": fn2, "precisao": round(p2, 4), "recall": round(r2, 4), "f1": round(f2, 4)},
        "vereditos": vered,
        "alteracoes": len(ev), "alteracoes_por_motivo": motivos,
        "recall_campo_alerta_total": round(sum(e["nivel"] == "alerta" for e in ev) / max(1, len(ev)), 4),
        "recall_campo_alerta_lidas": round(sum(e["nivel"] == "alerta" for e in detectaveis) / max(1, len(detectaveis)), 4),
        "docs_corretos_com_falso_alerta": sum(bool(v["falsos_alertas"]) for v in vs if not v["adulterado"]),
        "falsos_alertas_por_campo": dict(sorted(falsos.items(), key=lambda x: -x[1])),
    }
    if any("variante" in r for r in ok):
        por_var = {}
        for r in ok:
            pv = por_var.setdefault(r["variante"], {"n": 0, "inconsistente": 0, "falso_alerta": 0})
            pv["n"] += 1
            pv["inconsistente"] += r["validacao"]["veredito"] == "INCONSISTENTE"
            pv["falso_alerta"] += bool(r["validacao"]["falsos_alertas"])
        res["exp4_pln"]["por_variante"] = por_var

    # ---------------- tempos
    tempos = {k: media([r["tempos"].get(k) for r in ok]) for k in ok[0]["tempos"]} if ok else {}
    tempos["total_max"] = max((r["tempos"]["total"] for r in ok), default=None)
    res["tempos_medios_s"] = tempos
    return res


def resumir(args):
    resumo = {}
    for nome in args.nome:
        regs = [json.loads(l) for l in (RESULTADOS / f"{nome}.jsonl").read_text(encoding="utf-8").splitlines() if l]
        resumo[nome] = resumir_base(regs)
    (RESULTADOS / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rodar")
    r.add_argument("--saida", required=True, help="pasta saida_fluxo da base (com docs/ e Stamps/)")
    r.add_argument("--nome", required=True, help="nome da base nos resultados (ex.: A)")
    r.add_argument("--trabalho", required=True, help="pasta para as saídas das etapas de cada documento")
    r.add_argument("--limite", type=int, default=0, help="processa só os N primeiros documentos")
    r.add_argument("--refazer", action="store_true", help="ignora resultados anteriores desta base")
    s = sub.add_parser("resumir")
    s.add_argument("--nome", action="append", required=True)
    a = ap.parse_args()
    rodar(a) if a.cmd == "rodar" else resumir(a)


if __name__ == "__main__":
    main()
