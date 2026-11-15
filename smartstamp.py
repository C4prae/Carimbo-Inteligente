import difflib
import glob
import json
import mimetypes
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass, replace
from datetime import date, datetime
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytesseract
from pydantic import BaseModel
from skimage.filters import threshold_otsu
from ultralytics import YOLO

STEPS_DIR = Path(__file__).parent / "steps"
STEP0_DIR = STEPS_DIR / "step 0"
STEP1_DIR = STEPS_DIR / "step 1"
STEP2_DIR = STEPS_DIR / "step 2"
STEP3_DIR = STEPS_DIR / "step 3"
STEP4_DIR = STEPS_DIR / "step 4"

SALVAR_ETAPAS_LIMPEZA = True     # salva uma imagem de cada etapa da limpeza em steps/step 2/etapas/
TRACO_LIMPEZA = 0.4              # espessura do traço do carimbo limpo: 0 = fino/aberto ... 1 = cheio


@dataclass
class ConfigLimpeza:
    """Parâmetros da limpeza do carimbo (limpa_carimbo)."""
    escala: float = 4.0            # super-resolução do recorte (Lanczos)
    lado_max: int = 2400           # limite do maior lado após a escala
    frac_fundo: float = 0.12       # janela do estimador de fundo (fração do menor lado)
    od_min: float = 0.25           # OD mínima para um pixel entrar na estimativa de tintas
    k_tintas: int = 3              # nº de tintas procuradas (carimbo + interferentes)
    cos_fusao: float = 0.985       # tintas mais parecidas que isso são fundidas
    area_min_rel: float = 2.5e-5   # componente menor que isso (fração da imagem) é ruído
    traco: float = TRACO_LIMPEZA   # espessura do traço: 0 = fino/aberto ... 1 = cheio
    margem: int = 24               # margem em px ao redor do carimbo na imagem final
    cor_saida: str = "tinta"       # "tinta" (cor estimada) | "preto" | "#RRGGBB"


class TipoDocumento(str, Enum):
    NASCIMENTO = "nascimento"
    OBITO = "obito"
    CASAMENTO = "casamento"
    DESCONHECIDO = "desconhecido"


class DadosCartorio(BaseModel):
    """Dados do cartório IMPRESSOS no documento (para cruzar com o que está nos carimbos)."""
    nome_cartorio: str = ""
    cns: str = ""
    matricula: str = ""
    oficial: str = ""
    escrevente: str = ""
    cargo: str = ""
    cidade: str = ""
    uf: str = ""
    endereco: str = ""
    data_emissao: str = ""


CAMPOS_CARTORIO = list(DadosCartorio.model_fields)
NAO_ENCONTRADO = "Dado não encontrado"     # valor gravado no campo que o OCR não conseguiu ler
ILEGIVEL = "ilegível"                      # step 4: o dado existe no carimbo, mas está ilegível

# Indícios de que um campo EXISTE no carimbo (rótulo impresso), mesmo que o valor não tenha
# sido lido: nesse caso o campo é marcado como ILEGIVEL em vez de NAO_ENCONTRADO.
_INDICIOS_CARIMBO = {
    "cns": r"\bCNS\b|SERVENTIA",
    "oficial": r"\bOFICIAL( TITULAR)?\s*:",
    "escrevente": r"ESCREVENTE[^:]{0,15}:|\bRESP\.?\s*:",
    "data_emissao": r"EMISS|EMITIDO|\bDATA\s*:",
    "endereco": r"\bCEP\b",
}


# --------------------------------------------------------------------------- #
# Regras de leitura do texto do OCR (step 3)
# --------------------------------------------------------------------------- #
# Rótulo impresso (normalizado: minúsculo, sem acento e sem pontuação) -> campo.
# A ordem importa: "nome do oficial escrevente" precisa ser testado antes de "nome do oficial".
ROTULOS = [
    ("escrevente", "nome do oficial escrevente"),
    ("oficial", "nome do oficial"),
    ("cidade_uf", "cidade uf"),
    ("data_emissao", "local e data de emissao"),
    ("endereco", "endereco"),
    ("cargo", "cargo"),
    ("cns", "cns"),
]
SIMILARIDADE_ROTULO = 0.85       # tolerância a erros do OCR na leitura dos rótulos (0 a 1)

# Valores conhecidos de títulos de cartório e cargos: leituras parecidas (OCR com letras
# trocadas/perdidas, ex.: "STRO CIVIL DAS PESSOAS NATURAIS", "JOFICIAL DE REGISTRO CIVIL")
# são corrigidas para o valor conhecido mais próximo.
TITULOS_CONHECIDOS = ["REGISTRO CIVIL DAS PESSOAS NATURAIS", "REGISTRO CIVIL DE PESSOAS NATURAIS",
                      "CARTÓRIO DE REGISTRO CIVIL", "OFÍCIO DE REGISTRO CIVIL"]
CARGOS_CONHECIDOS = ["OFICIAL DE REGISTRO CIVIL", "OFICIAL DO REGISTRO CIVIL", "REGISTRADOR CIVIL",
                     "OFICIAL TITULAR", "OFICIAL SUBSTITUTO", "OFICIAL INTERINO", "ESCREVENTE AUTORIZADO",
                     "ESCREVENTE", "TABELIÃO", "TABELIÃO SUBSTITUTO"]
SIMILARIDADE_CONHECIDO = 0.80    # quão parecida a leitura precisa ser para virar o valor conhecido


def _mais_parecido(txt, conhecidos, minimo=SIMILARIDADE_CONHECIDO):
    """Valor conhecido mais parecido com `txt` (comparando sem acento/pontuação) ou None."""
    t = _normaliza(txt)
    if not t:
        return None
    nota, melhor = max((difflib.SequenceMatcher(None, t, _normaliza(c)).ratio(), c) for c in conhecidos)
    return melhor if nota >= minimo else None


UFS = {"AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA",
       "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO"}

_NUMEROS = {
    "um": 1, "uma": 1, "primeiro": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5,
    "seis": 6, "sete": 7, "oito": 8, "nove": 9, "dez": 10, "onze": 11, "doze": 12, "treze": 13,
    "catorze": 14, "quatorze": 14, "quinze": 15, "dezesseis": 16, "dezessete": 17, "dezoito": 18,
    "dezenove": 19, "vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60,
    "setenta": 70, "oitenta": 80, "noventa": 90, "cem": 100, "cento": 100, "duzentos": 200,
    "trezentos": 300, "quatrocentos": 400, "quinhentos": 500, "seiscentos": 600,
    "setecentos": 700, "oitocentos": 800, "novecentos": 900,
}
_MESES = {m: i + 1 for i, m in enumerate(
    ["janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto",
     "setembro", "outubro", "novembro", "dezembro"])}

# Letras que o OCR costuma confundir com dígitos (aplicado só em campos numéricos)
_PARA_DIGITO = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "I": "1", "l": "1",
                              "|": "1", "!": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "G": "6"})
_RE_CARTORIO = r"REGISTRO CIVIL|OFICIO|CARTORIO|TABELIONATO"


def _sem_acento(txt):
    return "".join(c for c in unicodedata.normalize("NFD", txt) if unicodedata.category(c) != "Mn")


def _normaliza(txt):
    """'Cidade · UF' -> 'cidade uf' (minúsculo, sem acento, só letras e números)."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", _sem_acento(txt).lower()).split())


def _limpa(txt):
    """Remove restos das bordas das caixas (lidos como | [ ] _) e espaços extras."""
    txt = re.sub(r"[|\[\]{}_]+", " ", str(txt or ""))
    return " ".join(txt.split()).strip(" .,;:-—–")


def _titulo(txt):
    """'HELOISA PINTO LOPES' -> 'Heloisa Pinto Lopes' (de/da/do/das/dos/e ficam minúsculos)."""
    return " ".join(p.lower() if i and p.lower() in {"de", "da", "do", "das", "dos", "e"} else p.capitalize()
                    for i, p in enumerate(txt.split()))


def _numero_por_extenso(frase):
    """'dois mil e treze' -> 2013 | 'sete' -> 7 | '25' -> 25 | None se não entender."""
    tokens = [t for t in _normaliza(frase).split() if t != "e"]
    if not tokens:
        return None
    total = atual = 0
    for t in tokens:
        if t.isdigit():
            atual += int(t)
        elif t == "mil":
            total, atual = total + max(atual, 1) * 1000, 0
        elif t in _NUMEROS:
            atual += _NUMEROS[t]
        else:
            return None
    return total + atual


def interpretar_data(txt):
    """'07/07/2013', '7 de julho de 2013' ou 'São Paulo - SP, sete de julho de dois mil e treze'
    -> '07/07/2013'. Devolve '' se não reconhecer."""
    t = _limpa(txt)
    m = re.search(r"(?<!\d)(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4}|\d{2})(?!\d)", t)
    if m:
        dia, mes, ano = map(int, m.groups())
        if ano < 100:                                # ano com 2 dígitos (carimbos): 13 -> 2013, 98 -> 1998
            ano += 2000 if ano <= date.today().year % 100 else 1900
    else:
        m = re.search(r"^(.+?)\s+d[eo]\s+(\S+)\s+d[eo]\s+(.+)$", t.split(",")[-1].strip())
        if not m:
            return ""
        dia, ano = _numero_por_extenso(m.group(1)), _numero_por_extenso(m.group(3))
        mes = _MESES.get(_normaliza(m.group(2)))
    try:
        d = date(ano, mes, dia)
    except (TypeError, ValueError):
        return ""
    return d.strftime("%d/%m/%Y") if 1900 <= d.year <= date.today().year else ""


def separar_cidade_uf(txt):
    """'São Paulo - SP' -> ('São Paulo', 'SP'). Sem UF reconhecível -> (texto, '')."""
    t = _limpa(txt)
    m = re.match(r"^(.*?)\s*[-–—/·,|]\s*([A-Za-z]{2})\b", t)
    if m and m.group(2).upper() in UFS:
        return m.group(1).strip(), m.group(2).upper()
    return t, ""


def validar_cartorio(bruto):
    """
    Valida e normaliza os valores lidos pelo OCR. O que não passa na validação
    vira "" e conta como "não encontrado". Devolve um dict com as chaves de DadosCartorio.
    """
    g = lambda k: _limpa(bruto.get(k, ""))
    out = dict.fromkeys(CAMPOS_CARTORIO, "")

    mat = re.sub(r"\D", "", g("matricula").translate(_PARA_DIGITO))
    if len(mat) == 32:                               # formato oficial: 6.2.2.4.1.5.3.7-2
        partes, c = [], 0
        for n in (6, 2, 2, 4, 1, 5, 3, 7):
            partes.append(mat[c:c + n])
            c += n
        out["matricula"] = ".".join(partes) + "-" + mat[c:]

    cns = re.sub(r"\D", "", g("cns").translate(_PARA_DIGITO))
    if len(cns) == 6:
        out["cns"] = cns
    elif out["matricula"]:
        out["cns"] = mat[:6]                         # os 6 primeiros dígitos da matrícula são o CNS

    for campo in ("oficial", "escrevente"):
        nome = g(campo)
        if len(nome.split()) >= 2 and re.fullmatch(r"[A-Za-zÀ-ÿ'’.\- ]{5,80}", nome):
            out[campo] = _titulo(nome) if nome.isupper() else nome

    cargo = g("cargo").upper()
    conhecido = _mais_parecido(cargo, CARGOS_CONHECIDOS)
    if conhecido:
        out["cargo"] = conhecido
    elif re.search(r"OFICIAL|REGISTRADOR|ESCREVENTE|TABELI|SUBSTITUT", _sem_acento(cargo)):
        out["cargo"] = cargo

    nome_cartorio = g("nome_cartorio").upper()
    m = re.search(_RE_CARTORIO, _sem_acento(nome_cartorio))
    if m and not re.search(r"\d", nome_cartorio[:m.start()]):     # tira sujeira antes ("VARAS REGISTRO...")
        nome_cartorio = nome_cartorio[m.start():]
    conhecido = _mais_parecido(nome_cartorio, TITULOS_CONHECIDOS)
    if conhecido:
        out["nome_cartorio"] = conhecido
    elif m and len(nome_cartorio) <= 90:
        out["nome_cartorio"] = nome_cartorio

    uf = g("uf").upper()
    out["uf"] = uf if uf in UFS else ""
    cidade = g("cidade")
    if re.fullmatch(r"[A-Za-zÀ-ÿ'’\- ]{3,60}", cidade):
        out["cidade"] = _titulo(cidade) if cidade.isupper() else cidade

    endereco = g("endereco")
    out["endereco"] = endereco if len(endereco) >= 10 else ""

    out["data_emissao"] = interpretar_data(g("data_emissao"))
    return out


def classificar_por_texto(texto):
    """Classifica a certidão pelo texto do OCR: primeiro pelo título, depois por palavras-chave."""
    t = _normaliza(texto)
    for tipo in (TipoDocumento.NASCIMENTO, TipoDocumento.OBITO, TipoDocumento.CASAMENTO):
        if f"certidao de {tipo.value}" in t:
            return tipo
    pistas = {
        TipoDocumento.OBITO: ("falecido", "falecimento", "sepultamento", "causa da morte", "obito"),
        TipoDocumento.CASAMENTO: ("conjuge", "regime de bens", "casamento", "nubente"),
        TipoDocumento.NASCIMENTO: ("data de nascimento", "genitor", "naturalidade", "dnv", "nascimento"),
    }
    pontos = {tipo: sum(t.count(p) for p in ps) for tipo, ps in pistas.items()}
    melhor = max(pontos, key=pontos.get)
    return melhor if pontos[melhor] > 0 else TipoDocumento.DESCONHECIDO


def segmentos_ocr(dados):
    """
    Converte a saída de pytesseract.image_to_data em "segmentos": trechos de uma mesma linha
    do OCR, quebrados onde há um vão grande entre palavras (= colunas diferentes).
    Cada segmento: dict(texto, x, y, x2, y2, h, palavras=[(x, x2, texto), ...]).
    """
    linhas = {}
    for i, palavra in enumerate(dados["text"]):
        palavra = (palavra or "").strip()
        if not palavra or float(dados["conf"][i]) < 0:
            continue
        chave = (dados["block_num"][i], dados["par_num"][i], dados["line_num"][i])
        linhas.setdefault(chave, []).append((dados["left"][i], dados["top"][i],
                                             dados["width"][i], dados["height"][i], palavra))
    grupos = []
    for palavras in linhas.values():
        palavras.sort()
        atual = []
        for p in palavras:
            if atual:
                h = max(q[3] for q in atual)
                fim = max(q[0] + q[2] for q in atual)
                if p[0] - fim > 2.5 * h:            # vão grande -> outra coluna
                    grupos.append(atual)
                    atual = []
            atual.append(p)
        grupos.append(atual)
    return [{"texto": " ".join(p[4] for p in g),
             "x": min(p[0] for p in g), "y": min(p[1] for p in g),
             "x2": max(p[0] + p[2] for p in g), "y2": max(p[1] + p[3] for p in g),
             "h": max(p[3] for p in g),
             "palavras": [(p[0], p[0] + p[2], p[4]) for p in g]} for g in grupos]


def _pedacos(segmento, divisas=()):
    """
    Divide um segmento em pedaços nas bordas das caixas ("|", "[", "]" lidos como palavra),
    nos vãos maiores que 1,5x a altura do texto e nas `divisas` (posições x onde começa a
    coluna de outro rótulo da mesma linha). Devolve [(x_inicio, texto), ...].
    Cada pedaço é atribuído à coluna em que COMEÇA, o que funciona mesmo quando o OCR junta
    duas caixas vizinhas numa linha só ou erra a posição de um rótulo.
    """
    pedacos, atual, fim = [], [], None
    for x, x2, t in segmento["palavras"]:
        borda = re.fullmatch(r"[|\[\]{}!]+", t) is not None
        cruzou = any(fim is not None and atual and atual[-1][0] < d <= x for d in divisas)
        if atual and (borda or cruzou or x - fim > 1.5 * segmento["h"]):
            pedacos.append(atual)
            atual = []
        if not borda:
            atual.append((x, t))
        fim = x2
    if atual:
        pedacos.append(atual)
    return [(p[0][0], " ".join(t for _, t in p)) for p in pedacos]


def _qual_rotulo(texto):
    """Campo do rótulo se o segmento for um rótulo conhecido (tolerando erros do OCR); senão None."""
    t = _normaliza(texto)
    if not t:
        return None
    for campo, rotulo in ROTULOS:
        if t == rotulo or difflib.SequenceMatcher(None, t, rotulo).ratio() >= SIMILARIDADE_ROTULO:
            return campo
    return None


def extrair_cartorio_do_ocr(segmentos):
    """
    Regras sobre os segmentos do OCR. Devolve os valores brutos de cada campo:
      * campos com rótulo (CNS, Nome do Oficial, Cidade · UF, ...): o valor é o texto logo
        ABAIXO do rótulo, só com as palavras da coluna dele (do início do rótulo até o próximo
        rótulo à direita na mesma linha). Assim, quando o OCR junta duas colunas numa linha
        só (ex.: "Endereço" e "Cargo"), cada campo fica só com a sua parte;
      * matrícula: a sequência de 32 dígitos (com pontos/hífen) em qualquer lugar da página;
      * nome do cartório: no cabeçalho, a linha com "REGISTRO CIVIL", "OFÍCIO" ou "CARTÓRIO"
        (ou a mais parecida com um título conhecido, se o OCR perdeu letras).
    A página é percorrida de cima para baixo e vale a PRIMEIRA ocorrência de cada campo:
    os carimbos ficam no fim da página, então um resto de carimbo que o YOLO não cobriu
    (ex.: "REGISTRO CIVIL DAS PESSOAS NATURAIS") não substitui o texto impresso.
    """
    segmentos = sorted(segmentos, key=lambda s: (s["y"], s["x"]))
    rotulos = [(s, _qual_rotulo(s["texto"])) for s in segmentos]
    rotulos = [(s, c) for s, c in rotulos if c]
    # O Tesseract às vezes estica a caixa do rótulo para a esquerda (ex.: "Cargo" começando
    # bem antes de onde está). O início real é estimado pela borda direita menos a largura
    # máxima que o texto ocuparia (~0,9 x altura por letra; estimativa conservadora).
    x_real = {id(s): max(s["x"], s["x2"] - 0.9 * s["h"] * len(s["texto"])) for s, _ in rotulos}
    bruto = {}
    for rot, campo in rotulos:
        if campo in bruto:
            continue
        h = rot["h"]
        # coluna = do início deste rótulo até o início do próximo rótulo à direita, na mesma linha
        col_ini = x_real[id(rot)] - 0.5 * h
        mesma_linha = [x_real[id(s)] - 0.5 * h for s, _ in rotulos if abs(s["y"] - rot["y"]) < h]
        vizinhos = [d for d in mesma_linha if d > col_ini + h]
        col_fim = min(vizinhos) if vizinhos else float("inf")
        candidatos = []
        for s in segmentos:
            if (s is rot or _qual_rotulo(s["texto"]) or s["h"] < 0.6 * h           # pontinhos lidos como texto
                    or not (rot["y2"] - 0.3 * h <= s["y"] <= rot["y2"] + 3 * h)):   # logo abaixo do rótulo
                continue
            for inicio, texto in _pedacos(s, mesma_linha):
                if col_ini <= inicio < col_fim and len(re.sub(r"[^0-9A-Za-zÀ-ÿ]", "", texto)) >= 2:
                    # o mais próximo abaixo; na mesma altura, o que começa mais perto do rótulo
                    candidatos.append((round((s["y"] - rot["y2"]) / (0.7 * h)), abs(inicio - x_real[id(rot)]), texto))
                    break
        if candidatos:
            bruto[campo] = min(candidatos)[2]

    if "cidade_uf" in bruto:
        bruto["cidade"], bruto["uf"] = separar_cidade_uf(bruto.pop("cidade_uf"))
    if not bruto.get("uf") and "data_emissao" in bruto:
        # "São Paulo - SP, sete de julho de ..." também traz a cidade e a UF
        cidade, uf = separar_cidade_uf(bruto["data_emissao"].split(",")[0])
        if uf:
            bruto["cidade"], bruto["uf"] = cidade, uf

    for s in segmentos:
        if "matricula" not in bruto and re.search(r"\d[\d.\-\s]{30,}", s["texto"]):
            if len(re.sub(r"\D", "", s["texto"].translate(_PARA_DIGITO))) == 32:
                bruto["matricula"] = s["texto"]

    # nome do cartório: só no cabeçalho (no rodapé "REGISTRO CIVIL" aparece dentro do cargo);
    # primeiro o termo exato, depois a linha mais parecida com um título conhecido
    if segmentos:
        topo = max(s["y2"] for s in segmentos) * 0.35
        cabecalho = [s for s in segmentos if s["y"] <= topo]
        achado = next((s for s in cabecalho if re.search(_RE_CARTORIO, _sem_acento(s["texto"]).upper())), None)
        achado = achado or next((s for s in cabecalho if _mais_parecido(s["texto"], TITULOS_CONHECIDOS)), None)
        if achado:
            bruto["nome_cartorio"] = achado["texto"]
    return bruto


# --------------------------------------------------------------------------- #
# Regras de leitura do texto dos carimbos (step 4)
# --------------------------------------------------------------------------- #
# Palavras que aparecem nos carimbos mas não são dados do cartório
_RUIDO_CARIMBO = {"SINTETICO", "DOCUMENTO", "DOU", "FE", "EMISSAO", "EMITIDO", "DATA", "CNS",
                  "SERVENTIA", "COD", "N", "NO", "Nº"}
_PALAVRAS_CARGO = r"^(OFICIAL|REGISTRADOR|ESCREVENTE|TABELI|SUBSTITUT|INTERIN)"
_RE_LOGRADOURO = r"\b(RUA|R|AV|AVENIDA|PRACA|TRAVESSA|TV|ALAMEDA|AL|RODOVIA|ESTRADA|LARGO)\b\.?|\bCEP\b"


def _so_letras(txt):
    return bool(re.fullmatch(r"[A-Za-zÀ-ÿ'’.\- ]+", txt))


def extrair_cartorio_do_carimbo(linhas):
    """
    Regras sobre as linhas lidas em UM carimbo (texto livre, sem a grade de rótulos da
    certidão). Devolve os valores brutos de cada campo (depois passam por validar_cartorio).

    Os carimbos seguem padrões como:
      "REGISTRO CIVIL DAS PESSOAS NATURAIS"        -> nome do cartório
      "CNS 127260 · MANAUS - AM" / "CÓD. CNS 127260" -> CNS e cidade/UF
      "Oficial: Camila Ferreira Campos"             -> oficial (ou um nome sozinho)
      "OFICIAL SUBSTITUTO"                          -> cargo
      "Escrevente: ..." / "Resp.: ..."              -> escrevente
      "Avenida ..., CEP 69005-040"                  -> endereço
      "Emitido em 27/03/2023" / "27.03.2023"        -> data de emissão
    """
    crus = [l.strip() for l in linhas if _limpa(l)]          # com separadores (· | •) para a cidade/UF
    linhas = [_limpa(l) for l in crus]
    sem = [_sem_acento(l).upper() for l in linhas]
    bruto, cand_local = {}, []

    for i, (l, s) in enumerate(zip(linhas, sem)):
        # nome do cartório (não confundir com o cargo "OFICIAL DE REGISTRO CIVIL")
        # (aceita leituras com letras trocadas, ex.: "REGISIRO.CIVIL-DAS PESSOAS NATURAIS")
        if ("nome_cartorio" not in bruto and not re.match(_PALAVRAS_CARGO, s)
                and (re.search(_RE_CARTORIO, s) or _mais_parecido(l, TITULOS_CONHECIDOS))):
            bruto["nome_cartorio"] = l

        # CNS: número de 6 dígitos depois de "CNS"/"Serventia"; ou um número de 6 dígitos sozinho
        if "cns" not in bruto:
            m = re.search(r"(?:CNS|SERVENTIA)\D{0,8}([0-9OISB]{6})(?!\d)", s)
            if m:
                bruto["cns"] = m.group(1)
            elif re.fullmatch(r"[0-9OISB]{6}", s) and sum(c.isdigit() for c in s) >= 4:
                bruto["cns"] = s

        # data de emissão
        if "data_emissao" not in bruto and interpretar_data(l):
            bruto["data_emissao"] = l

        # cidade/UF: "MANAUS - AM", "MANAUS/AM", "MANAUS (AM)" em qualquer ponto da linha.
        # Linhas de endereço (com CEP) só valem se nenhuma outra linha tiver cidade/UF.
        for m in re.finditer(r"(?<![A-Za-zÀ-ÿ])([A-Za-zÀ-ÿ'’ ]{3,40}?)\s*(?:-|/|·|\()\s*([A-Za-z]{2})\)?(?![A-Za-zÀ-ÿ])", crus[i]):
            cidade, uf = m.group(1).strip(), m.group(2).upper()
            if uf in UFS and _normaliza(cidade) not in {"cns", "serventia", "cod", "cep"}:
                cand_local.append(("CEP" in s, i, cidade, uf))
                break
        # carimbo redondo com a cidade numa linha e a UF sozinha na linha seguinte
        if s in UFS and i and _so_letras(linhas[i - 1]) and len(linhas[i - 1]) >= 3:
            cand_local.append((False, i, linhas[i - 1], s))

        # oficial / escrevente com rótulo
        m = re.match(r"^(?:OFICIAL(?: TITULAR)?)\s*:\s*(.+)$", s)
        if m and "oficial" not in bruto:
            bruto["oficial"] = l[-len(m.group(1)):]
        m = re.match(r"^(?:ESCREVENTE(?: AUTORIZADO\(?A?\)?)?|RESP\.?)\s*:\s*(.+)$", s)
        if m and "escrevente" not in bruto:
            bruto["escrevente"] = l[-len(m.group(1)):]

        # cargo: linha que começa com OFICIAL/ESCREVENTE/REGISTRADOR... sem rótulo ":"
        if "cargo" not in bruto and re.match(_PALAVRAS_CARGO, s) and ":" not in s:
            bruto["cargo"] = l

        # endereço: começa no logradouro (ou no CEP) e pode continuar na linha seguinte
        if "endereco" not in bruto and re.search(_RE_LOGRADOURO, s):
            partes = [crus[i]]
            for prox in crus[i + 1:i + 3]:
                if re.search(r"\d|CEP|-\s*[A-Z]{2}$", _sem_acento(prox).upper()) and not interpretar_data(prox):
                    partes.append(prox)
                else:
                    break
            bruto["endereco"] = _limpa(" ".join(partes))

    if cand_local:
        _, _, bruto["cidade"], bruto["uf"] = min(cand_local)

    # oficial sem rótulo: um nome sozinho (2 a 5 palavras só com letras, sem palavras do carimbo)
    if "oficial" not in bruto:
        usados = {_normaliza(bruto.get(k, "")) for k in ("cidade", "nome_cartorio", "cargo", "escrevente")}
        for l, s in zip(linhas, sem):
            palavras = s.split()
            if (2 <= len(palavras) <= 5 and _so_letras(l) and _normaliza(l) not in usados
                    and not separar_cidade_uf(l)[1]                       # "MANAUS - AM" não é nome
                    and not (set(palavras) & _RUIDO_CARIMBO) and not re.search(_RE_CARTORIO, s)
                    and not _mais_parecido(l, TITULOS_CONHECIDOS)                 # título não é nome
                    and not re.match(_PALAVRAS_CARGO, s)):
                bruto["oficial"] = l
                break
    return bruto


class SmartStamp:
    MODELO_YOLO = "best.pt"
    CONFIANCA_MINIMA_YOLO = 0.75

    # --- Step 3 (pln): OCR com Tesseract -----------------------------------------
    TESSERACT_CMD = None         # caminho do tesseract.exe; None = procura no PATH e em C:\Program Files\Tesseract-OCR
    IDIOMA_OCR = "por"           # idioma do Tesseract (precisa do por.traineddata instalado)
    ESCALA_OCR = 1.5             # ampliação antes do OCR (rótulos pequenos); maior = mais preciso e mais lento
    CONFIANCA_OCULTAR = 0.30     # caixas do YOLO acima disso são apagadas antes da leitura

    # --- Step 4 (ocr_carimbo): OCR dos carimbos com RapidOCR (modelos do PaddleOCR) ---
    FRACAO_ANEL = 0.55            # anel = raio com tinta em pelo menos essa fração da volta (redondo)
    RAIO_ANEL = 0.60              # início do anel de texto, se o anel interno não for encontrado (fração do raio)
    ARCO_UTIL = 0.70              # fração da volta mantida em cada faixa desenrolada
    LADO_MAX_OCR_CARIMBO = 2000   # lado maior (px) das imagens enviadas ao OCR
    SALVAR_ETAPAS_LIMPEZA = SALVAR_ETAPAS_LIMPEZA
    LIMIAR_LEGIVEL = 0.70         # confiança mínima do OCR (0 a 1); abaixo disso o dado vira "ilegível"
    _MOTOR_OCR = None             # RapidOCR, criado na primeira chamada e reaproveitado

    def __init__(self, img):
        self.img_path = Path(img)
        self.saved_img_path = None
        self.results = None
        self.tipo_documento = None
        self.conteudo_documento = None
        self.dados_carimbos = None
        self.format()

    def format(self):
        """
        Detecta o formato do arquivo e guarda a entrada em steps/step 0:
          * imagem -> cópia do arquivo original
          * PDF    -> conversão para JPEG (uma imagem por página)
        A partir daqui, self.img_path aponta para o arquivo dentro de step 0.
        """
        if not self.img_path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {self.img_path}")

        tipo, _ = mimetypes.guess_type(str(self.img_path))
        STEP0_DIR.mkdir(parents=True, exist_ok=True)

        if tipo is None:
            raise ValueError(f"Tipo de arquivo desconhecido: {self.img_path}")
        elif tipo == "application/pdf":
            print("[-] PDF detectado, convertendo para JPEG...")
            self.img_path = self.pdf_para_jpg(self.img_path, saida_dir=STEP0_DIR)[0]
            print(f"[-] Imagem gerada: {self.img_path}")
        elif tipo.startswith("image/"):
            print("[-] Imagem detectada, salvando cópia...")
            copia = STEP0_DIR / self.img_path.name
            shutil.copy2(self.img_path, copia)
            self.img_path = copia
            print(f"[-] Cópia salva em: {self.img_path}")
        else:
            raise ValueError(f"Formato não suportado: {tipo}")

    @staticmethod
    def pdf_para_jpg(pdf_path, saida_dir=None, dpi=200):
        pdf_path = Path(pdf_path)
        saida_dir = Path(saida_dir) if saida_dir else pdf_path.parent
        saida_dir.mkdir(parents=True, exist_ok=True)

        caminhos = []
        with pymupdf.open(pdf_path) as doc:
            for i, pagina in enumerate(doc, start=1):
                pix = pagina.get_pixmap(dpi=dpi)
                caminho = saida_dir / f"{pdf_path.stem}_pag{i}.jpg"
                pix.save(str(caminho))
                caminhos.append(caminho)

        return caminhos

    def findStamp(self):
        """Detecta os carimbos no documento de steps/step 0 e salva o resultado em steps/step 1."""
        entrada = STEP0_DIR / self.img_path.name
        if not entrada.exists():
            raise FileNotFoundError(f"Documento não encontrado em step 0: {entrada}")
        self.img_path = entrada

        model = YOLO(self.MODELO_YOLO)
        self.results = model(str(self.img_path), save=True,
                             project=str(STEPS_DIR), name=STEP1_DIR.name, exist_ok=True)

        # O ultralytics pode trocar a extensão (ex.: .png -> .jpg) ao salvar a imagem anotada
        save_dir = Path(self.results[0].save_dir)
        salvas = sorted(save_dir.glob(f"{glob.escape(self.img_path.stem)}.*"))
        self.saved_img_path = salvas[0] if salvas else None

        print(f"[-] Identificação concluída: {self.saved_img_path}")

    def cropStamp (self, conf_min=None):
        """Recorta os carimbos detectados com confiança acima de conf_min."""
        if self.results is None:
            print("Erro: Execute primeiro o método findStamp()!")
            return

        conf_min = self.CONFIANCA_MINIMA_YOLO if conf_min is None else conf_min

        img = cv2.imread(str(self.img_path))
        if img is None:
            print(f"Erro ao carregar a imagem em: {self.img_path}")
            return

        save_dir = Path(self.results[0].save_dir)
        output_dir = save_dir / "carimbos"
        output_dir.mkdir(parents=True, exist_ok=True)

        boxes = self.results[0].boxes
        count = 0

        for i, box in enumerate(boxes):
            conf = float(box.conf[0])

            if conf > conf_min:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # Garante limites válidos dentro da imagem
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)

                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                output_path = output_dir / f"carimbo_{i}_conf_{conf:.2f}.png"
                cv2.imwrite(str(output_path), crop)
                count += 1
                print(f"[-] Carimbo {count} guardado em: {output_path.resolve()}")

        print(f"[-] Processo concluído. {count} recortes guardados na pasta '{output_dir}'.")

    # ------------------------------------------------------------------------ #
    # Limpeza do carimbo (vindo de isolar_carimbo.py)
    #
    # Separação de tintas por densidade óptica (lei de Beer-Lambert): cada pixel é
    # modelado como  OD = c_carimbo * v_carimbo + Σ c_i * v_interferente_i,  com
    # OD = -log(I / I_papel). Resolver esse sistema por pixel dá a "quantidade de
    # tinta do carimbo" mesmo onde ele cruza texto impresso ou marca d'água.
    # ------------------------------------------------------------------------ #
    def limpa_carimbos(self, traco=TRACO_LIMPEZA):
        """Limpa cada recorte de steps/step 1/carimbos e salva o resultado em steps/step 2."""
        entrada_dir = STEP1_DIR / "carimbos"
        recortes = sorted(entrada_dir.glob("*.png")) if entrada_dir.exists() else []
        if not recortes:
            print(f"Erro: nenhum recorte em '{entrada_dir}'. Execute primeiro findStamp() e cropStamp()!")
            return []

        STEP2_DIR.mkdir(parents=True, exist_ok=True)
        salvos = []
        for caminho in recortes:
            img = cv2.imread(str(caminho), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[!] Não consegui abrir: {caminho.name}")
                continue
            etapas_dir = None
            if self.SALVAR_ETAPAS_LIMPEZA:                    # steps/step 2/etapas/<carimbo>/
                etapas_dir = STEP2_DIR / "etapas" / caminho.stem
                shutil.rmtree(etapas_dir, ignore_errors=True)  # não mistura com etapas de outra execução
                etapas_dir.mkdir(parents=True)
            try:
                rgba = self.limpa_carimbo(img, traco=traco, etapas_dir=etapas_dir)
            except RuntimeError as e:
                print(f"[!] {caminho.name}: {e}")
                continue

            saida_bin = STEP2_DIR / f"{caminho.stem}_bin.png"
            binario = np.where(rgba[..., 3] >= 128, 0, 255).astype(np.uint8)   # preto sobre branco (OCR)
            cv2.imwrite(str(saida_bin), binario, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            if etapas_dir:
                self._salvar_etapa(etapas_dir, "11_resultado_preto_e_branco", binario)
                print(f"[-] Etapas da limpeza guardadas em: {etapas_dir}")
            salvos.append(saida_bin)
            print(f"[-] Carimbo limpo guardado em: {saida_bin}")

        print(f"[-] Limpeza concluída. {len(salvos)}/{len(recortes)} carimbos em '{STEP2_DIR}'.")
        return salvos

    def limpa_carimbo(self, img_bgr, traco=TRACO_LIMPEZA, cfg=None, prob_modelo=None, etapas_dir=None):
        """
        Recebe o recorte de um carimbo (BGR uint8) e devolve uma imagem BGRA (uint8)
        só com o traço do carimbo, na cor da tinta e com fundo transparente.

        traco       : espessura do traço: 0 = fino/aberto ... 1 = cheio
        cfg         : ConfigLimpeza (opcional) para ajustar os demais parâmetros
        prob_modelo : mapa [0..1] da classe 'carimbo' de um modelo de segmentação (opcional)
        etapas_dir  : pasta onde salvar uma imagem de cada etapa (None = não salva)
        """
        cfg = replace(cfg or ConfigLimpeza(), traco=traco)
        etapa = (lambda nome, im: self._salvar_etapa(etapas_dir, nome, im)) if etapas_dir else (lambda *a: None)
        etapa("00_recorte_original", img_bgr)

        # Etapa 1 — normalização e densidade óptica
        img, fundo = self._normalizar(img_bgr, cfg)
        etapa("01_ampliada_e_suavizada", img)
        etapa("02_papel_estimado", fundo)
        od = self._densidade_optica(img, fundo)
        etapa("03_densidade_optica", self._mapa_para_imagem(np.linalg.norm(od, axis=2)))

        prior = None
        if prob_modelo is not None:
            prior = cv2.resize(prob_modelo.astype(np.float32), (img.shape[1], img.shape[0]),
                               interpolation=cv2.INTER_LINEAR)

        # Etapa 2 — estimativa das tintas e separação (unmixing)
        vetores = self._estimar_tintas(od, cfg, prior)
        conc = self._separar_tintas(od, vetores)
        c_car = conc[..., 0]
        c_outros = conc[..., 1:].max(axis=2) if conc.shape[2] > 1 else np.zeros_like(c_car)
        if prior is not None:                       # o modelo veta regiões sem carimbo
            c_car = c_car * np.clip(prior * 1.5, 0, 1)
        if etapas_dir:
            ref = float(np.percentile(c_car[c_car > 0], 99.5)) if (c_car > 0).any() else 1.0
            etapa("04_tinta_do_carimbo", self._mapa_para_imagem(c_car, ref))
            etapa("05_outras_tintas", self._mapa_para_imagem(c_outros, ref))

        # Etapa 3 — binarização e filtragem
        escala = img.shape[0] / img_bgr.shape[0]
        masc, c_nit, limiar, forte = self._binarizar(c_car, c_outros, cfg, escala)
        if etapas_dir:
            etapa("06_tinta_realcada", self._mapa_para_imagem(c_nit, ref))
            etapa("07_limiar_local", self._mapa_para_imagem(limiar, ref))
            etapa("08_mascara_binarizada", np.where(masc, 0, 255).astype(np.uint8))
        masc = self._filtrar(masc, cfg, prior)
        etapa("09_mascara_filtrada", np.where(masc, 0, 255).astype(np.uint8))

        # Etapa 4 — imagem final
        rgba = self._montar_rgba(c_nit, limiar, masc, forte, vetores[0], cfg)
        if etapas_dir:
            a = rgba[..., 3:4].astype(np.float32) / 255.0                 # sobre fundo branco p/ visualizar
            etapa("10_resultado_colorido", (rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8))
        return rgba

    @staticmethod
    def _salvar_etapa(pasta, nome, img):
        """Salva a imagem de uma etapa da limpeza (PNG)."""
        cv2.imwrite(str(Path(pasta) / f"{nome}.png"), img, [cv2.IMWRITE_PNG_COMPRESSION, 6])

    @staticmethod
    def _mapa_para_imagem(mapa, ref=None):
        """Mapa de "quantidade de tinta" (float) -> imagem cinza: branco = sem tinta, preto = muita."""
        ref = ref or (float(np.percentile(mapa, 99.5)) or 1.0)
        return (255 - np.clip(mapa / ref, 0, 1) * 255).astype(np.uint8)

    @staticmethod
    def _normalizar(img, cfg):
        """Amplia, suaviza ruído preservando bordas e estima o papel (fundo)."""
        h, w = img.shape[:2]
        s = min(cfg.escala, cfg.lado_max / max(h, w))
        if s > 1.01:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
        # bilateral: remove granulado de JPEG/scanner sem borrar o traço
        img = cv2.bilateralFilter(img, d=5, sigmaColor=18, sigmaSpace=3)

        # Fundo = fechamento morfológico (apaga traços escuros) + mediana (suaviza).
        # A janela precisa ser maior que a espessura do traço mais grosso.
        k = max(int(min(img.shape[:2]) * cfg.frac_fundo) | 1, 15)
        pequeno = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        kk = max(k // 4, 5) | 1
        fundo = cv2.morphologyEx(pequeno, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        fundo = cv2.medianBlur(fundo, kk)
        fundo = cv2.resize(fundo, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        return img, fundo

    @staticmethod
    def _densidade_optica(img, fundo):
        """OD por canal: 0 = papel limpo; cresce com a quantidade de tinta.
        Dividir pelo fundo cancela cor do papel, iluminação e fundo de segurança claro."""
        i = img.astype(np.float32) + 1.0
        f = fundo.astype(np.float32) + 1.0
        return np.clip(-np.log(i / f), 0.0, None)

    @staticmethod
    def _estimar_tintas(od, cfg, prior=None):
        """Agrupa as direções de OD (k-means) -> um vetor unitário por tinta (BGR).
        A tinta do carimbo (índice 0 do retorno) é a de maior "massa" de OD ponderada
        pelo prior (máscara do modelo ou, sem ela, uma gaussiana centrada no recorte,
        já que o detector centraliza o carimbo)."""
        h, w = od.shape[:2]
        mag = np.linalg.norm(od, axis=2)
        sel = mag > cfg.od_min
        if sel.sum() < 200:
            raise RuntimeError("Pouca tinta encontrada — verifique o recorte.")
        dirs = (od[sel] / mag[sel][:, None]).astype(np.float32)

        k = min(cfg.k_tintas, len(dirs))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 1e-5)
        _, rot, centros = cv2.kmeans(dirs, k, None, crit, 8, cv2.KMEANS_PP_CENTERS)
        centros /= np.linalg.norm(centros, axis=1, keepdims=True)
        rot = rot.ravel()

        if prior is None:
            yy, xx = np.mgrid[0:h, 0:w]
            prior = np.exp(-(((xx - w / 2) / (0.45 * w)) ** 2 + ((yy - h / 2) / (0.45 * h)) ** 2))
        peso = (mag * prior)[sel]
        massa = np.array([peso[rot == i].sum() for i in range(k)])
        i_car = int(np.argmax(massa))

        # Funde clusters quase colineares com o carimbo (são a mesma tinta, mais
        # clara/escura) — mantê-los separados roubaria traço do carimbo.
        manter = [i_car]
        for i in np.argsort(-massa):
            if i == i_car:
                continue
            if all(float(centros[i] @ centros[j]) < cfg.cos_fusao for j in manter):
                manter.append(int(i))
        return centros[manter]

    @staticmethod
    def _separar_tintas(od, vetores):
        """Mínimos quadrados não-negativos por pixel (conjunto ativo simplificado).
        Devolve concentrações [h, w, n]; o canal 0 é o carimbo."""
        h, w = od.shape[:2]
        y = od.reshape(-1, 3).astype(np.float32)
        v = vetores.astype(np.float32)                       # [n, 3]
        n = len(v)
        c = y @ np.linalg.pinv(v)                            # solução irrestrita
        # onde alguma concentração ficou negativa, refaz sem aquela tinta
        for _ in range(n - 1):
            neg = (c < 0).any(axis=1)
            if not neg.any():
                break
            ativo = c[neg] > 0
            c_novo = np.zeros_like(c[neg])
            for combo in np.unique(ativo, axis=0):
                if not combo.any():
                    continue
                linhas = (ativo == combo).all(axis=1)
                c_novo[np.ix_(linhas, combo)] = y[neg][linhas] @ np.linalg.pinv(v[combo])
            c[neg] = c_novo
        return np.clip(c, 0, None).reshape(h, w, n)

    @staticmethod
    def _binarizar(c_car, c_outros, cfg, escala):
        """Limiar LOCAL relativo ao pico de tinta da vizinhança: cada traço é cortado
        na sua meia-altura, seja a tinta forte ou fraca naquele ponto (um limiar global
        baixo "enche" os miolos de A, O, R, 8...).
        Devolve (máscara, concentração realçada, mapa de limiar, limiar de Otsu)."""
        e = float(np.clip(cfg.traco, 0.0, 1.0))
        frac = 0.62 - 0.30 * e                      # fração do pico local exigida
        nitidez = 0.8 * (1.0 - e)                   # realce de borda (unsharp) p/ traço fino

        c = c_car
        if nitidez > 0:
            c = np.clip(c + nitidez * (c - cv2.GaussianBlur(c, (0, 0), 1.2 * escala)), 0, None)

        k = int(5 * escala) | 1                     # vizinhança ≈ 5 px da imagem original
        pico = cv2.dilate(c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        pico = cv2.GaussianBlur(pico, (0, 0), escala)

        val = c_car[c_car > 0.05]
        otsu = float(np.clip(threshold_otsu(val), 0.15, 1.5)) if val.size else 0.3
        limiar = np.maximum(frac * pico, 0.5 * otsu)   # abaixo de 0.5*otsu é papel, não tinta

        masc = c >= limiar
        masc &= c_car > 0.8 * c_outros              # pixel dominado por outra tinta não é carimbo
        return masc, c, limiar, otsu

    @staticmethod
    def _filtrar(masc, cfg, prior=None):
        """Remove ruído e restringe a máscara ao corpo do carimbo."""
        h, w = masc.shape
        m = masc.astype(np.uint8)

        # 1) componentes minúsculos = poeira, pontilhado de guilhoché, restos de marca d'água
        area_min = max(int(cfg.area_min_rel * h * w), 6)
        n, rot, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        ok = np.zeros(n, bool)
        ok[1:] = st[1:, cv2.CC_STAT_AREA] >= area_min
        m = ok[rot].astype(np.uint8)

        # 2) ROI do carimbo: fecha os vãos entre letras/anéis e fica com o maior
        #    aglomerado (ou o que mais coincide com o prior do modelo).
        r = max(int(0.03 * min(h, w)), 5) | 1
        blob = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)), iterations=2)
        n, rot, st, _ = cv2.connectedComponentsWithStats(blob, connectivity=8)
        if n <= 1:
            return m.astype(bool)
        if prior is not None:
            nota = np.array([prior[rot == i].sum() for i in range(1, n)])
        else:
            nota = st[1:, cv2.CC_STAT_AREA].astype(float)
        alvo = 1 + int(np.argmax(nota))
        cont, _ = cv2.findContours((rot == alvo).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi = np.zeros_like(m)
        cv2.drawContours(roi, [cv2.convexHull(np.vstack(cont))], -1, 1, cv2.FILLED)
        roi = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return (m & roi).astype(bool)

    @staticmethod
    def _cor_bgr(cfg, v_car, forte):
        if cfg.cor_saida == "preto":
            return (0, 0, 0)
        if cfg.cor_saida.startswith("#"):
            hx = cfg.cor_saida.lstrip("#")
            r, g, b = (int(hx[i:i + 2], 16) for i in (0, 2, 4))
            return (b, g, r)
        # cor da tinta sobre papel branco, a partir do vetor de absorção estimado
        bgr = 255.0 * np.exp(-v_car * max(forte * 1.6, 0.9))
        return tuple(int(x) for x in np.clip(bgr, 0, 255))

    @classmethod
    def _montar_rgba(cls, c, limiar, masc, forte, v_car, cfg):
        """Imagem BGRA recortada ao redor do carimbo: traço na cor da tinta, fundo transparente."""
        # alfa suave: rampa estreita em torno do limiar local -> borda com anti-aliasing
        # sem engrossar o traço; a "porta" impede a volta do ruído.
        rampa = np.clip((c - limiar) / (0.25 * limiar) + 0.5, 0, 1)
        porta = cv2.dilate(masc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        porta = cv2.GaussianBlur(porta, (0, 0), 0.8)
        alfa = np.clip(rampa * porta, 0, 1)

        ys, xs = np.nonzero(masc)
        if ys.size == 0:
            raise RuntimeError("Nenhum traço de carimbo após a filtragem.")
        y0, y1 = max(ys.min() - cfg.margem, 0), min(ys.max() + cfg.margem + 1, masc.shape[0])
        x0, x1 = max(xs.min() - cfg.margem, 0), min(xs.max() + cfg.margem + 1, masc.shape[1])
        alfa = alfa[y0:y1, x0:x1]

        rgba = np.zeros((*alfa.shape, 4), np.uint8)
        rgba[..., :3] = cls._cor_bgr(cfg, v_car, forte)
        rgba[..., 3] = np.round(alfa * 255).astype(np.uint8)
        return rgba

    def pln(self):
        """
        Step 3: classifica o documento e lê os DADOS DO CARTÓRIO impressos nele, para a
        análise cruzada com os carimbos. Salva em steps/step 3/<documento>_conteudo.json.

        Usa só o Tesseract (leve, roda em segundos na CPU):
          1. OCR sobre a página com os carimbos apagados (caixas do YOLO), para o texto
             deles não se misturar ao texto impresso;
          2. regras simples: tipo pelo título da certidão; cada campo pelo rótulo impresso
             ("CNS", "Nome do Oficial", "Cidade · UF"...); matrícula pelo formato de 32 dígitos;
          3. validação de cada valor (CNS com 6 dígitos, UF válida, data reconhecível...).
             O campo que não for encontrado, ou que não passar na validação, recebe
             NAO_ENCONTRADO ("Dado não encontrado").
        """
        t0 = time.perf_counter()
        img = self._imagem_sem_carimbos()

        # 1) OCR
        lang = self._configurar_tesseract()
        binaria = self._preparar_para_ocr(img)
        print(f"[-] Lendo o documento com Tesseract ({lang})...")
        dados = pytesseract.image_to_data(binaria, lang=lang, config="--oem 1 --psm 3",
                                          output_type=pytesseract.Output.DICT)
        segmentos = segmentos_ocr(dados)
        for s in segmentos:                                   # volta para a escala da imagem original
            for k in ("x", "y", "x2", "y2", "h"):
                s[k] = s[k] / self.ESCALA_OCR
            s["palavras"] = [(x / self.ESCALA_OCR, x2 / self.ESCALA_OCR, t) for x, x2, t in s["palavras"]]
        texto_ocr = "\n".join(s["texto"] for s in sorted(segmentos, key=lambda s: (round(s["y"] / 10), s["x"])))
        t_ocr = time.perf_counter() - t0

        # 2) e 3) regras + validação
        tipo = classificar_por_texto(texto_ocr)
        bruto = extrair_cartorio_do_ocr(segmentos)
        cartorio = validar_cartorio(bruto)
        nao_encontrados = [k for k in CAMPOS_CARTORIO if not cartorio[k]]
        for k in nao_encontrados:
            cartorio[k] = NAO_ENCONTRADO

        self.tipo_documento = tipo
        self.conteudo_documento = DadosCartorio(**cartorio)

        # Saída
        STEP3_DIR.mkdir(parents=True, exist_ok=True)
        saida = STEP3_DIR / f"{self.img_path.stem}_conteudo.json"
        (STEP3_DIR / f"{self.img_path.stem}_ocr.txt").write_text(texto_ocr, encoding="utf-8")
        registro = {
            "documento": self.img_path.name,
            "data_analise": datetime.now().isoformat(timespec="seconds"),
            "tipo": tipo.value,
            "cartorio": cartorio,
            "nao_encontrados": nao_encontrados,
            "desempenho": {"ocr_s": round(t_ocr, 1), "total_s": round(time.perf_counter() - t0, 1)},
        }
        saida.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")

        lidos = len(CAMPOS_CARTORIO) - len(nao_encontrados)
        print(f"[-] Tipo de documento: {tipo.value} | dados do cartório: {lidos}/{len(CAMPOS_CARTORIO)} "
              f"({registro['desempenho']['total_s']}s)")
        if nao_encontrados:
            print(f"[!] Não encontrados: {', '.join(nao_encontrados)}")
        print(f"[-] Conteúdo do documento guardado em: {saida}")
        return self.tipo_documento

    def _imagem_sem_carimbos(self):
        """Documento de step 0 com as caixas dos carimbos (YOLO) pintadas de branco."""
        img = cv2.imread(str(self.img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Não consegui abrir a imagem: {self.img_path}")
        if self.results is None:
            print("[!] findStamp() não foi executado: o texto dos carimbos pode se misturar ao do documento")
            return img
        h, w = img.shape[:2]
        n = 0
        for box in self.results[0].boxes:
            if float(box.conf[0]) < self.CONFIANCA_OCULTAR:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cv2.rectangle(img, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), (255, 255, 255), cv2.FILLED)
            n += 1
        print(f"[-] {n} carimbo(s) ocultado(s) antes da leitura")
        return img

    def _preparar_para_ocr(self, img):
        """
        Imagem preto e branco para o Tesseract:
          * canal vermelho: a marca d'água rosa e o fundo amarelo/verde ficam claros,
            o texto preto continua escuro;
          * ampliação (ESCALA_OCR): os rótulos são pequenos;
          * binarização de Otsu;
          * remoção das linhas longas das caixas dos campos (o OCR as lê como "|" ou "_").
        """
        cinza = img[..., 2]
        if self.ESCALA_OCR != 1:
            cinza = cv2.resize(cinza, None, fx=self.ESCALA_OCR, fy=self.ESCALA_OCR, interpolation=cv2.INTER_CUBIC)
        _, tinta = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        h, w = tinta.shape
        horiz = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 25), 1)))
        vert = cv2.morphologyEx(tinta, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 40))))
        tinta = cv2.subtract(tinta, cv2.bitwise_or(horiz, vert))
        return 255 - tinta                                    # texto preto sobre branco

    def _configurar_tesseract(self):
        """Localiza o executável do Tesseract e escolhe o idioma (português, se instalado)."""
        cmd = self.TESSERACT_CMD or shutil.which("tesseract")
        if not cmd:
            padrao = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
            cmd = str(padrao) if padrao.exists() else None
        if not cmd:
            raise RuntimeError(
                "Tesseract não encontrado. Instale o programa (Windows: "
                "https://github.com/UB-Mannheim/tesseract/wiki, marcando o idioma Portuguese) "
                "ou informe o caminho em SmartStamp.TESSERACT_CMD")
        pytesseract.pytesseract.tesseract_cmd = cmd
        idiomas = set(pytesseract.get_languages(config=""))
        if self.IDIOMA_OCR in idiomas:
            return self.IDIOMA_OCR
        print(f"[!] Idioma '{self.IDIOMA_OCR}' não instalado no Tesseract; usando 'eng' (acentos podem falhar)")
        return "eng"

    # ------------------------------------------------------------------------ #
    # Step 4 — OCR dos carimbos limpos (RapidOCR = modelos PP-OCR do PaddleOCR em ONNX)
    # ------------------------------------------------------------------------ #
    def ocr_carimbo(self):
        """
        Lê cada carimbo limpo de steps/step 2 e extrai os dados do cartório, para cruzar
        com os dados impressos no documento (step 3). Salva em
        steps/step 4/<documento>_carimbos.json:
          * por carimbo: formato (redondo/retangular), linhas lidas com a confiança do OCR
            e os dados extraídos. Cada campo recebe:
              - o valor lido, se for válido e lido com confiança >= LIMIAR_LEGIVEL;
              - ILEGIVEL ("ilegível"), se o dado aparece no carimbo mas a leitura é ruim
                (confiança baixa, valor inválido, ou só o rótulo foi lido, ex.: "CNS" sem número);
              - NAO_ENCONTRADO, se o carimbo não tem esse dado;
          * "consolidado": para cada campo, o primeiro valor legível entre os carimbos
            (ou "ilegível", se só houver leituras ilegíveis).
        Não tenta recuperar dados muito ilegíveis: eles ficam marcados para conferência.

        Carimbo REDONDO: o texto dos arcos é curvo, o que o OCR lê mal. O anel é
        "desenrolado" (transformação polar) em duas faixas retas, uma para o arco de cima e
        outra (girada 180°) para o arco de baixo; o miolo é lido à parte.
        Carimbo RETANGULAR: é endireitado (rotação) e lido inteiro.
        """
        arquivos = sorted(STEP2_DIR.glob("*.png")) if STEP2_DIR.exists() else []
        if not arquivos:
            print(f"Erro: nenhum carimbo em '{STEP2_DIR}'. Execute primeiro limpa_carimbos()!")
            return None

        t0 = time.perf_counter()
        motor = self._motor_ocr_carimbo()
        carimbos = []
        for caminho in arquivos:
            img = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"[!] Não consegui abrir: {caminho.name}")
                continue
            t = time.perf_counter()
            formato, partes = self._partes_do_carimbo(img)
            linhas = []
            for nome_parte, parte in partes:
                for texto, conf in self._ler_texto(motor, parte):
                    linhas.append({"texto": texto, "confianca": round(conf, 3), "parte": nome_parte})

            dados = self._classificar_legibilidade(linhas)
            ilegiveis = [k for k, v in dados.items() if v == ILEGIVEL]
            nao_encontrados = [k for k, v in dados.items() if v == NAO_ENCONTRADO]
            carimbos.append({
                "arquivo": caminho.name,
                "formato": formato,
                "linhas_lidas": linhas,
                "dados": dados,
                "ilegiveis": ilegiveis,
                "nao_encontrados": nao_encontrados,
                "tempo_s": round(time.perf_counter() - t, 1),
            })
            lidos = len(CAMPOS_CARTORIO) - len(ilegiveis) - len(nao_encontrados)
            print(f"[-] {caminho.name} ({formato}): {lidos} lidos, {len(ilegiveis)} ilegíveis "
                  f"em {carimbos[-1]['tempo_s']}s")

        # consolidado: para cada campo, o primeiro valor legível entre os carimbos
        consolidado = {}
        for k in CAMPOS_CARTORIO:
            valores = [c["dados"][k] for c in carimbos if c["dados"][k] not in (NAO_ENCONTRADO, ILEGIVEL)]
            if valores:
                consolidado[k] = valores[0]
            elif any(c["dados"][k] == ILEGIVEL for c in carimbos):
                consolidado[k] = ILEGIVEL
            else:
                consolidado[k] = NAO_ENCONTRADO

        STEP4_DIR.mkdir(parents=True, exist_ok=True)
        saida = STEP4_DIR / f"{self.img_path.stem}_carimbos.json"
        registro = {
            "documento": self.img_path.name,
            "data_analise": datetime.now().isoformat(timespec="seconds"),
            "carimbos": carimbos,
            "consolidado": consolidado,
            "ilegiveis": [k for k, v in consolidado.items() if v == ILEGIVEL],
            "nao_encontrados": [k for k, v in consolidado.items() if v == NAO_ENCONTRADO],
            "tempo_total_s": round(time.perf_counter() - t0, 1),
        }
        saida.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
        self.dados_carimbos = consolidado
        print(f"[-] Dados dos carimbos guardados em: {saida}")
        return consolidado

    def _classificar_legibilidade(self, linhas):
        """
        Extrai os dados das linhas lidas de UM carimbo e decide, campo a campo, entre o valor,
        ILEGIVEL e NAO_ENCONTRADO (veja ocr_carimbo). A confiança de um valor é a menor
        confiança das linhas do OCR de onde ele saiu.
        """
        textos = [l["texto"] for l in linhas]
        bruto = extrair_cartorio_do_carimbo(textos)
        validos = validar_cartorio(bruto)
        tudo = _sem_acento(" | ".join(textos)).upper()
        media = float(np.mean([l["confianca"] for l in linhas])) if linhas else 0.0

        dados = {}
        for k in CAMPOS_CARTORIO:
            if k in bruto and _normaliza(bruto[k]):
                v = _normaliza(bruto[k])
                origem = [l["confianca"] for l in linhas
                          if _normaliza(l["texto"]) and (_normaliza(l["texto"]) in v or v in _normaliza(l["texto"]))]
                conf = min(origem) if origem else media
                dados[k] = validos[k] if (validos[k] and conf >= self.LIMIAR_LEGIVEL) else ILEGIVEL
            elif k in _INDICIOS_CARIMBO and re.search(_INDICIOS_CARIMBO[k], tudo):
                dados[k] = ILEGIVEL                       # o rótulo aparece, o valor não foi lido
            else:
                dados[k] = NAO_ENCONTRADO
        return dados

    @classmethod
    def _motor_ocr_carimbo(cls):
        """
        Cria (uma vez só) o RapidOCR, preferindo o modelo de reconhecimento LATINO (lê os
        acentos do português). Os modelos latinos só existem no tamanho "mobile", que precisa
        ser informado. Cada configuração é testada com uma leitura de verdade, porque o
        RapidOCR só carrega o modelo de reconhecimento na primeira leitura: sem esse teste,
        uma configuração inválida só daria erro no meio do processamento.
        """
        if cls._MOTOR_OCR is not None:
            return cls._MOTOR_OCR
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
        except ImportError as e:
            raise RuntimeError("RapidOCR não instalado. Instale com: pip install rapidocr onnxruntime") from e

        latino = {"Rec.lang_type": LangRec.LATIN, "Rec.model_type": ModelType.MOBILE}
        tentativas = [
            {**latino, "Rec.ocr_version": OCRVersion.PPOCRV5},
            {**latino, "Rec.ocr_version": OCRVersion.PPOCRV4},
            {},
        ]
        teste = np.full((60, 240, 3), 255, np.uint8)
        cv2.putText(teste, "CNS 123", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
        erros = []
        for params in tentativas:
            try:
                motor = RapidOCR(params={"Global.log_level": "error", **params})
                motor(teste)                               # força o carregamento de todos os modelos
            except Exception as e:                         # configuração inválida nesta versão
                erros.append(f"{params.get('Rec.ocr_version', 'padrão')}: {e}")
                continue
            if not params:
                print("[!] Modelo latino do RapidOCR indisponível; usando o padrão (acentos podem falhar)")
            cls._MOTOR_OCR = motor
            return motor
        raise RuntimeError("Não consegui iniciar o RapidOCR (" + "; ".join(erros) + ")")

    @staticmethod
    def _ler_texto(motor, img):
        """Roda o OCR e devolve [(texto, confiança), ...] de cima para baixo."""
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        res = motor(img)
        txts, scores, boxes = getattr(res, "txts", None), getattr(res, "scores", None), getattr(res, "boxes", None)
        if not txts:
            return []
        ordem = sorted(range(len(txts)), key=lambda i: (float(np.mean(boxes[i][:, 1])), float(np.mean(boxes[i][:, 0]))))
        return [(txts[i], float(scores[i])) for i in ordem]

    def _partes_do_carimbo(self, img):
        """
        Decide se o carimbo é redondo ou retangular e devolve (formato, [(nome, imagem), ...])
        com as imagens que o OCR deve ler.
        """
        tinta = (img < 128).astype(np.uint8)
        if not tinta.any():
            return "vazio", []

        circulo = self._achar_aneis(tinta)
        if circulo is not None:
            return "redondo", self._faixas_carimbo_redondo(img, *circulo)

        # retangular: a moldura é o maior contorno; endireita pela inclinação dela e recorta
        cont, _ = cv2.findContours(tinta, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        moldura = max(cont, key=lambda c: cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3])
        (rx, ry), (rw, rh), ang = cv2.minAreaRect(moldura)
        if rw < rh:
            ang -= 90
        M = cv2.getRotationMatrix2D((rx, ry), ang, 1.0)
        reto = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderValue=255)
        ys, xs = np.nonzero(reto < 128)
        m = 10
        reto = reto[max(0, ys.min() - m):ys.max() + m, max(0, xs.min() - m):xs.max() + m]
        return "retangular", [("inteiro", self._ajustar_tamanho(reto))]

    def _achar_aneis(self, tinta):
        """
        Procura os anéis de um carimbo redondo. Devolve (cx, cy, R_externo, r_interno) ou None.

        1. Hough encontra candidatos a centro (robusto a sujeira e a carimbo cortado na borda);
        2. para cada centro, mede em que fração dos ângulos há tinta a cada raio: os anéis
           aparecem como picos desse perfil. O anel externo é o maior raio com um pico forte;
           o interno (se houver) é o pico mais forte entre 45% e 80% dele.
        Um carimbo retangular não tem anel contínuo, então nenhum candidato passa no teste.
        """
        h, w = tinta.shape
        s = 600 / max(h, w)
        peq = cv2.resize(tinta * 255, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        peq = cv2.GaussianBlur(peq, (5, 5), 1.5)
        lado = min(peq.shape)
        cand = cv2.HoughCircles(peq, cv2.HOUGH_GRADIENT, dp=1.5, minDist=lado / 8, param1=120, param2=40,
                                minRadius=int(0.2 * lado), maxRadius=int(0.75 * max(peq.shape)))
        if cand is None:
            return None

        # tinta "engordada" um pouco: anéis gastos/falhados ainda contam
        grossa = cv2.dilate(tinta, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        angulos = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        cos, sen = np.cos(angulos), np.sin(angulos)
        melhor = None
        for cx, cy, _ in cand[0][:8] / s:
            r_max = int(np.hypot(max(cx, w - cx), max(cy, h - cy)))
            raios = np.arange(int(0.1 * min(h, w)), r_max)
            xs = (cx + raios[:, None] * cos).astype(int)
            ys = (cy + raios[:, None] * sen).astype(int)
            dentro = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            perfil = np.where(dentro, grossa[ys.clip(0, h - 1), xs.clip(0, w - 1)], 0).mean(axis=1)
            fortes = np.nonzero(perfil >= self.FRACAO_ANEL)[0]
            if not fortes.size:
                continue
            R = float(raios[fortes.max()])
            nota = float(perfil[fortes.max()])
            if melhor is None or nota > melhor[0]:
                faixa = (raios >= 0.45 * R) & (raios <= 0.80 * R)
                i_int = np.argmax(np.where(faixa, perfil, 0))
                r_int = float(raios[i_int]) if perfil[i_int] >= self.FRACAO_ANEL else self.RAIO_ANEL * R
                melhor = (nota, float(cx), float(cy), R, r_int)
        return None if melhor is None else melhor[1:]

    def _faixas_carimbo_redondo(self, img, cx, cy, R, r_int):
        """Miolo (texto horizontal) + anel desenrolado em duas faixas retas (arco de cima e de baixo)."""
        # completa com branco o que estiver fora da imagem (carimbo cortado na borda do recorte)
        m = int(R) + 2
        img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
        cx, cy = cx + m, cy + m

        # miolo: dentro do anel interno, com o resto pintado de branco
        r_m = 0.95 * r_int
        masc = np.zeros_like(img)
        cv2.circle(masc, (int(cx), int(cy)), int(r_m), 255, -1)
        miolo = np.where(masc > 0, img, 255).astype(np.uint8)
        miolo = miolo[int(cy - r_m):int(cy + r_m), int(cx - r_m):int(cx + r_m)]

        # anel: transformação polar (linhas = ângulo, colunas = raio)
        n_ang = int(2 * np.pi * (r_int + R) / 2)          # proporção das letras no meio do anel
        polar = cv2.warpPolar(img, (int(R), n_ang), (cx, cy), R, cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)
        anel = polar[:, int(r_int):]                       # só a faixa dos arcos de texto
        faixa = np.flipud(anel.T)                         # colunas = ângulo (horário); "para fora" = para cima
        quarto = n_ang // 4                               # 90° (ângulo 0 = direita; 90° = embaixo)
        # arco de cima: começa embaixo (90°) e dá a volta, com o topo (270°) no meio da faixa
        de_cima = np.roll(faixa, -quarto, axis=1)
        # arco de baixo: letras de cabeça para baixo -> começa no topo (270°) e gira 180°
        de_baixo = cv2.rotate(np.roll(faixa, -3 * quarto, axis=1), cv2.ROTATE_180)
        # cada arco ocupa a parte central da sua faixa; as pontas têm o outro arco invertido
        corte = int(n_ang * (1 - self.ARCO_UTIL) / 2)
        de_cima, de_baixo = de_cima[:, corte:n_ang - corte], de_baixo[:, corte:n_ang - corte]
        return [("miolo", self._ajustar_tamanho(miolo)),
                ("arco_superior", self._ajustar_tamanho(de_cima)),
                ("arco_inferior", self._ajustar_tamanho(de_baixo))]

    def _ajustar_tamanho(self, img):
        """Limita o lado maior (imagens enormes deixam o OCR lento sem ganhar precisão)."""
        s = self.LADO_MAX_OCR_CARIMBO / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return img
