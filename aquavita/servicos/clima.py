"""AquaVita — serviço compartilhado de clima, v1.5.1.

Independente de LangChain / Gemini. Uso pelo backend, Agente de Cultivo e
Agente Visual. Entrada: 'Cidade, UF' (Brasil); saída: dicionário JSON.
"""
from __future__ import annotations

import copy
import math
import re
import time
import unicodedata
from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
UF_ESTADOS = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas",
    "BA": "Bahia", "CE": "Ceará", "DF": "Distrito Federal", "ES": "Espírito Santo",
    "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul", "MG": "Minas Gerais", "PA": "Pará",
    "PB": "Paraíba", "PR": "Paraná", "PE": "Pernambuco", "PI": "Piauí",
    "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte", "RS": "Rio Grande do Sul",
    "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina",
    "SP": "São Paulo", "SE": "Sergipe", "TO": "Tocantins",
}
DIAS_SEMANA_PT = (
    "segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
    "sexta-feira", "sábado", "domingo",
)

class ErroClima(Exception):
    """Erro controlado de validação, geocodificação ou previsão meteorológica."""


def normalizar(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(texto).lower())
                   if not unicodedata.combining(c))


def dia_semana_pt(data_iso: str) -> str:
    return DIAS_SEMANA_PT[date.fromisoformat(data_iso).weekday()]


def identificar_localizacao(localizacao: str) -> tuple[str, str]:
    """Exige 'Cidade, UF'. Não aceita CEP nem nome sem UF."""
    valor = str(localizacao or "").strip()
    if re.fullmatch(r"\d{5}-?\d{3}", valor):
        raise ErroClima("CEP não é aceito nesta versão. Informe cidade e UF (ex.: Campinas, SP).")
    if "," not in valor:
        raise ErroClima("Informe cidade e UF, por exemplo 'Campinas, SP'.")
    cidade, uf = [x.strip() for x in valor.rsplit(",", 1)]
    uf = uf.upper()
    if (not 2 <= len(cidade) <= 100 or uf not in UF_ESTADOS
            or not re.search(r"[A-Za-zÀ-ÿ]", cidade)
            or re.search(r"[\d<>\[\]{}|\\]", cidade)):
        raise ErroClima("Localização inválida. Use 'Cidade, UF' com uma sigla estadual brasileira.")
    return cidade, uf


def calcular_acumulado_previsao(previsao: list[dict]) -> Optional[float]:
    if len(previsao) != 7:
        return None
    valores = []
    for dia in previsao:
        mm = dia.get("precipitacao_mm")
        if isinstance(mm, bool) or not isinstance(mm, (int, float)) or not math.isfinite(mm) or mm < 0:
            return None
        valores.append(float(mm))
    return round(sum(valores), 1)


# Os timeouts são separados: (conexão, leitura). Duas tentativas limitam
# o atraso em caso de instabilidade sem insistir por quase um minuto.
TIMEOUT_HTTP = (3, 6)
MAX_TENTATIVAS_HTTP = 2

def _get_com_retry(url: str, *, http_get=None, params=None,
                   timeout=TIMEOUT_HTTP,
                   sleep_fn: Callable[[float], Any] = time.sleep,
                   etapa: str = "http",
                   on_http_attempt: Optional[Callable[[dict], Any]] = None):
    """Repetição limitada em falhas temporárias. Telemetria por tentativa real.

    Callback recebe etapa, tentativa, duração, status ou erro, sem dados privados.
    """
    buscar = http_get if http_get is not None else requests.get
    for tentativa in range(1, MAX_TENTATIVAS_HTTP + 1):
        inicio = time.perf_counter()
        evento = {"etapa": etapa, "tentativa": tentativa}
        try:
            resposta = buscar(url, params=params, timeout=timeout)
            resposta.raise_for_status()
            evento.update({"resultado": "ok", "http_status": getattr(resposta, "status_code", 200)})
            return resposta
        except requests.HTTPError as exc:
            codigo = exc.response.status_code if exc.response is not None else None
            evento.update({"resultado": "erro_http", "http_status": codigo})
            if codigo not in {429, 500, 502, 503, 504} or tentativa == MAX_TENTATIVAS_HTTP:
                raise
        except (requests.Timeout, requests.ConnectionError) as exc:
            evento.update({"resultado": "erro_rede", "tipo_erro": type(exc).__name__})
            if tentativa == MAX_TENTATIVAS_HTTP:
                raise
        finally:
            evento["duracao_ms"] = round((time.perf_counter()-inicio)*1000, 1)
            if on_http_attempt is not None:
                on_http_attempt(evento)
        # Espera curta entre tentativas; não repete todo o agente nem o Gemini.
        sleep_fn(1)
    raise AssertionError("Fluxo de tentativas inesperado")


def _geocodificar(cidade: str, uf: str, *, http_get=None, sleep_fn=time.sleep,
                   on_http_attempt=None):
    # Open-Meteo permite local seguido de vírgula e área administrativa.
    parametros = {"name": f"{cidade}, {UF_ESTADOS[uf]}", "count": 100,
                  "language": "pt", "countryCode": "BR"}
    resposta = _get_com_retry(GEOCODING_URL, params=parametros, timeout=TIMEOUT_HTTP,
                              http_get=http_get, sleep_fn=sleep_fn,
                              etapa="geocodificacao", on_http_attempt=on_http_attempt)
    resultados = (resposta.json() or {}).get("results") or []
    exatos = [r for r in resultados
              if normalizar(r.get("name", "")) == normalizar(cidade)
              and normalizar(r.get("admin1", "")) == normalizar(UF_ESTADOS[uf])
              and r.get("country_code") == "BR"]
    if not exatos:
        # Alguns municípios retornam melhor ao consultar apenas pelo nome.
        resposta = _get_com_retry(GEOCODING_URL,
                                  params={**parametros, "name": cidade},
                                  timeout=TIMEOUT_HTTP, http_get=http_get, sleep_fn=sleep_fn,
                                  etapa="geocodificacao_fallback", on_http_attempt=on_http_attempt)
        resultados = (resposta.json() or {}).get("results") or []
        exatos = [r for r in resultados
                  if normalizar(r.get("name", "")) == normalizar(cidade)
                  and normalizar(r.get("admin1", "")) == normalizar(UF_ESTADOS[uf])
                  and r.get("country_code") == "BR"]
    if not exatos:
        raise ErroClima(f"Não foi possível confirmar '{cidade}, {uf}' na Open-Meteo.")
    # Em caso de duplicatas no mesmo município, priorize a localidade com maior população.
    geo = sorted(exatos, key=lambda r: int(r.get("population") or 0), reverse=True)[0]
    lat, lon = float(geo["latitude"]), float(geo["longitude"])
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ErroClima("Coordenadas meteorológicas inválidas.")
    return lat, lon, geo


def consultar_open_meteo(localizacao: str, http_get=None,
                         agora: Optional[date] = None,
                         sleep_fn: Callable[[float], Any] = time.sleep,
                         on_http_attempt: Optional[Callable[[dict], Any]] = None) -> dict:
    """Obtém 7 dias anteriores (modelo) + 7 de previsão para cidade/UF.

    `http_get`, `agora` e `sleep_fn` permitem testes sem rede.
    Os dados são regionais; não representam medição na propriedade.
    """
    cidade, uf = identificar_localizacao(localizacao)
    try:
        lat, lon, geo = _geocodificar(cidade, uf, http_get=http_get,
                                     sleep_fn=sleep_fn, on_http_attempt=on_http_attempt)
        params = {"latitude": lat, "longitude": lon, "timezone": "auto",
                  "past_days": 7, "forecast_days": 7,
                  "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max"}
        req = _get_com_retry(FORECAST_URL, params=params, timeout=TIMEOUT_HTTP,
                             http_get=http_get, sleep_fn=sleep_fn,
                             etapa="previsao", on_http_attempt=on_http_attempt)
        payload = req.json() or {}
        if payload.get("error"):
            raise ErroClima("Erro da Open-Meteo: " + str(payload.get("reason", "desconhecido")))
        timezone = payload.get("timezone") or "America/Sao_Paulo"
        dia_atual = agora if agora is not None else datetime.now(ZoneInfo(timezone)).date()
        daily = payload.get("daily") or {}
        datas = daily.get("time") or []
        if len(datas) < 14:
            raise ErroClima("Previsão retornou menos de 14 dias.")
        linhas = []
        for i, data_str in enumerate(datas):
            data_dia = date.fromisoformat(data_str)
            def campo(nome):
                serie = daily.get(nome) or []
                return serie[i] if i < len(serie) else None
            linhas.append({
                "data": data_dia.isoformat(), "dia_semana": dia_semana_pt(data_str),
                "temperatura_max_c": campo("temperature_2m_max"),
                "temperatura_min_c": campo("temperature_2m_min"),
                "precipitacao_mm": campo("precipitation_sum"),
                "probabilidade_chuva_pct": campo("precipitation_probability_max"),
            })
        anteriores = [r for r in linhas if dia_atual - timedelta(days=7) <= date.fromisoformat(r["data"]) < dia_atual]
        futuros = [r for r in linhas if dia_atual <= date.fromisoformat(r["data"]) < dia_atual + timedelta(days=7)]
        if len(anteriores) != 7 or len(futuros) != 7:
            raise ErroClima("A previsão não contém exatamente 7 dias anteriores e 7 futuros.")
        resultado = {
            "consultado": True,
            "localizacao": f"{geo['name']}, {geo['admin1']}, Brasil",
            "latitude": lat, "longitude": lon,
            "fuso_horario": timezone,
            "tipo_localizacao": "cidade_uf",
            "precisao_localizacao": "municipio_aproximado",
            "origem_coordenadas": "Open-Meteo Geocoding",
            "aviso_localizacao": "Previsão regional do modelo, não medição na propriedade rural.",
            "precipitacao_prevista_7_dias_mm": calcular_acumulado_previsao(futuros),
            "ultimos_7_dias": anteriores, "previsao_7_dias": futuros,
            "natureza_dados_passados": "Retrospectiva meteorológica de modelos Open-Meteo; não são medições diretas de estação.",
            "aviso": "Previsões são estimativas e podem mudar; as condições na propriedade podem diferir.",
            "fonte": "Open-Meteo", "url_fonte": "https://open-meteo.com/en/docs",
            "url_consulta": getattr(req, "url", FORECAST_URL),
            "consultado_em": datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds"),
        }
        return resultado
    except ErroClima:
        raise
    except (requests.RequestException, ValueError, KeyError, TypeError, ZoneInfoNotFoundError) as exc:
        raise ErroClima(f"Falha na consulta climática ({type(exc).__name__}).") from exc


def obter_clima(cidade: str, uf: str, **kwargs) -> dict:
    """Forma ideal de consumo pelo backend e pelo Agente Visual."""
    return consultar_open_meteo(f"{cidade}, {uf}", **kwargs)


def validar_clima_compartilhado(clima: dict, localizacao: str,
                               agora: Optional[date] = None) -> dict:
    """Valida clima que o backend repassa ao agente; não chama a API.

    Deve ser chamado apenas com dados de fonte confiável do backend.
    Previsões antigas e cidades diferentes são rejeitadas.
    """
    cidade, uf = identificar_localizacao(localizacao)
    if not isinstance(clima, dict) or clima.get("consultado") is not True:
        raise ErroClima("Clima compartilhado inválido: esperado objeto com consultado=true.")
    if clima.get("fonte") != "Open-Meteo" or clima.get("tipo_localizacao") != "cidade_uf":
        raise ErroClima("Clima compartilhado com fonte ou tipo de localização incompatíveis.")
    nome_esperado = f"{cidade}, {UF_ESTADOS[uf]}"
    if not normalizar(str(clima.get("localizacao", ""))).startswith(normalizar(nome_esperado)):
        raise ErroClima("O clima compartilhado não pertence à cidade/UF informada.")
    anteriores, futuros = clima.get("ultimos_7_dias"), clima.get("previsao_7_dias")
    if not isinstance(anteriores, list) or not isinstance(futuros, list) or len(anteriores) != 7 or len(futuros) != 7:
        raise ErroClima("Clima compartilhado sem os 14 dias esperados.")
    try:
        timezone = clima.get("fuso_horario") or "America/Sao_Paulo"
        hoje = agora if agora is not None else datetime.now(ZoneInfo(timezone)).date()
        datas = [date.fromisoformat(r["data"]) for r in anteriores + futuros]
        esperadas = [hoje + timedelta(days=i) for i in range(-7, 7)]
        if datas != esperadas:
            raise ErroClima("Clima pré-carregado desatualizado; consulte novamente a Open-Meteo.")
        for reg in anteriores + futuros:
            if reg.get("dia_semana") != dia_semana_pt(reg["data"]):
                raise ErroClima("Dia da semana incompatível no clima compartilhado.")
        resultado = copy.deepcopy(clima)
        resultado["precipitacao_prevista_7_dias_mm"] = calcular_acumulado_previsao(futuros)
        return resultado
    except (KeyError, TypeError, ValueError, ZoneInfoNotFoundError) as exc:
        raise ErroClima("Dados estruturados do clima compartilhado são inválidos.") from exc
