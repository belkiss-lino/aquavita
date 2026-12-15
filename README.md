<p align="center">
  <img src="docs/imagens/logo_animado.gif" alt="AquaVita" width="220">
</p>

**Assistente para quem cultiva morango.** O produtor conversa com o app, tira dúvidas de cultivo e manda foto de uma folha. O app diz se a folha parece **saudável** ou **doente**, mostra onde está o problema e sugere as doenças mais prováveis.

> Projeto acadêmico, desenvolvido como protótipo (MVP) de um sistema multiagente.

---

## ✨ O que o app faz

- 💬 **Responde dúvidas de cultivo** com base em publicações técnicas e mostra as fontes usadas.
- 🌦️ **Considera o clima da região**, com previsão e histórico pelo Open-Meteo, e dá alertas, por exemplo de umidade alta que favorece fungos.
- 📷 **Analisa a foto da folha**, que pode sair como boa, ruim ou incerta. Quando sai incerta, o app pede outra foto.
- 🔥 **Mostra um mapa de calor** com a parte da folha que pesou na decisão.
- 🩺 **Sugere as 3 doenças mais prováveis** quando a folha está ruim.
- 📄 **Gera um relatório em PDF** para enviar a um agrônomo, já com até 5 especialistas da região que têm WhatsApp publicado.

## 🧠 Como funciona

```mermaid
flowchart LR
    T[Tela web] --> A[app.py]
    A -->|pergunta de texto| C[Agente de Cultivo<br/>Gemini + RAG + clima Open-Meteo]
    A -->|foto| D1[Rede própria v4.3 decide]
    D1 -->|incerta| G[Gemini dá a 2ª opinião]
    D1 -->|ruim| H[Top 3 hipóteses<br/>mapa de calor + base de doenças]
    H --> P[Relatório PDF + especialistas da região]
```

**Regra principal:** deixar uma doença passar é pior que um alarme falso. Por isso, na dúvida, o app não arrisca: ele pede outra foto ou consulta o Gemini.

A rede que classifica as folhas foi **criada e treinada do zero** pelo grupo. É uma rede convolucional pequena, sem modelo pré-treinado. Ela analisa a folha em pedaços, e cada pedaço "vota".

## 📊 Resultados

Teste com 21 fotos reais de folhas de morango, que não foram usadas no treino:

| Versão | Certas | Incertas (pede outra foto) | Erradas |
|---|:-:|:-:|:-:|
| Rede v4.3 sozinha | 15 | 6 | **0** |
| Rede v4.3 + Gemini nas incertas | 19 | 2 | **0** |

Nenhuma folha doente passou como saudável. A evolução da rede, da v1 à v5, está em `notebooks/app/rede_folhas/` e `resultados/`.

## 🔁 MLOps

- **Teste automático (GitHub Actions):** a cada mudança no modelo, a rede é testada nas fotos de teste. O teste **fica vermelho se alguma doença passar como folha boa**. As fotos ficam criptografadas no repositório.
- **Registro de experimentos (MLflow):** cada treino guarda parâmetros, curvas, matriz de confusão e o modelo.
- **Monitoramento anônimo:** o app grava uma linha por foto apenas com números da análise. Não grava a foto, o nome, o local, o IP nem o horário.
- **Retreino:** ajuste fino com fotos incertas confirmadas por um agrônomo. O modelo novo só substitui o atual se for melhor que a v4.3.

## 📁 Pastas

| Onde | Conteúdo |
|---|---|
| raiz | O app: `app.py` (orquestrador), `analise_folha.py` (rede + regra v4.3), `segunda_opiniao.py` (Gemini), `rag_heatmap.py` (hipóteses), `cultivo_v151.py` e `cultivo_agente.py` (agente de Cultivo), `clima.py`, `relatorio.py`, `agronomos.py` (agrônomos da região), `monitor.py` (log anônimo do MLOps, não usado pelo app do Colab) |
| `web/` | A tela do app |
| `modelo/` | Rede usada pelo app (`folha_boa_ruim_v4.1.keras`) |
| `base_rag/` e `base_doencas/` | Bases de conhecimento do agente de Cultivo e das doenças |
| `mlops/` e `.github/` | Teste automático, MLflow, monitor e retreino |
| `notebooks/app/` | App no Colab (`AquaVita_App_Completo_Colab.ipynb`) e, em subpastas, MLOps (`mlops/`), rede de folhas v1 a v5 (`rede_folhas/`), mapa de calor e doenças (`doencas_mapa_calor/`) e testes (`testes/`) |
| `resultados/` | Métricas e gráficos de cada versão |
| `docs/` | Documentação oficial v0.1 a v0.6, diagramas e perguntas da banca |
| `versoes_antigas/` | Versões anteriores do app, em ordem (01 a 14) |

## ▶️ Como rodar

### Opção 1: Colab (mais fácil, não precisa instalar nada)
1. Abra `notebooks/app/AquaVita_App_Completo_Colab.ipynb` no Colab (no GitHub: abra o arquivo e troque `github.com` por `githubtocolab.com` no endereço, ou no Colab use Arquivo > Abrir notebook > GitHub).
2. Opcional: nos Segredos do Colab (🔑), crie `GEMINI_API_KEY` com a sua chave e ligue o "Acesso do notebook".
3. Ambiente de execução > Executar tudo. Em 2 a 3 minutos aparece o link do app.

O notebook é independente: já traz a rede treinada, as bases e as fontes dentro dele.

### Opção 2: no computador (Python 3.10 a 3.13)
```bash
git clone https://github.com/belkiss-lino/aquavita.git
cd aquavita
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
O app abre em `http://localhost:8000`. No Windows, também dá para dar dois cliques em `iniciar_windows.bat`.

**Chave do Gemini (opcional):** defina a variável de ambiente `GEMINI_API_KEY` antes de rodar
(Windows: `set GEMINI_API_KEY=sua_chave`; Mac/Linux: `export GEMINI_API_KEY=sua_chave`)
ou crie um arquivo `chave_gemini.txt` com a chave ao lado do `app.py` (ele está no `.gitignore`).
Sem chave, a análise de fotos, o mapa de calor, as hipóteses e o PDF funcionam; ficam desligados o chat de cultivo e a conferência "é folha de morango?". **Nunca suba a chave para o repositório.**

### Conferir se o modelo reproduz os números
O GitHub Actions (`.github/workflows/testar_modelo.yml`) roda `mlops/avaliar_fotos.py` nas 21 fotos de teste (criptografadas) e espera 15 certas, 6 incertas e 0 erradas.

## ⚠️ Limitações

- A rede **não identifica pragas** (furos, insetos). Só o Gemini comenta sobre elas.
- A rede **não confere se a folha é de morango**: qualquer folha verde é analisada. Sem o Gemini, o app avisa que não fez essa conferência.
- As hipóteses de doença são **sugestões**, não um diagnóstico. A porcentagem mostra a semelhança, não a chance de ser aquela doença.
- **O app não substitui um agrônomo.**

## 📜 Licenças e uso

Projeto **acadêmico e sem fins comerciais**.

- Dataset Tipburn: **somente uso não comercial**. A rede v4.1 foi treinada com ele.
- Pl@ntNet: CC BY-SA · dataset do Roboflow: CC BY 4.0 · Open-Meteo: uso não comercial gratuito, dados CC BY 4.0.
- A base do RAG tem trechos de publicações técnicas, citadas no app, e serve apenas para uso acadêmico.
- A busca de agrônomos usa o Google Places (opcional, com chave `GOOGLE_MAPS_API_KEY`) ou páginas públicas, respeitando o robots.txt. O app não verifica nem recomenda esses profissionais.
- Os datasets de treino não estão neste repositório. As fotos de teste do MLOps estão criptografadas.
- Ficaram de fora, por passarem de 25 MB: `folha_doencas_v1.keras` e `folha_boa_ruim_v5.keras`.

## 👥 Equipe

- Belkiss Lino
- Fabiano Borges
- Guilherme Oliveira
- Mariana
- Matheus Vasconcellos
- Vitória Pereira

_Challenge 2 · Institudo Eldorado
