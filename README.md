<p align="center">
  <img src="docs/imagens/logo_animado.gif" alt="AquaVita" width="220">
</p>

<h1 align="center">AquaVita</h1>

**Assistente para quem cultiva morango.** O produtor conversa com o app, tira dúvidas de cultivo e manda foto de uma folha. O app diz se a folha parece **saudável** ou **doente**, mostra onde está o problema e sugere as doenças mais prováveis.

> Projeto acadêmico, desenvolvido como protótipo (MVP) de um sistema multiagente.

---

## ✨ O que o app faz

- 💬 **Responde dúvidas de cultivo** com base em publicações técnicas e mostra as fontes usadas. **Lembra a conversa** (memória só na RAM do servidor, apagada quando o app reinicia).
- 🌦️ **Considera o clima da região**, com previsão e histórico pelo Open-Meteo, e dá alertas, por exemplo de umidade alta que favorece fungos.
- 📷 **Analisa a foto da folha**, que pode sair como boa, ruim ou incerta. Quando sai incerta, o app pede outra foto e **junta as fotos da mesma folha** para decidir (até 3 fotos, guarda só um resumo de cada uma, sem a imagem, por 30 minutos).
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

Nenhuma folha doente passou como saudável. A evolução da rede, da v1 à v5, está em `notebooks/rede_folhas/` e `resultados/`.

## 🔁 MLOps

- **Teste automático (GitHub Actions):** a cada mudança no modelo, a rede é testada nas fotos de teste. O teste **fica vermelho se alguma doença passar como folha boa**. As fotos ficam criptografadas no repositório.
- **Registro de experimentos (MLflow):** cada treino guarda parâmetros, curvas, matriz de confusão e o modelo.
- **Monitoramento anônimo:** o app grava uma linha por foto apenas com números da análise. Não grava a foto, o nome, o local, o IP nem o horário.
- **Retreino:** ajuste fino com fotos incertas confirmadas por um agrônomo. O modelo novo só substitui o atual se for melhor que a v4.3.

## 📁 Pastas

| Onde | Conteúdo |
|---|---|
| raiz | O app: `app.py` (orquestrador), `analise_folha.py` (rede + regra v4.3), `segunda_opiniao.py` (Gemini), `rag_heatmap.py` (hipóteses), `cultivo_v151.py` e `cultivo_agente.py` (agente de Cultivo), `clima.py`, `relatorio.py`, `especialistas.py`, `monitor.py` |
| `web/` | A tela do app |
| `modelo/` | Rede usada pelo app (`folha_boa_ruim_v4.1.keras`) |
| `base_rag/` e `base_doencas/` | Bases de conhecimento do agente de Cultivo e das doenças |
| `mlops/` e `.github/` | Teste automático, MLflow, monitor e retreino |
| `notebooks/` | App no Colab (`app/AquaVita_App_Historico_de_fotos.ipynb`, versão anterior: `app/AquaVita_App_3.ipynb`), MLOps, rede de folhas v1 a v5, mapa de calor e testes |
| `resultados/` | Métricas e gráficos de cada versão |
| `docs/` | Documentação oficial v0.1 a v0.6, diagramas e perguntas da banca |
| `versoes_antigas/` | Versões anteriores do app, em ordem (01 a 14) |

## ▶️ Como rodar

**No Colab (mais fácil):** abra `notebooks/app/AquaVita_App_Historico_de_fotos.ipynb`, coloque a chave `GEMINI_API_KEY` nos Segredos do Colab (🔑) e rode tudo. No fim aparece um link para abrir o app.

**No computador** (Python 3.12):

```bash
pip install -r requirements.txt
python app.py
```

O app abre em `http://localhost:8000`. No Windows, também dá para dar dois cliques em `iniciar_windows.bat`.

Para ligar o chat e a segunda opinião, coloque a chave do Gemini na variável de ambiente `GEMINI_API_KEY`. Sem a chave, a análise de fotos funciona do mesmo jeito, só sem o Gemini. **Nunca suba a chave para o repositório.**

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
- A busca de especialistas usa resultados públicos da web (biblioteca ddgs, MIT) e o OpenStreetMap (© colaboradores do OpenStreetMap). O app não verifica nem recomenda esses profissionais.
- Os datasets de treino não estão neste repositório. As fotos de teste do MLOps estão criptografadas.
- Ficaram de fora, por passarem de 25 MB: `folha_doencas_v1.keras` e `folha_boa_ruim_v5.keras`.

## 👥 Equipe

- Nome 1
- Nome 2
- Nome 3

_Challenge 2 · [nome da instituição / turma]_
