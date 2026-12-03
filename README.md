[README.md](https://github.com/user-attachments/files/35755408/README.md)
# 
<p align="center">
<img width="600" height="100" alt="AquaVita_logo_animado_A_pulinho" src="https://github.com/user-attachments/assets/260bd904-eb90-43c2-87da-64fbb5e61ba2" />
</p>

**Assistente para quem cultiva morango.** O produtor conversa com o app, tira dúvidas de cultivo e manda foto de uma folha. O app diz se a folha parece **saudável** ou **doente**, mostra onde está o problema e sugere as doenças mais prováveis.

> Projeto acadêmico, desenvolvido como protótipo (MVP) de um sistema multiagente.

---

## O que o app faz

- **Responde dúvidas de cultivo** com base em publicações técnicas e mostra as fontes usadas.
- **Considera o clima da região**, com previsão e histórico pelo Open-Meteo, e dá alertas, por exemplo de umidade alta que favorece fungos.
- **Analisa a foto da folha**, que pode sair como boa, ruim ou incerta. Quando sai incerta, o app pede outra foto.
- **Mostra um mapa de calor** com a parte da folha que pesou na decisão.
- **Sugere as 3 doenças mais prováveis** quando a folha está ruim.
- **Gera um relatório em PDF** para enviar a um agrônomo.

## Como funciona

```mermaid
flowchart LR
    T[Tela web] --> A[app.py]
    A -->|pergunta de texto| C[Agente de Cultivo<br/>Gemini + RAG + clima Open-Meteo]
    A -->|foto| D1[Rede própria v4.3 decide]
    D1 -->|incerta| G[Gemini dá a 2ª opinião]
    D1 -->|ruim| H[Top 3 hipóteses<br/>mapa de calor + base de doenças]
    H --> P[Relatório PDF para o agrônomo]
```

A rede que classifica as folhas foi **criada e treinada do zero** pelo grupo. É uma rede convolucional pequena, sem modelo pré-treinado. Ela analisa a folha em pedaços, e cada pedaço "vota".

## Resultados

Teste com 21 fotos reais de folhas de morango, que não foram usadas no treino:

| Versão | Certas | Incertas (pede outra foto) | Erradas |
|---|:-:|:-:|:-:|
| Rede v4.3 sozinha | 15 | 6 | **0** |
| Rede v4.3 + Gemini nas incertas | 19 | 2 | **0** |

Nenhuma folha doente passou como saudável. A evolução da rede, da v1 à v4, está em `notebooks/rede_folhas/` e `resultados/`.

## MLOps

- **Teste automático (GitHub Actions):** a cada mudança no modelo, a rede é testada nas fotos de teste. O teste **fica vermelho se alguma doença passar como folha boa**. As fotos ficam criptografadas no repositório.
- **Registro de experimentos (MLflow):** cada treino guarda parâmetros, curvas, matriz de confusão e o modelo.
- **Monitoramento anônimo:** o app grava uma linha por foto apenas com números da análise. Não grava a foto, o nome, o local, o IP nem o horário.
- **Retreino:** ajuste fino com fotos incertas confirmadas por um agrônomo. O modelo novo só substitui o atual se for melhor que a v4.3.

## Pastas

| Pasta | Conteúdo |
|---|---|
| `src/` | O app: servidor (`app.py`), agentes, clima, relatório e tela (`web/`) |
| `modelo/` | Rede usada pelo app (`folha_boa_ruim_v4.1.keras`) |
| `data/` | Bases de conhecimento do RAG e das doenças |
| `notebooks/` | Treinos e testes (rede de folhas v1 a v5, mapa de calor, Colab único) |
| `resultados/` | Métricas e gráficos de cada versão |
| `mlops/` e `.github/` | Teste automático, MLflow, monitor e retreino |
| `docs/` | Documentação oficial e diagramas |
| `versoes_antigas/` | Versões anteriores do app |

## Como rodar

Você precisa do Python 3.12.

```bash
pip install -r requirements.txt
cd src
python app.py
```

O app abre em `http://localhost:8000`. No Windows, também dá para dar dois cliques em `iniciar_windows.bat`.

Para ligar o chat e a segunda opinião, crie uma chave do Gemini e coloque na variável de ambiente `GEMINI_API_KEY` (ou copie `.env.example` para `.env` e preencha). Sem a chave, a análise de fotos funciona do mesmo jeito, só sem o Gemini. **Nunca suba a chave para o repositório.**

## Limitações

- A rede **não identifica pragas** (furos, insetos). Só o Gemini comenta sobre elas.
- A rede **não confere se a folha é de morango**: qualquer folha verde é analisada. Sem o Gemini, o app avisa que não fez essa conferência.
- As hipóteses de doença são **sugestões**, não um diagnóstico. A porcentagem mostra a semelhança, não a chance de ser aquela doença.
- **O app não substitui um agrônomo.**

## Licenças e uso

Projeto **acadêmico e sem fins comerciais**.

- Dataset Tipburn: **somente uso não comercial**. A rede v4.1 foi treinada com ele.
- Pl@ntNet: CC BY-SA · dataset do Roboflow: CC BY 4.0 · Open-Meteo: uso não comercial gratuito, dados CC BY 4.0.
- A base do RAG tem trechos de publicações técnicas, citadas no app, e serve apenas para uso acadêmico.
- Os datasets de treino e as fotos não estão neste repositório.

## Equipe

- Guilherme
- Belkiss Lino
- Fabiano
- Matheus
- Vitória
- Mariana

_Challenge 2 · 
