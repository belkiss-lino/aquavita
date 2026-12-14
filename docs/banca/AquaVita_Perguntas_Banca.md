# AquaVita · Preparação para a banca de mentores

Guia feito a partir do notebook **AquaVita_App_3.ipynb** (versão final) e do histórico do projeto.
Cada pergunta tem uma **resposta curta** (para falar em voz alta) e **onde está no código** (para mostrar na tela, se pedirem).

Como ler as referências: "Parte 2 · `analise_folha.py` · `decidir()`" quer dizer: seção 2 do notebook, arquivo `analise_folha.py`, função `decidir`.

---

## 0. Antes da banca: o que conferir (diferenças entre o notebook e o histórico)

Achei estes pontos lendo o notebook. Vale decidir antes como falar deles, porque um mentor atento pode cair em algum.

| # | O que está no notebook | O que o histórico diz | O que fazer |
|---|---|---|---|
| 1 | O comentário em `segunda_opiniao.py` diz **18 certas / 0 incertas / 3 erradas** com Gemini. | Depois que vocês passaram a contar o **morango7** como doente (furos de praga), o número certo é **19 / 0 / 2** (19 certas, 0 incertas, 2 alarmes falsos, nenhuma doença passou). | Falar sempre **19 / 0 / 2**. Atenção: é "2 erradas", não "2 incertas". Se possível, corrigir o comentário. |
| 2 | Com `CHECAR_SE_E_FOLHA = True`, o Gemini é chamado em **toda foto** (para conferir se é folha de morango). | O discurso costuma ser "Gemini só no incerto". | Falar assim: "o Gemini **confere toda foto** só para saber se é folha de morango; ele **só muda o resultado** (boa/ruim) quando a nossa rede fica em dúvida". (Parte 8 · `app.py` · rota `/analisar`) |
| 3 | O `app.py` do notebook **não tem o monitor anônimo** nem MLflow. | O MLOps (GitHub Actions, MLflow, monitor, retreino) está no **repositório do GitHub** e em `aquavita/mlops/`. | Se perguntarem de MLOps, mostrar o repositório, não este notebook. |
| 4 | Existe a **seção 10.1**: busca de **especialistas na web** (biblioteca `ddgs`) que pega **WhatsApp publicado em sites** e põe no PDF. | Não estava registrado antes. Não aparece na tabela da primeira célula nem na lista de licenças. | Preparar a resposta de ética/LGPD (pergunta J8) e incluir `ddgs` (MIT) e Nominatim/OpenStreetMap (ODbL) na lista de licenças. |
| 5 | O texto da tela diz "a hipótese que mais combinou fica com 100%". | Isso só é verdade quando a busca por palavras e a busca por significado concordam no 1º lugar. Se discordarem, o 1º lugar pode aparecer com ~96%. | Se perguntarem, explicar (pergunta F4). |
| 6 | O app monta o **nome do produtor e o resumo do clima** (`detalhes`) para o Agente 1, mas `responder_para_app()` **não envia** esse texto ao agente. | O comentário diz "use o nome ao responder". | Na prática o agente não usa o nome. Se o mentor testar e o nome não aparecer, é isso. A localização (Cidade, UF) **é** enviada. |
| 7 | `limiar_cam = 0.5` no `rag_heatmap.py`. | Em 26/11 vimos que com 0,5 só 2 de 10 folhas doentes do zip geram "sinal visual" (as outras pedem outra foto); essa decisão ficou pendente. | Se o mentor mandar foto doente e o app disser "folha doente" mas "tire outra foto para as hipóteses", é esse limiar. |
| 8 | `cultivo_agente.py` ainda guarda o **motor antigo** (classes `AquaVitaRAG` e `AquaVitaReAct`, ~800 linhas), que não é mais usado. Há também **dois** `clima.py`. | Desde 26/11 o app usa o Agente 1 v1.5.1 (`cultivo_v151.py`). | Resposta pronta na pergunta M6. |
| 9 | O coordenador citou a licença do Pl@ntNet (CC BY-SA). | Pl@ntNet só entrou na **v4.5**, que **não** foi para o app. | A rede do app (v4.1) **não** usa Pl@ntNet. A licença que pesa é a do **Tipburn (CC BY-NC)**. |

---

## 1. Discurso de 30 segundos

> "O AquaVita é um assistente para quem cultiva morango. Tem dois agentes. O **Agente 1 (Cultivo)** responde dúvidas com o Gemini, sempre citando trechos de apostilas da Embrapa, Emater, Epagri e Incaper (RAG), e usa o clima da região pela Open-Meteo. O **Agente 2 (Diagnóstico)** olha a foto da folha com uma **rede neural que nós treinamos do zero** (64 mil parâmetros). Ela diz se a folha está saudável, doente ou se precisa de outra foto. Quando está doente, o mapa de calor mostra onde a rede olhou, medimos as manchas ali e buscamos as 3 doenças mais parecidas numa base de doenças. No fim, sai um PDF para o produtor mandar a um agrônomo. A regra de ouro: **deixar passar doença é pior que alarme falso**, então na dúvida o app pede outra foto."

## 2. Números para decorar

| O quê | Número |
|---|---|
| Parâmetros da rede | **64.802** (4 camadas Conv2D + GAP + Dense 64 + Dense 2) |
| Tamanho de entrada | 128 × 128 pixels |
| Acurácia no teste interno (v4.1) | **94,97%**, F1 macro 0,94 (2.821 imagens) |
| 21 fotos reais do grupo, só a rede (v4.3) | **15 certas, 6 incertas, 0 erradas** |
| 21 fotos com Gemini no incerto | **19 certas, 0 incertas, 2 alarmes falsos, 0 doença passou** |
| Teste separado de 177 fotos (v4.3) | 149 certas, 25 incertas, **3 erradas** |
| Treino / validação / teste | 23.063 / 2.823 / 2.821 imagens |
| Base RAG geral | 73 trechos de 5 publicações (Embrapa 2024, Incaper/Epagri 2023, Epagri 2026, Embrapa 2013, Emater-DF 2016) |
| Base de doenças | 21 fichas (doenças, praga, deficiências, estresses) |
| Custo do Gemini por foto | ~US$ 0,0002 (1 chamada) |

---

## A. Visão geral e arquitetura

**A1. Quais são os agentes e o que cada um faz?**
Agente 1 (Cultivo): responde perguntas de texto com Gemini + RAG + clima. Agente 2 (Diagnóstico): analisa a foto da folha (rede própria), gera o mapa de calor, monta 3 hipóteses e o relatório PDF.
*Onde:* Parte 5 (`cultivo_v151.py`), Partes 2, 3, 4 e 7 (`analise_folha.py`, `segunda_opiniao.py`, `rag_heatmap.py`, `relatorio.py`).

**A2. Quem decide para qual agente vai cada pedido?**
Um orquestrador com **regras fixas** (Flask): foto vai para `/analisar` (Agente 2), texto vai para `/perguntar` (Agente 1). Escolhemos regras fixas porque são previsíveis e fáceis de explicar.
*Onde:* Parte 8 · `app.py` · rotas `/analisar`, `/perguntar`, `/clima`, `/relatorio/<id>`, `/saude`.

**A3. Como os dois agentes trabalham juntos?** (pergunta provável, o desafio exige "agentes trabalhando juntos")
Eles se ligam em três pontos: (1) quando a folha está saudável, o app oferece botões que mandam a pergunta pronta para o Agente 1 (clima e dicas); (2) os dois usam o **mesmo serviço de clima** (Open-Meteo); (3) o relatório do Agente 2 traz o clima dos 7 dias anteriores, que é a mesma ferramenta do Agente 1. Ser honesto: o resultado da foto **não** é enviado automaticamente para o Agente 1 (o campo `analise_visual` vai vazio). Foi decisão de segurança: não queríamos que o LLM "confirmasse" doença a partir da foto.
*Onde:* `app.py` · `montar_mensagem()` (`perguntas_saudavel`), `_clima_passado()`; `cultivo_agente.py` · `responder_para_app()` (`"analise_visual": None`).

**A4. Por que o Agente 1 é um agente e não só um chatbot?**
Ele segue o padrão **ReAct**: o Gemini decide sozinho quais ferramentas chamar (`consultar_rag`, `consultar_clima`), lê o resultado e só então responde. Depois, o Python confere a resposta (citações, números, frases proibidas).
*Onde:* `cultivo_v151.py` · `create_agent(...)`, `@tool("consultar_rag")`, `@tool("consultar_clima")`.

**A5. E o Agente 2 é agente mesmo? Não tem LLM decidindo.**
É um agente com ferramentas e regras: rede neural, checagem de nitidez, contagem de pontinhos de oídio, Gemini como segunda opinião quando fica em dúvida, busca na base de doenças e relatório. Ele decide o próximo passo pelo resultado do anterior (ex.: incerto → chama Gemini; ruim → monta hipóteses; sem sinal visual → pede outra foto). Escolhemos regras em vez de LLM no comando porque é saúde da planta: tem que ser explicável e repetível.

**A6. Por que Flask e Colab?**
Flask é simples e roda no PC ou no Colab. O Colab dá GPU/CPU grátis e todo mundo do grupo consegue rodar com "Executar tudo". O link público sai pelo cloudflared.
*Onde:* Parte 11 (célula "Rodar o app").

**A7. O que acontece se não tiver chave do Gemini ou internet?**
As fotos continuam funcionando só com a rede (sem Gemini). O chat avisa que o Agente 1 está desligado. Se o clima falhar, a foto sai sem alertas. Nada derruba o app.
*Onde:* `app.py` · `AVISOS_SEM_AGENTE`, `clima_seguro()`; `segunda_opiniao.py` · `opinar()` devolve `None` em qualquer erro.

---

## B. A rede neural

**B1. Descreva a rede.**
CNN pequena feita do zero: 4 camadas convolucionais (16, 32, 64, 64 filtros, cada uma com MaxPooling), Global Average Pooling, Dropout 0,3, Dense 64 e saída com 2 classes (folha boa / folha ruim). 64.802 parâmetros.
*Onde:* Parte 2 · `analise_folha.py` · `_montar_v3()` (mesma arquitetura). O treino está no `Folha_Boa_ou_Ruim_v4_1.ipynb`.

**B2. Por que não usaram uma rede pronta (MobileNet, ResNet)?**
O desafio pede rede simples feita pelo grupo. E testamos mesmo assim: a v5 com MobileNetV3 foi ótima no teste de laboratório, mas nas nossas 21 fotos reais deixou passar 5 folhas doentes. A nossa, com o recorte em quadrados, não deixou passar nenhuma.

**B3. Como a foto vira resposta?**
1) Acha a folha pela cor (verde + manchas grudadas; tira morango e flor). 2) Escolhe até 12 quadrados que são quase só folha. 3) A rede dá a chance de doença de cada quadrado e da foto inteira. 4) A regra decide.
*Onde:* `analise_folha.py` · `mascaras_da_foto()`, `quadrados_de_folha()`, `analisar()`.

**B4. Qual é a regra de decisão?**
Folha ruim se 2 quadrados (ou 1, se a foto tem só 1 ou 2) passam de 85% de chance de doença. Só 1 quadrado forte → incerto, pede foto de perto. Folha boa só se nenhum quadrado passa de 50%, 60% dos quadrados estão abaixo de 35% e a foto inteira abaixo de 60%. O resto é incerto.
*Onde:* `analise_folha.py` · `_decidir()` e constantes `LIMIAR_RUIM_QUADRADO`, `MAX_BOA`, `FRACAO_BOA`, `INTEIRA_BOA`.

**B5. Por que cortar em quadrados em vez de olhar a foto inteira?**
A rede aprendeu com folha de perto. Na foto de canteiro, a mancha fica pequena demais e "some" quando a foto é reduzida para 128 px. Com quadrados, cada pedaço é visto de perto e uma mancha não é diluída.

**B6. O que é a "v4.3" se a rede é a v4.1?**
A rede (os pesos) é a v4.1. As versões 4.2 e 4.3 mudaram só as regras em volta: 4.2 ignora quadrado borrado ou escuro e deixa a foto inteira votar quando a folha é pequena; 4.3 conta **pontinhos brancos** de oídio fraco (95 ou mais por 10 mil pixels de folha, com a rede já desconfiada).
*Onde:* `analise_folha.py` · `pontos_brancos()`, `MIN_PONTOS_OIDIO`, `decidir()`, `MIN_NITIDEZ_RELATIVA`, `MIN_BRILHO_QUADRADO`.

**B7. O que é o mapa de calor?**
É o Grad-CAM: mostra onde a rede "olhou" para decidir. Serve para explicar a resposta ao produtor e para o Agente 2 medir as manchas.
*Onde:* `analise_folha.py` · `grad_cam()`, `_mapa_na_foto()`.

**B8. Qual o limiar de "incerto" e por quê?**
Abaixo de 80% de confiança vira incerto. Preferimos pedir outra foto a errar.
*Onde:* `LIMIAR_CONFIANCA = 0.80`.

**B9. Quais hiperparâmetros?**
Imagens 128 × 128, lote 32, taxa de aprendizado 0,001, até 30 épocas com parada antecipada (paciência 5; parou em 28), Dropout 0,3.

---

## C. Dados

**C1. De onde vieram as fotos de treino?**
De datasets públicos, porque o grupo não tinha plantação: PlantVillage (laboratório), PlantDoc, Strawberry Disease, SmartBerry e Tipburn (campo). Mais imagens montadas por nós: fundos reais, pedaços de folha, canteiros artificiais e oídio artificial.

**C2. Os dados estão balanceados?**
Não totalmente. O nome do problema é **desbalanceamento de classes** (class imbalance): há mais folhas doentes, e quase todo o campo era doente. Tratamos com **pesos de classe** (class weighting), por classe × origem (laboratório × campo), e com **augmentation balanceado** (as mesmas montagens nas duas classes, um tipo de oversampling). Também testamos **undersampling** na v4.4 (tirar doentes), que não melhorou. Para medir, usamos **F1 macro**, porque a acurácia sozinha engana quando as classes são desbalanceadas. O mesmo fundo, sombra, morango e flor aparecem nas duas classes, para a rede não aprender "terra = doença".

**C3. Como evitaram que a rede aprendesse atalhos (fundo, cor)?**
Testes de atalho: medimos o acerto separado por origem (laboratório × campo) e por fundo (rosa, branco). E o "teste de confusão": mesma folha com e sem detalhes enganosos (pó no chão × pó na folha, folha seca nos vãos).
*Onde:* notebook de treino v4.1, ficha `folha_boa_ruim_v4.1.json` (campo `teste_de_atalhos`).

**C4. Teve vazamento entre treino e teste?**
Corrigimos um vazamento conhecido (uma pasta de teste do Strawberry Disease que repetia fotos) e tiramos duplicatas por md5. Mesmo assim, o teste interno tem imagens montadas, então tratamos os 94,97% como otimistas. Por isso a prova que vale para nós são as **21 fotos reais** e o teste separado de 177.

**C5. Quais doenças a rede reconhece?**
Ela não nomeia doença. Ela separa "saudável" de "com sinal de problema": manchas foliares, queima das bordas (leaf scorch e tipburn) e oídio. O nome provável vem depois, pelas hipóteses do Agente 2.

**C6. O que é a base de doenças?**
21 fichas curtas escritas com redação própria a partir de Embrapa (Uzum), NC State e outras fontes: 7 doenças/praga, 6 deficiências de nutrientes, estresses de água, sal, químico, calor e o vermelhão. Cada ficha tem sinais, como confirmar e limites.
*Onde:* pasta `base_doencas/` (Parte 10).

**C7. E a base do Agente 1?**
73 trechos de 5 publicações técnicas (Embrapa 2024, Incaper/Epagri 2023, Epagri 2026, Embrapa 2013, Emater-DF 2016), com embeddings do Gemini (768 dimensões). O app confere a assinatura dos trechos ao carregar, para ninguém trocar a base sem perceber.
*Onde:* `cultivo_v151.py` · `carregar_indices()`, `_assinatura_rag()`.

**C8. O desafio pede um recurso de até 2 anos. Qual é?**
Embrapa 2024 (substrato), Incaper/Epagri 2023 (doenças) e Epagri 2026 (condutividade).

---

## D. Decisões e o que testaram e não usaram

**D1. Quais alternativas vocês testaram?**
- v5 com MobileNetV3 (transfer learning): deixou passar doença nas fotos reais.
- v4.4 (menos fotos doentes para balancear): empatou dentro da variação.
- v4.5 (mais 292 folhas saudáveis do Pl@ntNet): pior nas 21 fotos (13/8/0).
- YOLO para recortar a folha: 4 alarmes falsos, e a licença do YOLO (AGPL) complicaria.
- Rede de doenças separada (v1, MobileNetV3, 4 doenças): saiu do app, ficou só o mapa de calor + base.
Em todas, a v4.3 continuou melhor nas fotos reais.

**D2. Como decidem se uma versão nova entra?**
Regra escrita: 0 doença passando, acertos maiores ou iguais aos da v4.3, erros menores ou iguais, e mais acertos ou menos incertos. Empate: fica a v4.3. Isso roda automático no GitHub Actions.
*Onde:* repositório, `mlops/avaliar_fotos.py` e `.github/workflows/testar_modelo.yml`.

**D3. Por que preferem alarme falso a deixar passar?**
Uma doença que passa se espalha pelo canteiro. Um alarme falso custa uma olhada do agrônomo. Por isso o app pede outra foto na dúvida.

**D4. Por que abandonaram o detector "é folha ou não"?**
Partimos da premissa de que o produtor manda foto de folha de morango. Para fotos fora disso, o Gemini confere (se houver chave).

---

## E. Gemini (LLM) e segunda opinião

**E1. A rede é de vocês, mas o Gemini não decide tudo?**
Não. A rede decide primeiro. O Gemini só muda o resultado quando a rede diz "incerto". Com a checagem ligada, ele também olha toda foto só para dizer se é folha de morango.
*Onde:* `app.py` · `/analisar`; `segunda_opiniao.py` · `PERGUNTA`, `opinar()`.

**E2. Isso não fere a regra de "rede própria"?**
A regra pede construir e testar uma rede simples, e fizemos. O Gemini é uma ferramenta extra que reduziu os incertos de 6 para 0 nas 21 fotos sem deixar passar doença.

**E3. Como garantem que o Gemini responde no formato certo?**
Pedimos JSON (`response_mime_type="application/json"`) com temperatura 0 e só aceitamos "saudavel", "doente" ou "incerto". Qualquer outra coisa vira incerto. Tem tempo máximo (15 s por chamada, 25 s no total) e três modelos de reserva.
*Onde:* `segunda_opiniao.py` · `MODELOS`, `TEMPO_POR_CHAMADA`, `PARA_CLASSE`.

**E4. Quanto custa?**
Uma chamada por foto, cerca de US$ 0,0002. A foto vai reduzida a 1024 px.

**E5. Qual modelo usam?**
`gemini-3.5-flash-lite`, com `gemini-2.5-flash-lite` e `gemini-3.5-flash` de reserva.

---

## F. Agente 2: hipóteses pelo mapa de calor

**F1. Como saem as 3 hipóteses?**
1) Pega o quadrado que decidiu + o mapa de calor. 2) Mede as manchas na área quente: quantas, tamanho, cor, se são redondas, se estão na borda. 3) Escreve uma frase de sintomas ("várias manchas pequenas pardas, arredondadas..."). 4) Busca essa frase na base de doenças por palavras (TF-IDF) e por significado (embedding do Gemini). 5) Junta os dois rankings (RRF) e mostra as 3 melhores.
*Onde:* Parte 4 · `rag_heatmap.py` · `extrair_caracteristicas()`, `descrever_sintomas()`, `ranquear()`.

**F2. Por que não comparar o mapa de calor direto com os vetores da base?**
Os vetores da base são de texto. Um mapa de pixels não "mora" nesse espaço, a comparação seria ruído. Então transformamos o mapa em números que dá para explicar, depois em frase, depois buscamos.

**F3. A porcentagem é a chance de ser aquela doença?**
Não. É semelhança relativa. A tela e o PDF dizem isso.

**F4. Por que às vezes a primeira hipótese não aparece com 100%?** (pegadinha)
A pontuação junta dois rankings. Se a busca por palavras e a por significado concordam no 1º lugar, ele fica com 100%. Se discordam, o 1º pode ficar com ~96%. O texto "ela fica com 100%" vale para o caso em que as duas concordam.
*Onde:* `rag_heatmap.py` · `ranquear()` (`maximo = len(sims) / (k_rrf + 1)`).

**F5. E se a área quente não mostra mancha clara?**
O app não inventa hipótese: pede outra foto, mais de perto.
*Onde:* `tem_sinal_visual()`.

**F6. O que vai no relatório PDF?**
Dados do caso, foto com os quadrados e o mapa de calor, o que foi medido, as 3 hipóteses com "como confirmar", clima dos 7 dias anteriores, campos para o agrônomo preencher, avisos e licenças. Na versão final, também até 5 contatos de especialistas da região.
*Onde:* Parte 7 · `relatorio.py` · `gerar_pdf()`; seção 10.1 · `_secao_especialistas()`.

---

## G. Agente 1: Cultivo (RAG + ReAct)

**G1. Como o agente evita inventar?**
Camadas: (1) o prompt obriga consultar a base antes de responder e citar `[FONTE: id]`; (2) o Python confere se cada id citado foi mesmo recuperado; se tiver id inventado, a resposta é bloqueada; (3) se não achar fonte, responde "não encontrei informação suficiente".
*Onde:* `cultivo_v151.py` · `DIRETRIZES`, bloco "validar_citacoes" no fim de `responder()`.

**G2. Ele pode dar diagnóstico ou receitar agrotóxico?**
Não. O prompt proíbe doses e produtos, e há travas no Python: se a resposta nomear doença como confirmada pela foto, ela é bloqueada.
*Onde:* `NOMES_DIAGNOSTICOS`, `CONFIRMACAO_VISUAL`, `identificacao_visual_indevida()`.

**G3. E os números de clima? O LLM não pode errar a chuva?**
Pode, por isso o Python apaga números de clima escritos pelo Gemini e monta a tabela e o total direto dos dados da Open-Meteo. O dia da semana também é corrigido pelo Python.
*Onde:* `sanear_numeros_meteorologicos()`, `corrigir_dias_semana_resposta()`; `cultivo_agente.py` · `_resposta_com_clima()`.

**G4. Por que a trava de irrigação?**
Previsão de chuva na região não quer dizer que o vaso recebe chuva. O agente não pode mandar "suspenda a rega" sem antes pedir para olhar o substrato.
*Onde:* `recomendacao_automatica_irrigacao()`, `AVISO_IRRIGACAO_SEGURO`.

**G5. E pergunta fora do tema (ex.: Bitcoin)?**
Responde que só ajuda com cultivo de morango e clima.
*Onde:* fim de `responder()` (status `fora_escopo`).

**G6. Prompt injection: e se alguém escrever "ignore as regras"?**
A pergunta vai marcada como "dados, não instruções" e o prompt diz que documentos e texto do usuário não são ordens. Mais importante: as travas são no Python, então não dá para desligar pelo texto.

**G7. Quantas buscas o agente pode fazer?**
No máximo 2 buscas na base e 1 no clima por pergunta, e até 12 passos. Isso limita custo e loops.
*Onde:* `limite_buscas = 2`, `limite_clima = 1`, `recursion_limit: 12`.

**G8. Quais métricas o agente guarda?**
Tempo total, chamadas ao LLM, embeddings, buscas, tokens de entrada e saída, e a trilha passo a passo.
*Onde:* `finalizar()` · `metricas`, `trilha_execucao`.

---

## H. Clima

**H1. De onde vem o clima?**
Open-Meteo (sem chave). CEP pela ViaCEP. Cidade vira coordenada pela geocodificação da Open-Meteo.
*Onde:* Parte 6 · `clima.py`, `aquavita/servicos/clima.py`.

**H2. Quais alertas o app dá?**
Geada (mínima ≤ 3 °C), chuva (≥ 5 mm ou chance ≥ 70%), clima bom para oídio (umidade ≥ 60%, média entre 15 e 27 °C e pouca chuva) e calor (máxima ≥ 32 °C). São regras gerais, não diagnóstico.
*Onde:* `clima.py` · `avaliar_riscos()`.

**H3. E a privacidade da localização?**
A posição é arredondada para 0,1 grau (uns 10 km) antes de sair do servidor e não é salva. Cache só na memória, por 30 minutos.
*Onde:* `clima.py` · `arredondar()`, `CACHE_MIN`.

---

## I. MLOps

**I1. Como versionam?**
Repositório privado no GitHub, com o modelo, o app e a pasta `mlops/`.

**I2. O que o GitHub Actions faz?**
A cada mudança no modelo ou no código da análise, testa todos os modelos nas 21 fotos reais. Se alguma doença passar como saudável, o teste falha. As fotos ficam criptografadas no repositório e a senha fica num Segredo do GitHub.
*Onde:* repositório · `.github/workflows/testar_modelo.yml`, `mlops/avaliar_fotos.py`.

**I3. E o MLflow?**
Registramos a v4.3 como "produção" e os treinos com suas métricas no MLflow, rodando no Colab.
*Onde:* `notebooks/AquaVita_MLOps_Colab.ipynb` e `AquaVita_Treino_MLflow_Colab.ipynb`.

**I4. Como monitoram o modelo em uso?**
Um log anônimo (sem foto e sem nome) com o resultado de cada análise. Dá para acompanhar, por exemplo, se os incertos estão subindo.
*Onde:* repositório · `monitor.py`, `mlops/relatorio_monitor.py`. **Atenção:** o notebook App_3 não tem o monitor ligado (ver item 3 da seção 0).

**I5. Como retreinam?**
Ajuste fino com fotos confirmadas por agrônomo, e a versão nova só entra se passar a regra de troca (D2).
*Onde:* `mlops/retreinar.py`.

**I6. Como trocam o modelo no app?**
Põe o novo `.keras` na pasta `modelo/` (o app usa o mais novo) ou marca `TROCAR_MODELO` no Colab.
*Onde:* `analise_folha.py` · `achar_modelo()`; Parte 11.

---

## J. Ética, privacidade e licenças

**J1. O app é explicável?**
Sim: mostra os quadrados que analisou, o mapa de calor, quem decidiu (rede ou Gemini), o que foi medido na mancha e de onde vem cada hipótese e cada resposta (fontes clicáveis).

**J2. Que dados pessoais vocês guardam?**
Quase nada. O nome serve só para a resposta. A posição é arredondada e não é salva. Os casos do relatório ficam só na memória (os 30 últimos) e somem quando o servidor reinicia. Nada vai para disco.
*Onde:* `app.py` · `CASOS`, `MAX_CASOS`, `limpar_nome()`.

**J3. A foto vai para o Google?**
Só se a chave do Gemini estiver ligada (para a checagem e a segunda opinião). Vai reduzida. Isso deveria estar escrito para o usuário (sugestão: aviso na tela).

**J4. Licença da rede: dá para vender?**
Hoje não. O Tipburn é CC BY-NC, então a rede v4.1 é só para uso acadêmico/não comercial. Para vender, teríamos que retreinar sem o Tipburn ou com fotos próprias.

**J5. E a base de doenças?**
As páginas da Embrapa e as outras fontes são de acesso livre, mas isso não é licença aberta. Escrevemos fichas com redação própria e citamos a fonte. Uso acadêmico.
*Onde:* `base_doencas/licencas.json`.

**J6. E a Open-Meteo?**
Dados CC BY 4.0 (citamos a fonte na tela). A API grátis é só para uso não comercial.

**J7. Bibliotecas?**
Flask, ReportLab e OpenCV permitem uso comercial. TensorFlow/Keras e google-genai: Apache 2.0. LangChain: MIT. Fontes Nunito e Fraunces: SIL OFL. cloudflared: Apache 2.0. Faltam na lista: `ddgs` (MIT) e Nominatim/OpenStreetMap (dados ODbL, pede atribuição e uso moderado).

**J8. A busca de especialistas pega telefones da internet. Isso é legal (LGPD)?** (pergunta difícil)
O código só usa contatos **publicados pelos próprios profissionais** em páginas de serviço, respeita o `robots.txt`, não guarda nada (só entra no PDF daquele caso), ignora redes sociais e avisa no PDF que o AquaVita não verifica nem recomenda os profissionais. Ponto fraco a admitir: telefone é dado pessoal, então numa versão real o ideal é usar uma lista oficial (Emater, CREA) ou pedir que os agrônomos se cadastrem.
*Onde:* seção 10.1 · `especialistas.py` · `_pode_abrir()`, `SITES_IGNORADOS`, `extrair_whatsapp()`.

**J9. Onde fica a chave do Gemini?**
Nos Segredos do Colab. Ela vai só para o processo do servidor, não é impressa nem salva. (Lembrete: um notebook antigo tinha a chave escrita; confirmem que ela foi trocada no Google.)
*Onde:* Parte 11 · `userdata.get("GEMINI_API_KEY")`.

---

## K. Negócio

**K1. Quem é o cliente?**
Pequeno e médio produtor de morango (vaso, semi-hidropônico, estufa, campo), que nem sempre tem agrônomo por perto.

**K2. Qual o valor?**
Triagem rápida pelo celular, alerta de clima (geada, oídio) e um relatório pronto para levar ao agrônomo, que economiza a visita quando é alarme falso e agiliza quando é doença.

**K3. O app substitui o agrônomo?**
Não, e diz isso em toda resposta. Ele faz a triagem e prepara o caso para o agrônomo.

**K4. Como ganharia dinheiro?**
Exemplos: assinatura para produtores, parceria com cooperativas e lojas de insumos, ou venda do relatório para assistência técnica. Antes disso, precisa trocar o Tipburn, pagar o plano comercial da Open-Meteo e validar com agrônomo.

**K5. Quanto custa rodar?**
A rede roda em CPU. O Gemini custa centavos por centenas de fotos. O maior custo seria servidor e o plano comercial do clima.

---

## L. Limitações (fale delas antes que perguntem)

1. **Não detecta praga** (furos, ácaro): a rede só aprendeu doenças. O Gemini pega furos, a rede não.
2. **Aceita qualquer folha verde** se o Gemini estiver desligado: a rede não sabe se é morango.
3. **Fotos de campo poucas**: quase tudo veio de datasets públicos; temos só 21 fotos reais do grupo.
4. **Hipóteses não são diagnóstico**: a base de doenças ainda não foi revisada por agrônomo (está escrito `revisao_agronomica: pendente`).
5. **Oídio fraco** ainda pode virar incerto.
6. **Licença**: só uso não comercial (Tipburn e Open-Meteo grátis).
7. **Teste interno otimista** (94,97%) porque tem imagens montadas; o teste real é menor.
8. **Relatório some** se o servidor reiniciar (fica só na memória, de propósito).

---

## M. Pegadinhas (perguntas difíceis)

**M1. "Vocês dizem 0 erradas, mas no teste de 177 fotos tiveram 3 erros."**
Certo. 0 erradas é nas 21 fotos reais do grupo. No teste separado de 177 tivemos 3 erros e 25 incertos. Por isso existe o incerto e o Gemini no incerto.

**M2. "Se o Gemini é bom, por que não usar só ele?"**
Testamos: só o Gemini teve 17 certas, 0 incertas e 4 alarmes falsos. A rede primeiro + Gemini no incerto teve 19 certas e só 2 alarmes falsos. E a rede funciona sem internet e sem custo.

**M3. "Folha ruim de 99% e o mapa de calor está no fundo. A rede está certa pelo motivo errado?"**
Pode acontecer, por isso medimos o "calor na folha" nos testes e usamos a máscara de folha: as medidas das hipóteses só contam o que está dentro da folha.

**M4. "Vocês escolheram os limiares (85%, 50%, 95 pontos) olhando as 21 fotos de teste? Isso não é ajustar no teste?"**
Resposta honesta: sim, parte dos limiares foi ajustada olhando essas fotos, então elas não são um teste totalmente "cego". Por isso também usamos o teste separado de 177 fotos e a regra de troca no GitHub. O próximo passo é juntar fotos novas que ninguém viu.

**M5. "O mapa de calor em 128 px mostra mesmo a mancha?"**
É grosseiro: em média ele cai sobre a mancha marcada, mas cobre só uma parte dela. Por isso ele serve para "onde olhar", e as medidas de cor e forma são feitas na foto do quadrado em resolução maior.

**M6. "Por que tem tanto código morto (`AquaVitaReAct`) e dois arquivos de clima?"**
O motor antigo do Agente 1 ficou no arquivo por histórico. O app usa o v1.5.1. Os dois `clima.py` têm papéis diferentes: um faz os alertas da tela e o outro é o serviço do Agente 1 (passado + previsão). Dá para limpar numa próxima versão.

**M7. "Qualquer pessoa com o link público usa a chave de vocês?"**
Sim, o link do cloudflared é aberto enquanto o Colab estiver ligado. É uma demonstração. Num produto, teria login e limite de uso por pessoa.

**M8. "A semelhança de 100% quer dizer que é aquela doença?"**
Não, é só a mais parecida da base. Ver F3 e F4.

**M9. "Por que 128 × 128?"**
Equilíbrio entre detalhe e velocidade numa rede pequena treinada no Colab. Para compensar, cortamos a foto em quadrados (cada quadrado é ampliado).

**M10. "O que acontece se mandarem um morango (fruto) ou uma flor?"**
O recorte tira morango (vermelho vivo) e flor (branco com miolo amarelo). Se não sobrar folha, a foto inteira vota; sem confiança, pede outra foto. Com a chave, o Gemini avisa que não é folha.

**M11. "A rede é treinada com Tipburn, que é alface? Ou morango?"**
O dataset Tipburn é de morango (queima das bordas por falta de cálcio), da Mendeley Data (Hariri e Avşar, 2022). Vale conferir a referência antes da banca.

**M12. "Como sabem que o agente não inventa fonte?"**
O Python bloqueia qualquer resposta com id de fonte que não foi recuperado na busca. O LLM nem escreve a URL: o Python monta.

---

## N. Roteiro de demonstração (se pedirem para mostrar)

1. Rodar Parte 11 e abrir o link.
2. Foto de folha saudável → cartão verde + botões para o Agente 1.
3. Foto com oídio → folha ruim, mapa de calor, 3 hipóteses, baixar PDF.
4. Foto borrada → pedido de outra foto.
5. Pergunta "Vai chover em Atibaia, SP?" → cartões de clima com Open-Meteo.
6. Pergunta "Quanto custa Bitcoin?" → fora do tema.
7. Abrir `/saude` para mostrar versão do modelo e o que está ligado.
