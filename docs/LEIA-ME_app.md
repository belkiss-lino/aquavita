# 🍓 AquaVita · app (fotos + hipóteses pelo mapa de calor + agente 1 de Cultivo v1.5.1)

## ⚠️ Limitação: o app só confere se é folha de morango com a chave do Gemini (27/11)

- A nossa rede (v4.1 + regra v4.3) **não sabe** se a folha é de morango. Ela foi treinada só com folha de morango, então qualquer folha verde (hortelã, urtiga, rosa...) passa como folha boa ou ruim.
- Quem confere é o Gemini (`segunda_opiniao.py`, opção `CHECAR_SE_E_FOLHA` / `--sem-checar-folha`). Ele só roda quando: (1) a chave `GEMINI_API_KEY` está configurada; (2) o recorte achou folha verde na foto; (3) a chamada deu certo. Se a chave não existe, a cota acabou ou o Gemini respondeu "incerto", a foto segue como se fosse morango.
- Desde 27/11 o cartão avisa quando a conferência não aconteceu: "Não conferi se a foto é de folha de morango...". O `/saude` mostra `checar_folha_ligado`.
- A premissa do projeto continua: o produtor manda foto de folha de morango.

## ⭐ 26/11 (fim da tarde): hipóteses pelo mapa de calor (`rag_heatmap.py`)

- O **agente de Diagnóstico antigo saiu** (rede de doenças, perguntas, PDF e votos da base de 2.135 folhas). Os arquivos dele estão em `versoes_antigas/antes_rag_heatmap/`.
- Entrou o `rag_heatmap.py` do Matheus, **sem mudanças**. Quando a v4.3 marca **folha ruim**, `analise_folha.analisar(..., com_evidencia=True)` devolve o quadrado que decidiu (em resolução cheia), o Grad-CAM da classe "ruim" nesse quadrado e a máscara de folha recortada. O app chama `rag_heatmap.analisar_folha_ruim`, que mede as lesões na área quente, escreve uma frase de sintomas e busca na base `base_doencas/` (só leitura, 21 resumos).
- O cartão mostra as **3 hipóteses** com a pontuação relativa (0 a 1, não é probabilidade), os sinais que batem, como confirmar, a fonte e o aviso. Se a área quente não mostra alteração clara, o cartão pede outra foto.
- Com chave do Gemini, a busca usa também o embedding da frase (semântica + palavras). Sem chave, só por palavras.
- A decisão boa/ruim **não mudou**: nas 21 fotos continua 15 certas, 6 incertas, 0 erradas.
- Para desligar: `python app.py --sem-hipoteses` (PC) ou `HIPOTESES_MAPA_CALOR = False` (Colab).
- ⚠️ **Licenças:** OpenCV é Apache 2.0. A base de doenças (Embrapa/Uzum, NC State, Embrapa 2006) não tem licença aberta: só uso acadêmico/não comercial.


## ⭐ Atualização 26/11 (noite): agente 1 v1.5.1 + Diagnóstico pausado

- **Agente 1 (Cultivo) v1.5.1** (`cultivo_v151.py`, tirado do Colab novo do agente 1): LangChain + Gemini (`gemini-3.5-flash-lite`), com as ferramentas `consultar_rag` (índices `geral` em `base_rag/` e `doencas` em `base_doencas/`) e `consultar_clima` (Open-Meteo, serviço em `aquavita/servicos/clima.py`, precisa de "Cidade, UF"). Usa o contrato JSON 1.0 do caderno. O app manda a pergunta, a cidade/UF informada e, se houver, o resultado da foto. A versão antiga do agente (`AquaVitaReAct`) continua no `cultivo_agente.py`, mas não é usada.
- O **mapa de calor da v4.3 no cartão da foto continua** ("Onde a rede viu o problema").
- **Folha saudável:** aparece "Ótima notícia! 🌱 Sua folha está saudável, sem sinais de doença. Continue assim!" e três botões: **Quer saber como estará o clima nos próximos dias?** e **Quer dicas para manter sua planta saudável?** (mandam a pergunta para o agente 1) e **Quer analisar outra folha?** (abre a escolha de foto de novo).
- Versão de antes desta mudança: `versoes_antigas/antes_cultivo_v151/`.
- Testado aqui: telas da folha saudável e doente, botões e o agente 1 montado até a chamada ao Gemini. A resposta de verdade do Gemini e o clima da Open-Meteo não deu para testar aqui (sem chave válida e Open-Meteo bloqueado neste ambiente).
- ⚠️ **Licenças novas:** `langchain` e `langchain-google-genai` são MIT (acadêmico e comercial). API grátis da Open-Meteo: só **uso não comercial** (dados CC BY 4.0). A rede v4.1 segue só não comercial (Tipburn CC BY-NC).

> As seções abaixo sobre o agente de Diagnóstico são históricas: ele saiu do app em 26/11.

Tela do estilo B (orgânico) ligada à rede neural de verdade. Você manda a foto de uma folha de morango e o app responde **folha saudável**, **folha com sinal de doença** ou **não tenho certeza** (nesse caso ele pede outra foto e dá dicas de como tirar). Você também pode **escrever uma dúvida**: quem responde é o **agente de Cultivo** (Gemini + RAG), com as fontes das publicações ao lado.

A página fica do tamanho da tela e só o chat rola.

Rede: `folha_boa_ruim_v4.1.keras` · recorte e regra **v4.2** (18/11): 2 quadrados com doença ≥ 85% = folha ruim (1 se a foto só tem 1 ou 2 quadrados); só 1 quadrado doente = incerto (pede foto de perto); nenhum quadrado acima de 50% = folha boa; senão, incerto. Novo na v4.2: quadrado **borrado ou escuro demais não vota**; se metade da folha estiver borrada, o app pede outra foto em foco; com até 3 quadrados (folha pequena na foto), a **foto inteira também vota**, para a borda queimada não ficar de fora. A versão anterior está em `versoes_antigas/v4_1/`. Novo na v4.3: **oídio fraco** (muitos pontinhos brancos redondos na folha, 95 ou mais por 10 mil pixels de folha, com a rede já desconfiada) = folha ruim; a versão v4.2 está em `versoes_antigas/v4_2/`. Não precisa de GPU.

## Agente de Diagnóstico: qual doença é (25/11)

Quando a v4.3 marca **folha com sinal de doença**, o mesmo cartão da foto ganha a parte **🩺 Qual doença pode ser**. O app **reaproveita a resposta da v4.3** que acabou de calcular (inclusive os quadrados onde ela viu doença) e não roda a v4.3 de novo. Depois:

1. **Rede de doenças v1** (`modelo/rede_doencas_v1_pesos16.npz`, do caderno `AquaVita_Doencas_Folha_v1`): olha a foto inteira e os quadrados doentes e dá a chance de **oídio, mancha de Mycosphaerella, mancha angular e queima das folhas (Diplocarpon)**. Com 60% ou mais, o palpite é dela.
2. **Gemini só quando precisa:** se a rede ficar abaixo de 60%, ou se as respostas apontarem uma das 5 doenças que ela não conhece (antracnose, mofo-cinzento, Dendrofoma, Gnomonia, Pestalotiopsis). Sem chave, decide pela rede + sintomas + clima.
3. **Clima dos 7 dias anteriores** (Open-Meteo) na região informada: chuva, umidade, horas de folha molhada, calor, frio, e quais doenças esse clima favorece. Sem região, o cartão avisa para informar a cidade ou o CEP.
4. **Perguntas** de sintomas (sim / não / não sei) e, opcional, há quanto tempo, quantas plantas, tipo de cultivo e produtos aplicados.
5. Botão **"Ver a doença provável e gerar o relatório"**: mostra a doença mais provável, causas, cuidados iniciais e o que o agrônomo deve conferir, com as publicações da base, e o link **📄 Baixar relatório PDF** para mandar ao especialista.

- Rotas: `POST /diagnostico/concluir` e `GET /diagnostico/relatorio/<id>`. Os casos ficam só na memória (os 30 últimos) e a foto numa pasta temporária; fechar o app apaga tudo.
- Testado nas fotos do Matheus: `oidio.jpg` sai **oídio 91%** pela rede; `morangodoente2` fica abaixo de 60% e vai para o Gemini. O Gemini de verdade ainda não foi testado aqui (sem chave), só com uma resposta de teste.
- Para desligar: `python app.py --sem-diagnostico` (PC) ou `AGENTE_DIAGNOSTICO = False` (Colab). `/saude` mostra se está ligado.
- Versão anterior (sem o agente de Diagnóstico): `versoes_antigas/antes_diagnostico/`.
- ⚠️ **Licenças:** a rede de doenças usa fotos iNaturalist CC BY-NC, então só **uso não comercial**. A API grátis da Open-Meteo também é só **não comercial** (dados CC BY 4.0, citar Open-Meteo.com). ReportLab (PDF) é BSD e Matplotlib (gráfico do clima no PDF) é licença PSF/BSD: acadêmico e comercial permitidos.

## Agente 2 (Diagnóstico): hipóteses só pelo mapa de calor (26/11)

A pedido do Matheus, a **rede de doenças saiu** do agente de Diagnóstico. Agora as hipóteses vêm **só do mapa de calor**:

- O cartão **🩺 Qual doença pode ser** abre com **🔥 Hipóteses pelo mapa de calor (top 3)**: o voto das 15 folhas mais parecidas na base (`base_mapa_calor/`, 2.135 folhas doentes com rótulo), cada uma com sinais, **o que conferir** e a fonte da base de doenças em texto. É um **norte para o agrônomo**, não um laudo.
- O **Gemini** olha a foto só quando o mapa fica em dúvida (1º lugar abaixo de 50%) ou quando os sintomas apontam uma doença que o mapa não conhece. O resto continua igual: clima 7 dias, perguntas, base de publicações, conclusão e PDF (com a tabela do top 3).
- O mapa só conhece 4 doenças (oídio, mancha de Mycosphaerella, mancha angular, queima das folhas), então o top 3 é sempre entre elas.
- O código da rede ficou em `diagnostico_agente.py` com `USAR_REDE_DOENCAS = False`. A versão com a rede (e o arquivo `rede_doencas_v1_pesos16.npz`) está em `versoes_antigas/top3_com_rede/`. A versão de antes do mapa está em `versoes_antigas/antes_mapa_calor/`.

## Mapa de calor + base de doenças em texto (26/11)

No cartão **🩺 Qual doença pode ser** entram mais duas pistas, ao lado da rede de doenças (`mapa_doencas.py`):

1. **🔥 Mapa de calor:** o app mede a área quente do mapa de calor da v4.3 (% da folha, borda ou centro, número de manchas, cor da foto ali) e procura as **15 folhas mais parecidas** em `base_mapa_calor/` (2.135 folhas doentes com a doença conhecida: Strawberry Disease, PlantVillage, SmartBerry, iNaturalist). O voto delas aparece em barras e entra na pontuação com peso menor que a rede (100% = +2 pontos; a rede vale +5).
2. **📚 Base de doenças:** a doença provável (rede confiável, senão mapa com 50% ou mais, senão as 2 mais votadas) busca a ficha dela em `base_doencas/` (21 resumos de sintomas: Embrapa/Uzum, NC State, Embrapa 2006): sinais, **o que conferir**, limites e a fonte. Mostra também **3 problemas parecidos para o agrônomo descartar**, achados pelos vetores gemini-embedding-001 que já vêm salvos (não chama a API, funciona sem chave). Depois das respostas, a ficha é refeita para a doença da conclusão e vai para o Gemini como mais um trecho citável.
3. O **relatório PDF** ganhou as seções "Mapa de calor" e "Base de doenças: o que conferir".

- Os dois índices **não se misturam** (o mapa fala em pixels, a base de doenças fala em sintomas).
- O mapa mostra **onde a rede olhou, não o que ela viu**. Nas fotos de teste, rede e mapa muitas vezes discordam: é pista para o agrônomo.
- Se faltar `base_mapa_calor/` ou `base_doencas/`, o diagnóstico continua funcionando sem essa parte (aparece um aviso).
- Bases completas e cadernos: `aquavita/base_mapa_calor/`, `aquavita/base_doencas_texto/`, `AquaVita_Base_Mapa_Calor.ipynb`, `AquaVita_Mapa_Calor_Duas_Etapas.ipynb`.
- Versão anterior (sem isto): `versoes_antigas/antes_mapa_calor/`.
- ⚠️ **Licenças:** base do mapa = Strawberry Disease e SmartBerry (CC BY 4.0), PlantVillage (CC0), iNaturalist (parte CC BY-NC). Base de doenças = **nenhuma licença aberta** (Uzum e NC State não informam licença; Embrapa 2006 "todos os direitos reservados"): são resumos com redação própria, com a fonte citada. Por isso esta parte é só para **uso acadêmico / não comercial**.

## Regra das fotos: rede v4.3 + segunda opinião do Gemini (23/11)

A **rede v4.3** (nossa, feita do zero) decide primeiro. **Só quando ela fica em dúvida** ("não tenho certeza"), a foto vai para o **Gemini** (`segunda_opiniao.py`), que responde doente, saudável ou incerto. Se o Gemini decidir, o cartão mostra o selo **🤖 segunda opinião: Gemini** e o motivo. Se ele também ficar em dúvida, ou der erro (sem internet, limite 429, chave recusada), o app continua pedindo outra foto, como antes.

- Teste nas 21 fotos do zip: v4.3 sozinha 15 certas / 6 incertas / 0 erradas; **v4.3 + Gemini 18 / 0 / 3** (os 3 erros são alarmes falsos em folhas saudáveis: morango6, 7 e 9; nenhuma doença passou).
- Usa a mesma chave do chat (`chave_gemini.txt` ou `GEMINI_API_KEY`). Sem chave, fica desligado e as fotos funcionam como na v4.3.
- A foto vai reduzida (até 1024 px) e só nos casos de dúvida. **Privacidade:** nesses casos a foto sai do computador e vai para o Google; no plano gratuito o Google pode usar o que é enviado para melhorar os produtos.
- Para desligar: `python app.py --sem-segunda-opiniao` (PC) ou `SEGUNDA_OPINIAO_GEMINI = False` (Colab). `/saude` mostra se está ligada.
- Versão anterior (só v4.3): `versoes_antigas/v4_3_sem_gemini/`.

## Checar se é folha de morango (23/11)

Com a checagem ligada (padrão, quando há chave), o Gemini olha **toda foto** numa chamada só: diz se é folha de morango e, se for, se está doente. Se não for folha de morango (carro, pessoa, outra planta), o app responde "Isso não parece folha de morango" e pede outra foto. Se for, quem decide continua sendo a rede v4.3; o Gemini só decide quando a rede fica em dúvida. Custo estimado: menos de US$ 0,001 por foto no Flash-Lite. Para desligar: `python app.py --sem-checar-folha` (PC) ou `CHECAR_SE_E_FOLHA = False` (Colab). Fotos sem nada verde já são barradas pelo recorte por cor, sem chamar o Gemini.

## Mapa de calor no cartão da foto (23/11)

O cartão da foto mostra **"🔍 Onde a rede viu o problema"** (aberto quando a folha sai doente, fechado nos outros casos): a foto inteira com o mapa de calor (Grad-CAM) pintado no pedaço que decidiu, e esse pedaço ampliado. Vermelho e amarelo = onde a rede prestou mais atenção. Ele mostra onde a rede olhou, não o contorno exato da doença. Para deixar a resposta mais leve: `python app.py --sem-mapa`.

## Rodar no PC (2 passos)

1. Tenha o **Python 3.12** instalado (python.org, marque *Add python.exe to PATH*). Funciona do 3.10 ao 3.13.
2. Dê dois cliques em **`iniciar_windows.bat`** (no Mac/Linux: `bash iniciar_mac_linux.sh`).

Na primeira vez ele instala tudo sozinho (leva alguns minutos). Depois o navegador abre em **http://localhost:8000**. Para fechar, feche a janela preta.

**Para o chat de texto e a segunda opinião das fotos funcionarem** (Gemini), crie nesta pasta um arquivo chamado **`chave_gemini.txt`** com a sua chave do Gemini dentro (só a chave, nada mais) e abra o app de novo. Outra forma: a variável de ambiente `GEMINI_API_KEY`. Sem chave, as fotos funcionam e o chat avisa que falta a chave. ⚠️ Não mande a pasta para ninguém com o `chave_gemini.txt` dentro.

## Rodar no Colab (1 passo)

Abra `AquaVita_App_Fotos_Colab.ipynb` no Colab e clique em ▶. Ele mostra um **link público** (abre no celular e para o grupo) e um link só seu. Para o chat de texto, coloque a chave nos **Segredos** do Colab (🔑) com o nome `GEMINI_API_KEY`; se não houver, ele pergunta.

## Trocar o modelo (ex.: v5)

- **PC:** coloque o novo `.keras` na pasta `modelo/` (não apague o `rede_doencas_v1_pesos16.npz`) (o app usa o arquivo mais novo de lá) e abra o app de novo.
- **Colab:** marque `TROCAR_MODELO` e envie o arquivo quando ele pedir.

Se a nova rede tiver outros limites ou outra regra, mude as constantes no começo de `decidir()` em `analise_folha.py`.

## Arquivos

| Arquivo | O que é |
|---|---|
| `app.py` | servidor (Flask): `/analisar` (foto), `/diagnostico/...` (doença + relatório), `/perguntar` (texto, agente de Cultivo), `/saude` |
| `diagnostico_agente.py` | agente de Diagnóstico: rede de doenças v1, clima 7 dias, perguntas, conclusão e relatório PDF |
| `mapa_doencas.py` + `mapa_calor_base.py` | mapa de calor → folhas parecidas (`base_mapa_calor/`) e fichas da base de doenças em texto (`base_doencas/`) |
| `cultivo_agente.py` | agente de Cultivo: o mesmo motor RAG + ReAct do caderno AquaVita_Cultivo_1.0, ligado ao app |
| `base_rag/` | base de conhecimento do agente (73 trechos de 5 publicações, vetores gemini-embedding-001) |
| `analise_folha.py` | recorte da folha, rede, regra v4.3 e mapa de calor (igual ao caderno `AquaVita_Testar_Fotos_Colab_v4_3`) |
| `web/index.html` | a tela |
| `modelo/` | a rede v4.1 (`.keras`). A rede de doenças v1 saiu em 26/11 (está em `versoes_antigas/top3_com_rede/modelo/`) |

## Agente de Cultivo

Quando a pessoa escreve, o app chama `responder_pergunta()` em `app.py`, que usa `AquaVitaReAct.responder()` (mesmo motor do caderno do agente: triagem da pergunta, até 2 buscas na base, resposta só com citação válida). As citações `[FONTE: id]` viram selinhos numerados; clicando, a fonte aparece no caderno ao lado (no celular, numa janela). Se faltar chave, o Gemini estiver no limite (erro 429) ou recusar a chave, o chat avisa em português. As dicas que aparecem depois da foto ainda são dicas gerais fixas (`montar_mensagem()`).

## Licenças

- Flask (BSD-3), TensorFlow e Keras (Apache 2.0), Pillow (MIT-CMU), SciPy, NumPy e h5py (BSD): uso acadêmico e comercial permitido.
- Fontes Nunito e Fraunces (SIL Open Font License): uso acadêmico e comercial permitido.
- Só no Colab, para o link público: **cloudflared** (Apache 2.0, uso acadêmico e comercial permitido). O serviço de link rápido da Cloudflare (*trycloudflare*) é gratuito e sem conta, mas é feito para testes, sem garantia de funcionar sempre.
- **Agente de Cultivo:** biblioteca `google-genai` (Apache 2.0). A API do Gemini segue os termos do Google; no plano gratuito há limite de uso e o Google pode usar os textos enviados para melhorar os produtos. A base usa as mesmas 5 publicações públicas do caderno do agente (Embrapa, Emater-DF, Incaper/Epagri, Epagri), citadas com link.
- **A rede v4.1** foi treinada com PlantVillage (CC0), PlantDoc, Strawberry Disease e SmartBerry (CC BY 4.0) e Tipburn (CC BY-NC 3.0). Por causa do Tipburn, o modelo é só para **uso acadêmico/não comercial**.

## Nome e clima da região (18/11)

Ao abrir, o app pergunta o **nome** do cliente e depois a **região**: botão "Usar minha localização" (o navegador pede permissão), ou o **CEP**, ou o nome da **cidade**. Dá para pular as duas perguntas.
Com a região, o app mostra um cartão com o tempo de hoje e dos próximos 2 dias, mais alertas simples para o morango: geada, chuva (fungos), clima bom para o oídio e calor forte. Esses alertas também aparecem na resposta da foto e vão como contexto para o agente de Cultivo. O nome é usado nas respostas.

- **Privacidade:** a posição é arredondada para uns 10 km (nível de cidade). Nome e região ficam só na aba do navegador, e o servidor não salva nem registra nenhum dos dois.
- A localização do navegador só funciona em `localhost` ou em link `https` (os links do Colab são).
- Código: `clima.py` e a rota `POST /clima`.

**Licenças e termos:**
- **Open-Meteo** (tempo e cidade → coordenadas): os dados são **CC BY 4.0**, por isso a fonte "Open-Meteo.com" aparece na tela. A API grátis, sem chave, é só para **uso não comercial**; o uso comercial exige um plano pago.
- **ViaCEP** (CEP → cidade): grátis e sem chave. Não publica uma licença formal, só pede uso sem consultas em massa. Para uso comercial, vale confirmar com o serviço ou trocar pela BrasilAPI.

