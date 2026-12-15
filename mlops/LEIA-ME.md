# AquaVita · MLOps (partes 2 a 5): passo a passo

Tudo aqui se faz **pelo site do GitHub** e pelo **Google Colab**. Não precisa instalar nada no computador nem usar Git.

| Parte | Onde roda | O que faz |
|---|---|---|
| 2. Registrar experimentos | Colab + MLflow (no seu Drive) | Guarda cada modelo: parâmetros, curvas, matriz de confusão, acertos nas 21 fotos e o `.keras` |
| 3. Teste automático | GitHub Actions | A cada envio que mexe no modelo, testa nas 21 fotos e **fica vermelho se uma doença passar como folha boa** |
| 4. Monitorar | App + Colab | O app grava uma linha anônima por foto; o Colab avisa se as fotos mudaram (*data drift*) |
| 5. Retreinar | Colab + MLflow | Ajuste fino com fotos incertas confirmadas; só aprova se ganhar da v4.3 |

---

## Antes de tudo: o que vai para o GitHub

Da pasta `para_o_github/` (mesma estrutura do repositório):

```
.github/workflows/testar_modelo.yml   <- o teste automático (parte 3)
.gitignore                             <- o seu, com 8 linhas novas no fim
mlops/                                 <- scripts, rótulos, referência da v4.3 e as fotos CRIPTOGRAFADAS
app.py                                 <- app com 2 linhas novas (monitor), na RAIZ do repositório
monitor.py                             <- o log anônimo (parte 4), na raiz
analise_folha.py                       <- o mesmo do app (v4.3), na raiz
modelo/folha_boa_ruim_v4.1.keras       <- a rede do app (o teste precisa dela)
```

**Não sobe:** o arquivo `SENHA_FOTOS_TESTE_nao_subir_no_github.txt` (fica só no projeto) e as fotos abertas.

---

## Parte 3: teste automático (faça primeiro)

### Passo 1. Criar o Segredo com a senha das fotos
As 21 fotos vão para o GitHub **criptografadas** (`mlops/fotos_teste.zip.enc`). Sem a senha, ninguém abre, mesmo se o repositório ficar público.

1. Abra `SENHA_FOTOS_TESTE_nao_subir_no_github.txt` e copie o texto.
2. No GitHub: repositório **aquavita** > **Settings** > **Secrets and variables** > **Actions** > **New repository secret**.
3. *Name*: `FOTOS_TESTE_SENHA` · *Secret*: cole a senha > **Add secret**.

### Passo 2. Enviar a pasta `mlops/`
1. Na página do repositório: **Add file** > **Upload files**.
2. Arraste a pasta `mlops` inteira (de dentro de `para_o_github`).
3. Em *Commit changes* escreva `MLOps: testes e scripts` > **Commit changes**.

### Passo 3. Criar o teste automático
Pastas que começam com ponto (`.github`) às vezes não sobem arrastando. Então crie o arquivo à mão:
1. **Add file** > **Create new file**.
2. No nome, digite exatamente: `.github/workflows/testar_modelo.yml` (as barras criam as pastas sozinhas).
3. Abra o `testar_modelo.yml` no Bloco de Notas, copie tudo e cole no GitHub > **Commit changes**.

### Passo 4. Ver o teste rodar
1. Aba **Actions** > *Testar modelo nas fotos*. Ele começa sozinho depois do passo 3 (uns 3 a 5 minutos).
2. ✅ verde = nenhuma doença passou como boa. ❌ vermelho = alguma passou (ou falta o Segredo).
3. Clique no teste para ver a tabela foto a foto. O resultado (sem as fotos) fica para baixar em *Artifacts*.
4. Para rodar quando quiser: **Actions** > *Testar modelo nas fotos* > **Run workflow**.

Resultado esperado com a v4.3: **15 certas · 6 incertas · 0 erradas** (rodei aqui antes de mandar).

**Regra:** deixe **só o modelo do app** na pasta `modelo/`. O teste testa todos os `.keras` de lá. Modelos antigos vão para
**Releases** (você já faz isso nas tags).

> Incerto não conta como erro: o app pede outra foto ou chama o Gemini. Alarme falso (boa saindo ruim) só avisa;
> o que reprova é **doença passando como boa**. O morango7 (furos de praga) conta como ruim.

---

## Parte 2: registrar experimentos no MLflow

Dois notebooks na pasta `notebooks/` (suba os dois em `notebooks/colab/` do repositório, se quiser, e abra no Colab):

### `AquaVita_MLOps_Colab.ipynb` (central)
1. Abra no Colab > **Ambiente de execução** > **Executar tudo**. CPU basta.
2. Na primeira vez ele pede para **conectar o Google Drive** (aceite) e o **`fotomorangos.zip`** (as 21 fotos). Depois fica no seu Drive em `MyDrive/AquaVita_mlops/`.
3. **Seção 1** registra a v4.3 como `producao` e mostra a tabela de todos os treinos.
4. A célula **Abrir o painel do MLflow** mostra um link. No painel: *Experiments* > *AquaVita folha boa ou ruim* > marque 2 treinos > **Compare**.

### `AquaVita_Treino_MLflow_Colab.ipynb` (treino completo)
É o mesmo treino da v4.3, com a **seção 12** nova, que registra no MLflow: hiperparâmetros, curvas época a época,
acurácia, recall da folha_ruim, matriz de confusão, teste nas 21 fotos e o `.keras`.
**Mude `VERSAO_MODELO` a cada treino** (ex.: `v4.6`). Precisa de GPU (T4), como antes.

O MLflow guarda tudo no seu Drive: `mlflow.db` (parâmetros e métricas) e `mlflow_artefatos/` (arquivos).
Para o grupo ver, compartilhe a pasta `AquaVita_mlops` do Drive.

---

## Parte 4: monitorar o app

1. No GitHub, arraste `app.py` e `monitor.py` para a raiz (**Add file** > **Upload files**). O `app.py` antigo é substituído.
2. Abra o `.gitignore` no GitHub, clique no lápis e cole no fim as linhas novas (estão no fim do `.gitignore` desta pasta). Assim o log nunca sobe.
3. Com o app rodando, cada foto vira uma linha em `logs/monitor_aquavita.csv`.
   **Vai:** dia (sem hora), versão do modelo, o que a rede e o app responderam, confiança, nº de quadrados, foto borrada, brilho, quanto é verde.
   **Não vai:** a foto, o nome do arquivo, o nome da pessoa, o local, o IP ou o horário.
4. De tempos em tempos (ex.: toda semana), rode a **seção 2** do `AquaVita_MLOps_Colab.ipynb` e envie o CSV.
   Ele avisa se a taxa de "incerto" subir 15 pontos acima do teste (29%), se a confiança cair 0,10, se as fotos ficarem mais escuras etc.
5. Para desligar o monitor: variável `AQUAVITA_MONITOR=0`.

---

## Parte 5: retreinar com fotos confirmadas

1. Junte fotos que o app marcou **incerto** ou errou. Opcional: com `AQUAVITA_GUARDAR_INCERTAS=1` o app guarda as incertas em
   `logs/fotos_incertas/` (sem EXIF, nome aleatório). **Desligado por padrão.** Ligue só em testes do grupo ou com o consentimento de quem manda a foto (LGPD).
2. Confirme cada foto com o agrônomo e separe no Drive:
   `MyDrive/AquaVita_mlops/fotos_confirmadas/folha_boa/` e `.../folha_ruim/` (praga conta como ruim).
3. Rode a **seção 3** do `AquaVita_MLOps_Colab.ipynb`. Ele faz o ajuste fino da v4.1, testa nas 21 fotos e registra no MLflow.
4. **Regra de troca:** só aprova se nenhuma doença passar como boa, acertar pelo menos o mesmo que a v4.3, não errar mais
   **e** ganhar em alguma coisa (mais certas ou menos incertas). Empate = fica a v4.3.
5. Se aprovar, ele baixa o `folha_boa_ruim_v4.6.keras`. No GitHub: apague o `.keras` antigo de `modelo/` (ele fica na Release),
   suba o novo e veja o teste da parte 3 ficar verde. Depois crie a tag/Release nova.

As 21 fotos de teste **nunca** entram no treino: o código compara o conteúdo e tira as repetidas.
Com poucas fotos (menos de ~30 por classe) o normal é empatar. Para treino grande, use o notebook de treino com MLflow e
ponha as fotos confirmadas em `fotos_grupo/treinar/`.

---

## Licenças

| O quê | Licença | Uso acadêmico | Uso comercial |
|---|---|---|---|
| MLflow | Apache 2.0 | sim | sim |
| GitHub Actions (checkout, setup-python, upload-artifact) | MIT | sim | sim |
| TensorFlow / Keras | Apache 2.0 | sim | sim |
| Pillow (HPND), SciPy, pandas (BSD), Matplotlib (licença PSF) | livres | sim | sim |
| OpenSSL (criptografia das fotos) | Apache 2.0 | sim | sim |
| Rede v4.1 / v4.3 (`.keras`) | herda o **Tipburn CC BY-NC 3.0** | sim | **não** |
| As 21 fotos de teste | suas / origem a conferir | sim | depende |

- **Custo do GitHub Actions:** repositório privado no plano grátis tem 2.000 minutos por mês; cada teste gasta uns 4. Repositório público não tem limite.
- **Colab e Drive:** plano grátis do Google basta.
- **Se o repositório ficar público:** as fotos seguem protegidas (só abrem com o Segredo), o log não sobe e não há chaves de API.
  O `.keras` fica público, o que a CC BY-NC permite para uso não comercial, desde que o README cite os datasets (Tipburn, PlantVillage, PlantDoc, Strawberry Disease, SmartBerry).
  Algumas das 21 fotos parecem baixadas da internet (`.webp`, `.avif`): se forem de terceiros, o ideal é trocá-las por fotos do grupo antes de abrir o repositório.
- Nenhuma chave de API em nenhum arquivo. O Gemini não é usado no MLOps.
