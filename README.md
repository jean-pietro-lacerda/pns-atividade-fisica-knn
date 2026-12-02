# Predição de Atividade Física no Lazer — PNS 2019

Projeto de Ciência de Dados que investiga a associação entre características socioeconômicas e demográficas e a prática suficiente de atividade física no lazer, utilizando microdados da **Pesquisa Nacional de Saúde (PNS 2019)**, realizada pelo IBGE.

O projeto é desenvolvido no contexto da disciplina **CIN0208 — Ciência de Dados**, do Centro de Informática (CIn) da Universidade Federal de Pernambuco (UFPE).

## 1. Objetivo

Investigar como fatores como renda, escolaridade, idade, sexo, localização e situação de trabalho estão associados à prática suficiente de atividade física no lazer.

O trabalho desenvolveu um modelo de **classificação binária utilizando K-Nearest Neighbors (kNN)** e avaliou o impacto de diferentes técnicas de pré-processamento em seu desempenho.

A análise busca identificar padrões associados às desigualdades sociais, sem estabelecer relações causais.

## 2. Base de Dados

**Fonte:** Instituto Brasileiro de Geografia e Estatística (IBGE)  
**Pesquisa:** Pesquisa Nacional de Saúde — 2019  
**Formato original:** Arquivo TXT de largura fixa  
**Registros inicialmente extraídos:** 293.726  
**Registros após tratamento:** 88.456  
**Variáveis selecionadas:** 10 características preditoras e 1 variável-alvo

Foram considerados entrevistados com idade igual ou superior a 18 anos e informações suficientes para a construção da variável-alvo.

### Variáveis utilizadas

| Variável | Código PNS | Descrição |
|---|---|---|
| Idade | `C008` | Idade do entrevistado |
| Sexo | `C006` | Sexo registrado na pesquisa |
| Escolaridade | `VDD004A` | Maior nível de instrução alcançado |
| Renda per capita | `VDF003` | Rendimento domiciliar por pessoa |
| UF | `V0001` | Unidade da Federação |
| Situação de trabalho | `VDE001` e `VDE002` | Condição na força de trabalho e ocupação |
| Área de residência | `V0026` | Urbana ou rural |
| Raça/cor | `C009` | Cor ou raça autodeclarada |
| Estado civil | `C011` | Estado civil |
| Número de moradores | `V0022` | Quantidade de moradores do domicílio |

## 3. Construção da Variável-Alvo

A variável `ativo_lazer` representa a classificação da prática suficiente de atividade física no lazer.

| Valor | Classificação |
|---|---|
| `0` | Insuficientemente ativo |
| `1` | Suficientemente ativo |

Sua construção utiliza cinco informações do questionário:

| Código | Informação |
|---|---|
| `P034` | Prática de exercícios nos últimos três meses |
| `P035` | Frequência semanal |
| `P03701` | Horas por sessão |
| `P03702` | Minutos adicionais por sessão |
| `P036` | Modalidade de exercício praticada |

### Critérios adotados

O tempo semanal de exercício é calculado por:

**Minutos semanais = dias por semana × (60 × horas + minutos)**

A classificação considera:

- **Atividades moderadas:** pelo menos 150 minutos semanais.
- **Atividades vigorosas:** pelo menos 75 minutos semanais.
- **Ausência de prática ou frequência inferior a uma vez por semana:** classificação insuficientemente ativa.
- **Prática abaixo do limite correspondente:** classificação insuficientemente ativa.

As modalidades são classificadas conforme a regra operacional definida no projeto.

### Distribuição da variável-alvo

| Classificação | Registros | Percentual |
|---|---:|---:|
| Insuficientemente ativo (`0`) | 63.391 | 71,66% |
| Suficientemente ativo (`1`) | 25.065 | 28,34% |
| **Total** | **88.456** | **100%** |

A distribuição evidencia um desbalanceamento entre as classes, considerado nos experimentos de classificação.

## 4. Preparação e Tratamento dos Dados

O processamento dos microdados envolveu a extração das variáveis, interpretação dos códigos do dicionário, tratamento de informações ausentes e investigação de valores extremos.

### Valores ausentes

As perguntas sobre atividade física possuem dependências entre si. Por exemplo, entrevistados que declararam não praticar exercícios não precisavam responder às perguntas sobre duração e frequência.

Essas ausências foram identificadas como estruturais e tratadas de acordo com o funcionamento do questionário.

Também foram realizados os seguintes tratamentos:

- Reconstrução da situação de trabalho a partir de `VDE001` e `VDE002`.
- Remoção de 22 registros com renda per capita ausente.
- Remoção de 10 registros com raça/cor sem categoria válida.
- Restrição da análise a pessoas com 18 anos ou mais.

### Identificação de outliers

Foi utilizado o **Intervalo Interquartil (IQR)** para investigar valores estatisticamente atípicos.

Na análise da duração dos exercícios, foram removidos 48 registros com mais de seis horas diárias de atividade física, conforme critério de plausibilidade adotado pelo grupo.

Valores extremos de idade, renda e número de moradores foram preservados quando considerados plausíveis, evitando excluir informações potencialmente relevantes para a investigação das desigualdades sociais.

## 5. Análise Exploratória de Dados (EDA)

A EDA foi realizada para compreender a estrutura da base, identificar padrões e investigar as associações entre as características socioeconômicas e a variável-alvo.

### Técnicas aplicadas

| Técnica | Finalidade |
|---|---|
| Estatística descritiva | Resumir os valores e as distribuições |
| Análise univariada | Investigar cada característica individualmente |
| Análise bivariada | Comparar as características com a variável-alvo |
| Análise multivariada | Investigar idade, renda e atividade física simultaneamente |
| IQR | Identificar possíveis outliers |
| Histogramas | Visualizar distribuições numéricas |
| Gráficos de barras | Comparar percentuais entre grupos |
| Mapas de calor | Identificar padrões em cruzamentos de variáveis |
| Correlação de Spearman | Medir associações entre características numéricas |
| V de Cramér | Medir associações entre características categóricas |

## 6. Principais Resultados

### Escolaridade

A proporção de entrevistados classificados como suficientemente ativos aumentou conforme o nível de escolaridade.

| Escolaridade | Suficientemente ativos |
|---|---:|
| Sem instrução | 10,20% |
| Ensino médio completo | 33,97% |
| Ensino superior completo | 49,39% |

### Renda per capita

A análise identificou uma associação positiva entre renda e prática suficiente de atividade física no lazer.

| Grupo de renda | Suficientemente ativos |
|---|---:|
| Menor quartil | 21,28% |
| Maior quartil | 40,85% |

### Idade

A proporção de suficientemente ativos diminuiu progressivamente entre as faixas etárias.

| Faixa etária | Suficientemente ativos |
|---|---:|
| 18 a 29 anos | 39,40% |
| 30 a 44 anos | 32,57% |
| 45 a 59 anos | 25,58% |
| 60 a 74 anos | 21,24% |
| 75 anos ou mais | 11,71% |

### Área de residência

| Área | Suficientemente ativos |
|---|---:|
| Urbana | 31,63% |
| Rural | 17,27% |

### Análise multivariada

O cruzamento entre idade, renda e atividade física mostrou que, em todas as faixas etárias analisadas, os entrevistados dos grupos de maior renda apresentaram proporções superiores de prática suficiente.

Esse resultado indica que a associação com a renda permanece visível mesmo quando a amostra é dividida por faixa etária.

### Correlações e redundâncias

A correlação de Spearman identificou associações fracas a moderadas entre idade, renda e número de moradores.

Para as variáveis categóricas, foi utilizado o V de Cramér com correção de viés.

A maior associação encontrada ocorreu entre **escolaridade e área de residência**, com V de Cramér de aproximadamente **0,316**.

Não foram identificadas associações suficientemente fortes para justificar a remoção de características por redundância durante a EDA.

## 7. Estrutura do Projeto

| Caminho | Finalidade |
|---|---|
| `notebooks/01_extracao.ipynb` | Extração, limpeza e construção da base analítica |
| `notebooks/02_eda.ipynb` | Análise exploratória dos dados |
| `notebooks/03_preprocessamento.ipynb` | Preparação experimental |
| `src/preprocessamento.py` | Pipelines, transformações, grade candidata e validação cruzada |
| `src/treinamento.py` | Treinamento do kNN |
| `src/avaliacao.py` | Avaliação de desempenho |
| `*_pedro.py` | Scripts de treinamento e diagnósticos complementares |
| `tests/` | Verificações funcionais |
| `outputs/diagnostico_pedro/` | Resultados experimentais registrados, inclusive métricas por fold |
| `docs/guia_preprocessamento.md` | Documentação das opções do pipeline |
| `docs/pns_grade_150/` | Auditoria, rankings, gráficos e scripts de conferência |
| `requirements.txt` | Dependências e versões do ambiente |
| `data/raw/` | Diretório local dos microdados originais |
| `data/interim/` | Diretório local das bases analíticas e intermediárias |
| `data/processed/` | Diretório local dos dados processados |

## 8. Ambiente e instruções de execução

O ambiente registrado nos experimentos utiliza Python 3.12.13, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.4, SciPy 1.18.1, imbalanced-learn 0.14.2, Matplotlib 3.11.2 e PyArrow 26.0.0. As dependências estão em `requirements.txt`.

### 8.1. Instalação (Windows / PowerShell)

```powershell
git clone https://github.com/jean-pietro-lacerda/pns-atividade-fisica-knn.git
cd pns-atividade-fisica-knn
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path data/raw,data/interim,data/processed
```

### 8.2. Preparação e obtenção dos dados

As duas bases tratadas utilizadas no projeto já estão versionadas e são incluídas automaticamente ao clonar o repositório:

- [Base analítica principal](data/interim/pns_base_eda.parquet): 88.456 linhas × 11 colunas.
- [Base com informações de duração](data/interim/pns_base_eda_com_tempo.parquet): 88.456 linhas × 15 colunas, utilizada na análise de fronteira dos 150 minutos.

Para reproduzir os experimentos, utilize diretamente esses arquivos, sem refazer a extração. Caso deseje reconstruir a base desde os microdados públicos, siga os passos abaixo.

A fonte é a **Pesquisa Nacional de Saúde (PNS 2019), IBGE**. A documentação dos microdados está em <https://ftp.ibge.gov.br/PNS/2019/Microdados/Documentacao/>. O notebook de extração utiliza o arquivo público de largura fixa, descompactado e nomeado `PNS_2019.txt`.

1. Coloque o TXT original em `data/raw/PNS_2019.txt`.
2. Na raiz do repositório, execute `.\.venv\Scripts\python.exe -m jupyter notebook`.
3. Execute todas as células de `notebooks/01_extracao.ipynb` na ordem. Esse notebook gera `data/interim/pns_base_eda.parquet` e outros arquivos intermediários.
4. Execute `notebooks/02_eda.ipynb` para reproduzir a análise exploratória. O notebook `03_preprocessamento.ipynb` e o [guia de pré-processamento](docs/guia_preprocessamento.md) documentam os pipelines.

A base analítica usada no treinamento é `data/interim/pns_base_eda.parquet`, com 88.456 linhas e 11 colunas (10 preditores e o alvo), incluindo 63.391 observações da classe 0 e 25.065 da classe 1.

**Verificação de integridade:** o SHA-256 da base principal publicada foi conferido e coincide exatamente com a assinatura `base` do manifesto original da grade adicional (`grade110/manifesto.json` no ZIP de evidências): `cab35783a12ab618ec03a8c3aeeac460592fc6f71225dc269c38af9085edbff9`. As duas bases tratadas foram versionadas explicitamente; os demais dados locais continuam excluídos pelo `.gitignore`.

### 8.3. Execução dos experimentos

Execute os comandos a partir da raiz, após preparar a base. Estes comandos são instruções de reprodução, não uma exigência de executar novamente todos os treinamentos para consultar os resultados.

```powershell
.\.venv\Scripts\python.exe avaliar_knn_pedro.py
.\.venv\Scripts\python.exe retreinamento_3_escalas_pedro.py
.\.venv\Scripts\python.exe testar_regioes_balanceamento_pedro.py
.\.venv\Scripts\python.exe comparar_knn_pesos_distancia_tomek_pedro.py
.\.venv\Scripts\python.exe testar_smotenc_tomek_pedro.py
.\.venv\Scripts\python.exe testar_tstr_pedro.py
```

Os scripts contemplam as comparações de escalonadores, representação geográfica, voto por distância, limpeza por Tomek, balanceamento e treino exclusivamente sintético. Outros diagnósticos estão nos scripts nomeados por técnica na raiz (PCA, Kernel PCA, ablação, limiares e outros classificadores).

Para a análise de fronteira dos 150 minutos, utilize o arquivo `data/interim/pns_base_eda_com_tempo.parquet` já publicado:

```powershell
.\.venv\Scripts\python.exe analisar_fronteira_135_165_pedro.py
```

Os diagnósticos com SMOTENC e TSTR salvam resultados e checkpoints nos diretórios correspondentes em `outputs/diagnostico_pedro/`. Para reproduzir em ambiente limpo, preserve os resultados publicados e execute em uma cópia do repositório. Se houver incompatibilidade de assinatura de checkpoint, consulte o manifesto antes de usar saídas anteriores.

### 8.4. Grade de 150 configurações e evidências

O módulo de pré-processamento oferece uma grade de 385 receitas candidatas, das quais foram selecionadas configurações distintas para a execução consolidada. A grade final reúne **40 configurações históricas e 110 adicionais, totalizando 150 receitas e 1.500 avaliações por fold**. Não confundir as 385 candidatas com a quantidade efetivamente avaliada.

A documentação da auditoria e os rankings das 150 configurações estão em [docs/pns_grade_150](docs/pns_grade_150/README.md):

- [Ranking por AUC-ROC](docs/pns_grade_150/ranking_auc.csv)
- [Ranking por F1](docs/pns_grade_150/ranking_f1.csv)
- [Gráfico AUC × F1](docs/pns_grade_150/auc_f1_grade.png)

O [pacote original de evidências](PNS_2019_evidencias_150.zip) está publicado na raiz e contém as 150 configurações, 1.500 resultados por fold, frequências de votos, os resultados históricos de origem, o código da grade adicional e seu manifesto. Para reproduzir a auditoria:

```powershell
.\.venv\Scripts\python.exe docs/pns_grade_150/auditar_grade.py PNS_2019_evidencias_150.zip --json auditoria.json
.\.venv\Scripts\python.exe docs/pns_grade_150/gerar_resultados.py auditoria.json PNS_2019_evidencias_150.zip resultados
```

Esses comandos reproduzem a auditoria e os rankings/gráficos a partir das evidências, sem repetir o treinamento. A auditoria foi executada com sucesso sobre o pacote original.

**Reexecução opcional das 110 receitas adicionais:** o ZIP inclui o script original e a cópia exata do pré-processador. Em diretórios novos, execute os comandos a partir da raiz. A cópia do manifesto congela as receitas e permite que o runner confira as assinaturas. A cópia do pré-processador preserva inclusive as terminações de linha do arquivo original.

```powershell
Expand-Archive -Path PNS_2019_evidencias_150.zip -DestinationPath evidencias_150
New-Item -ItemType Directory -Force -Path repro_grade110/src,repro_grade110/data/interim,repro_grade110/resultados
Copy-Item data/interim/pns_base_eda.parquet repro_grade110/data/interim/
Copy-Item evidencias_150/codigo/src/preprocessamento.py repro_grade110/src/
Copy-Item evidencias_150/grade110/manifesto.json repro_grade110/resultados/
.\.venv\Scripts\python.exe evidencias_150/codigo/grade_pns.py repro_grade110 repro_grade110/resultados
```

Os resultados históricos estão no diretório `historico/` do ZIP, e os scripts correspondentes estão no repositório. A reexecução completa demanda tempo de processamento; a disponibilização e conferência dos artefatos não implicam que os treinamentos tenham sido repetidos nesta etapa.

## 9. Protocolo experimental e resultados finais

- Classificador oficial: `KNeighborsClassifier()`, com cinco vizinhos, distância euclidiana e voto uniforme.
- Divisão estratificada: 80% para desenvolvimento (70.764 registros) e 20% reservados para teste (17.692 registros); semente 42.
- Validação cruzada estratificada com 10 folds, realizada dentro do desenvolvimento.
- Imputação, escalonamento, tratamento de extremos, seleção, PCA e reamostragem, quando aplicáveis, ajustados dentro do treino de cada fold.
- Métricas: AUC-ROC, F1-score, acurácia, precisão, recall, taxa de falsos positivos, matrizes de confusão, médias e desvios-padrão.
- Estratégias complementares com diferentes valores de k, voto ponderado por distância, limiares alternativos, TSTR e outros classificadores não integram a contagem oficial de 150 receitas de pré-processamento.

| Configuração | AUC-ROC média | F1 médio |
|---|---:|---:|
| H03 — referência, UF original | 0,6281 | 0,3590 |
| H15 — referência regional | 0,6304 | 0,3642 |
| H17 — cinco regiões + Tomek Links | **0,6380** | 0,4191 |
| H19 — SMOTENC + Tomek Links | 0,6228 | **0,4514** |
| G098 — Z-score, IQR, seleção de 90% e PCA de 90% da variância | 0,6349 | 0,3716 |

O Tomek Links obteve a maior AUC da grade; a combinação SMOTENC + Tomek atingiu o maior F1, com aumento de falsos positivos. G098 obteve a maior AUC entre as 110 receitas adicionais. Os resultados mostram que diferentes intervenções afetam as métricas de maneira distinta.

## 10. Considerações metodológicas

Os resultados descrevem a amostra tratada da PNS 2019, sem ponderação amostral. Não devem ser interpretados como estimativas representativas de toda a população brasileira nem como relações causais.

A validação é interna e exploratória. O teste reservado permaneceu intacto. Os ganhos são modestos e a possível sobreposição de perfis é uma hipótese, não uma demonstração de um limite universal de desempenho.

A auditoria documentou 150 receitas distintas e 1.500 pares de configuração/fold, conferindo métricas, matrizes e assinaturas disponíveis. A auditoria original registrou limitações relativas à identidade das partições e à assinatura da base, descritas no [README da auditoria](docs/pns_grade_150/README.md). Posteriormente, a assinatura SHA-256 da base principal foi conferida com o manifesto e coincidiu exatamente. A identidade individual das partições históricas não foi verificada por índices separados.

## 11. Status do projeto

| Etapa | Situação |
|---|---|
| Definição, extração e construção do alvo | Concluída |
| Tratamento dos dados e análise exploratória | Concluída |
| Pré-processamento e experimentos com kNN | Concluída |
| Grade consolidada (150 configurações / 1.500 avaliações) | Concluída e documentada |
| Comparação, análise dos resultados e relatório | Concluída |
| Publicação das bases analíticas e conferência da assinatura da base principal | Concluída |
| Publicação do pacote de evidências, código da grade e manifesto | Concluída |

---

**Integrantes:** Jean-Pietro Lacerda, Pedro Amaral, Victor Tenorio, Rafael Ramos e José Arthur Aprígio.

**Fonte dos dados:** Instituto Brasileiro de Geografia e Estatística (IBGE), Pesquisa Nacional de Saúde (PNS), 2019.

**Contexto acadêmico:** Centro de Informática (CIn) — Universidade Federal de Pernambuco (UFPE), disciplina CIN0208 — Ciência de Dados, 2026.2.
