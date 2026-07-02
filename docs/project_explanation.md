# Explicacao do Projeto

## Contexto
Este projeto e uma reorganizacao de um trabalho academico de Machine Learning sobre desempenho escolar. A proposta original era explorar o `Student Performance Data Set` e treinar um modelo capaz de diferenciar estudantes com desempenho alto e baixo. Na versao atual, o foco foi manter esse contexto educacional, mas corrigir problemas tecnicos e melhorar a estrutura para publicacao em portifolio.

## Objetivo
O objetivo do modelo e classificar estudantes com risco de baixo desempenho academico a partir de variaveis socioeconomicas, familiares e escolares presentes no dataset.

Convencao adotada:

- `target = 1`: estudante em risco, com `G3 < 10`
- `target = 0`: estudante sem risco, com `G3 >= 10`

Essa definicao foi documentada de forma explicita para evitar as ambiguidades encontradas no notebook original, onde apareciam nomes como `performance`, `performance_low`, `high` e `low`.

## Dataset
O projeto utiliza o arquivo `student-mat.csv`, parte do `Student Performance Data Set`, da UCI Machine Learning Repository. O conjunto contem 395 registros e atributos relacionados a idade, ambiente familiar, habitos de estudo, historico escolar e notas.

Entre as variaveis mais importantes para a discussao do problema estao:

- `G1`: primeira nota do periodo
- `G2`: segunda nota do periodo
- `G3`: nota final

Como `G1` e `G2` sao notas anteriores a `G3`, elas podem ser vistas tanto como sinais uteis de risco quanto como informacoes que aproximam demais a previsao do resultado final. Por isso, o projeto foi organizado em dois cenarios.

## Etapas do Codigo

### 1. Coleta e carregamento dos dados
O modulo `src/data_loader.py` baixa o arquivo `student.zip`, extrai o conteudo para `data/raw/` e carrega o CSV escolhido com `pandas`.

### 2. Analise exploratoria
O notebook gera algumas visualizacoes objetivas para contextualizar o problema:

- distribuicao da nota final `G3`
- distribuicao da variavel-alvo
- matriz de correlacao entre variaveis numericas

Esses graficos sao salvos em `reports/figures/`.

### 3. Criacao da variavel-alvo
Em `src/preprocessing.py`, a coluna `target` e criada a partir da regra:

```python
target = 1 if G3 < 10 else 0
```

Essa decisao transforma o problema em classificacao binaria, com foco na identificacao de estudantes em risco.

### 4. Separacao entre features e target
O projeto disponibiliza dois cenarios:

- `include_grade_features=False`: remove `G1` e `G2` para prever risco antes das notas intermediarias
- `include_grade_features=True`: mantem `G1` e `G2` para monitoramento durante o periodo letivo

O primeiro foi definido como abordagem principal no README.

### 5. Pre-processamento
O pre-processamento foi encapsulado em um `ColumnTransformer`:

- variaveis numericas: imputacao da mediana e `StandardScaler`
- variaveis categoricas: imputacao da moda e `OneHotEncoder`

Esse fluxo e ajustado apenas no conjunto de treino, evitando vazamento de dados.

### 6. Modelagem
Dois modelos foram comparados:

- `LogisticRegression`
- `RandomForestClassifier`

A regressao logistica funciona como baseline interpretavel. A random forest oferece um modelo nao linear com importancia de variaveis e busca aleatoria de hiperparametros com `RandomizedSearchCV`.

### 7. Avaliacao
O notebook utiliza `train_test_split` com `stratify=y` e calcula:

- accuracy
- precision
- recall
- F1-score
- ROC-AUC
- classification report
- matriz de confusao

O `recall` da classe em risco foi adotado como metrica principal de comparacao, sem deixar de observar o `F1-score`.

## Principais conclusoes da refatoracao
- O notebook original misturava preparacao, modelagem e avaliacao em poucas celulas grandes.
- Havia avaliacao no mesmo conjunto utilizado no treinamento, o que tornava as metricas pouco confiaveis.
- A definicao da target estava inconsistente entre notebook e documento explicativo.
- O novo formato separa responsabilidades, melhora reproducao e documenta as decisoes com mais clareza.

## Limitações
- O dataset e pequeno e representa um contexto educacional especifico.
- A qualidade das previsoes pode variar bastante conforme a inclusao de `G1` e `G2`.
- Este projeto tem finalidade educacional e de portfolio, nao de uso institucional real.

