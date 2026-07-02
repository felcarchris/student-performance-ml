# Decisoes de Modelagem

## 1. Definicao da variavel-alvo
O notebook original apresentava inconsistencias entre os nomes da target e os valores das classes. Em alguns trechos apareciam `performance`, `performance_low`, `high` e `low`, o que tornava facil cometer erros durante o treino e a avaliacao.

Para padronizar o projeto, foi adotada a seguinte regra:

- `target = 1`: aluno em risco, com nota final `G3 < 10`
- `target = 0`: aluno sem risco, com nota final `G3 >= 10`

Essa definicao deixa claro que a classe positiva e justamente a classe mais relevante para o problema.

## 2. Escolha do limiar
O limiar `10` foi mantido porque ele funciona como um corte simples e coerente com a interpretacao de desempenho insuficiente no contexto do dataset. Como este e um projeto educacional, a ideia nao foi otimizar o melhor limiar estatistico possivel, e sim trabalhar com uma regra clara e defensavel.

## 3. Uso ou remocao de G1 e G2
As colunas `G1` e `G2` representam notas anteriores a `G3`. Elas sao muito informativas, mas tambem aproximam demais a previsao do resultado final.

Por isso, o projeto foi estruturado em dois cenarios:

- `sem G1 e G2`: abordagem principal do repositorio, pensada para prever risco antes das notas intermediarias
- `com G1 e G2`: abordagem alternativa, pensada para acompanhamento de risco durante o periodo letivo

A abordagem principal foi definida como a versao sem `G1` e `G2`, porque ela produz uma discussao mais honesta sobre previsao antecipada.

## 4. Escolha dos modelos
Dois modelos foram mantidos para comparacao:

- `LogisticRegression`: baseline simples, rapido e interpretavel
- `RandomForestClassifier`: modelo mais flexivel, capaz de capturar relacoes nao lineares e gerar importancia das variaveis

O objetivo nao foi montar um benchmarking extenso, mas comparar um modelo linear com um modelo baseado em arvores de forma didatica.

## 5. Escolha das metricas
Como o problema esta centrado em identificar alunos em risco, a metrica principal escolhida foi `recall`. Nesse contexto, deixar de identificar um estudante realmente em risco pode ser mais custoso do que sinalizar risco em alguns casos que depois nao se confirmam.

Mesmo assim, o projeto tambem registra:

- accuracy
- precision
- F1-score
- ROC-AUC
- classification report
- matriz de confusao

O `F1-score` foi mantido como metrica complementar importante, pois ajuda a equilibrar a interpretacao entre precision e recall.

## 6. Cuidados contra vazamento de dados
O notebook original aplicava transformacoes antes da separacao entre treino e teste e avaliava o modelo no mesmo conjunto usado no ajuste. Isso comprometia a confiabilidade das metricas.

Na refatoracao, os cuidados adotados foram:

- separacao entre treino e teste com `train_test_split(..., stratify=y)`
- uso de `Pipeline` para encadear pre-processamento e modelo
- uso de `ColumnTransformer` para tratar numericas e categoricas corretamente
- ajuste de scaler e encoder apenas com os dados de treino
- avaliacao final somente no conjunto de teste

## 7. Principais problemas encontrados no notebook original
- ausencia de conjunto de teste separado na avaliacao final
- target inconsistente entre codigo e documentacao
- comparacao incorreta de `performance_low` com a string `high`
- escalonamento feito antes da divisao treino/teste
- hiperparametrizacao feita sem um fluxo claro de validacao

Esses pontos nao invalidam o valor academico do trabalho original, mas mostram por que a reorganizacao era necessaria para publicacao em portfolio.

