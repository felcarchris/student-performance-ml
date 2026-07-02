# Roteiro de Apresentacao

## Abertura
Neste projeto, eu revisitei um trabalho academico de Machine Learning com o objetivo de reorganizar o codigo, corrigir problemas tecnicos e transformar o estudo em um projeto de portfolio mais claro e reproduzivel.

## Problema
O problema analisado foi a identificacao de estudantes com risco de baixo desempenho academico. Em vez de prever a nota exata, eu reformulei a tarefa como classificacao binaria para responder a uma pergunta mais pratica: o aluno esta ou nao em risco?

## Base de dados
Os dados vieram do `Student Performance Data Set`, da UCI Machine Learning Repository. Neste projeto, usei o arquivo `student-mat.csv`, que reune informacoes pessoais, familiares, sociais e escolares de estudantes, incluindo as notas `G1`, `G2` e `G3`.

## Analise exploratoria
Antes da modelagem, foram geradas visualizacoes simples para entender o conjunto:

- distribuicao da nota final `G3`
- distribuicao da variavel-alvo
- matriz de correlacao entre variaveis numericas

Esses graficos ajudam a contextualizar o problema e mostrar que notas anteriores, como `G1` e `G2`, tem relacao forte com a nota final.

## Definicao da variavel-alvo
Uma decisao importante foi padronizar a target:

- `target = 1`: aluno em risco, com `G3 < 10`
- `target = 0`: aluno sem risco, com `G3 >= 10`

Essa escolha corrige ambiguidades da versao original, onde os nomes da target apareciam de formas diferentes.

## Dois cenarios de modelagem
O projeto foi organizado em dois cenarios:

1. sem `G1` e `G2`, para simular previsao antes das notas intermediarias
2. com `G1` e `G2`, para simular monitoramento durante o periodo letivo

No repositorio, o primeiro cenario foi tratado como principal porque ele representa um caso de uso mais desafiador e mais interessante para discutir previsao antecipada.

## Pre-processamento
O fluxo de pre-processamento foi montado com `Pipeline` e `ColumnTransformer`. Isso permitiu:

- separar variaveis numericas e categoricas
- aplicar `OneHotEncoder` apenas nas categoricas
- aplicar `StandardScaler` apenas nas numericas
- evitar vazamento de dados, porque o ajuste do pre-processamento acontece so no conjunto de treino

## Modelos comparados
Foram comparados dois modelos:

- `LogisticRegression`, como baseline simples e interpretavel
- `RandomForestClassifier`, com busca aleatoria de hiperparametros

## Avaliacao
A avaliacao foi corrigida para usar um conjunto de teste separado com `train_test_split` e `stratify=y`.

As metricas acompanhadas foram:

- accuracy
- precision
- recall
- F1-score
- ROC-AUC
- matriz de confusao

Como o foco e identificar alunos em risco, o `recall` foi adotado como metrica principal.

## Encerramento
O principal ganho deste trabalho foi transformar um notebook academico pouco estruturado em um projeto mais organizado, transparente e adequado para portfolio. O projeto continua simples, mas agora documenta melhor suas decisoes, evita erros metodologicos basicos e pode ser executado de forma mais confiavel.

