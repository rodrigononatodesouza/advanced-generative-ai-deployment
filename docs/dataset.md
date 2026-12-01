# Dataset de Tickets de Suporte

## Origem

Usei o dataset público [Bitext - Customer Service Tagged Training Dataset for LLM-based Virtual Assistants](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), licenciado sob **CDLA-Sharing-1.0**. É um dataset híbrido sintético (gerado com tooling de NLP/NLG da Bitext a partir de textos-semente reais), com ~26.872 linhas, cobrindo 11 categorias e 27 intents de atendimento ao cliente.

Antes de decidir por ele, avaliei um dataset real de tickets de TI (Zenodo, empresa de Florianópolis) — descartei porque só ~6% das linhas estavam em português, o resto misturado entre inglês/alemão/espanhol, insuficiente para treinar um classificador em pt-BR.

## Por que traduzir

O dataset original está em inglês. Como o objetivo é classificar tickets que, em produção, serão escritos em português, treinar direto em inglês faria o modelo falhar em prod (TF-IDF/bag-of-words não generaliza entre idiomas). Traduzi a coluna `instruction` (texto do ticket) para pt-BR.

## Como traduzi

Usei o [`argos-translate`](https://github.com/argosopentech/argos-translate) (tradução automática offline, sem custo de API e sem depender de serviço externo). Script em `scripts/translate_dataset.py`.

Os placeholders do tipo `{{Order Number}}`, `{{Account Type}}` etc. foram mascarados antes da tradução e restaurados depois, pra não ficarem traduzidos de forma inconsistente (ex.: `{{Person Name}}` virando ora `{{Nome da pessoa}}`, ora `{{Nome da Pessoa}}`).

Não usei a coluna `response` do dataset original (resposta do assistente) — não faz parte do nosso escopo, que é só classificar a categoria do ticket de entrada.

## Validação da tradução

- 26.872 linhas traduzidas, 0 nulas, 0 vazias.
- Apenas 19 linhas (0,07%) saíram idênticas ao original — todas variantes com erro de digitação proposital do dataset (ex.: `"updateorder"`, `"clsoe pro account"`) que o tradutor não reconheceu; o mesmo intent tem outras variantes traduzidas corretamente.
- Revisão manual de amostras aleatórias: tradução compreensível e consistente por categoria.

## Estrutura do arquivo

`data/raw/tickets_pt.csv`:

| Coluna | Descrição |
|---|---|
| `flags` | tags de variação de estilo do texto original (coloquial, erro de digitação, formal etc.) |
| `category` | rótulo de categoria (11 classes) — **é esse o rótulo usado no classificador** |
| `intent` | rótulo mais granular (27 classes) — mantido como referência, não usado no treino |
| `instruction_en` | texto original em inglês |
| `instruction_pt` | texto traduzido para pt-BR — **feature usada no treino** |

## Distribuição por categoria

| Categoria | Linhas |
|---|---:|
| ACCOUNT | 5.986 |
| ORDER | 3.988 |
| REFUND | 2.992 |
| INVOICE | 1.999 |
| CONTACT | 1.999 |
| PAYMENT | 1.998 |
| FEEDBACK | 1.997 |
| DELIVERY | 1.994 |
| SHIPPING | 1.970 |
| SUBSCRIPTION | 999 |
| CANCEL | 950 |

Há desbalanceamento moderado (ACCOUNT é ~22% do total, CANCEL ~3,5%) — vou tratar isso com split estratificado e `class_weight="balanced"` no treino do modelo.

## Decisão de rótulo: `category`, não `intent`

O enunciado pede classificar "o assunto do chamado". `category` (11 classes) mapeia melhor pra esse nível de granularidade do que `intent` (27 classes, mais específico que "assunto").

## Vetorização do texto: por que TF-IDF

O enunciado define o modelo (clássico, Scikit-learn/XGBoost) e as métricas (Acurácia, F1), mas não especifica como transformar o texto do ticket em número antes do treino — essa parte ficou em aberto, e decidimos como grupo seguir com **TF-IDF** (`sklearn.feature_extraction.text.TfidfVectorizer`, implementado em `src/features/tfidf.py`).

Motivos da escolha:

- É o par padrão para "texto + modelo clássico": leve, rápido de treinar e interpretável, sem exigir nenhuma dependência além do que já está no `pyproject.toml`.
- Da pra extrair peso maior pra termos que são frequentes dentro de um ticket mas raros no dataset todo, o que ajuda a separar bem as categorias sem precisar de embeddings/redes neurais.
- Usamos `max_features=5000`, `ngram_range=(1, 2)` e `min_df=2` como parâmetros de baseline: limitam a dimensionalidade, capturam algum contexto (bigramas) e cortam ruído de termos muito raros.

Não é a única abordagem válida — embeddings (ex.: sentence-transformers) tendem a performar melhor em texto, mas fogem do espírito de "modelo clássico simples" que o enunciado pede, então ficou de fora por ora.
