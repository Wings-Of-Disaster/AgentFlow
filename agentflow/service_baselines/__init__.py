"""Three selected service comparators; no parameter search or implicit API calls."""

SELECTED = ('dhgl', 'u_fold', 'data_service_composition')


def availability():
    return {
        'dhgl': 'author_source_adapter_requires_local_word2vec_and_training_split',
        'u_fold': 'paper_based_minimal_implementation',
        'data_service_composition': 'author_source_adapter_requires_local_bert_and_service_environment',
    }
