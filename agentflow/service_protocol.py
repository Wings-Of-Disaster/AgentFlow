"""Frozen public inputs for the common author-service comparison.

No evaluation SQL or answers enter these inputs. TaskBench examples are used
only for DHGL's original nearest-five length estimator, never as test answers.
"""
import hashlib
import json
from pathlib import Path

from .service_runtime import AuthorServiceSession
from .service_workloads import load_human_resources


def public_inputs(source, dhgl_source=None):
    session = AuthorServiceSession(source)
    samples = []
    for service in session.catalog:
        frame = session.call(service['service_id'], {})
        samples.append({'table_name': service['module'].strip(),
                        'table_data_samples': frame.head(3).to_string()})
    services = [{'action_uid': s['service_id'],
                 'target_action_reprs': s['detailed_description']}
                for s in session.catalog]
    # Public employee descriptor explicitly declares these two foreign keys.
    # Edges represent join compatibility; unit weights introduce no test labels.
    graph = [{'source': 'GetDataFromEmployee', 'target': target, 'weight': 1.0}
             for target in ('GetDataFromPosition', 'GetDataFromLocation')]
    training, provenance = [], None
    if dhgl_source is not None:
        path = Path(dhgl_source) / 'ForTaskBench/Data/stage1_decompose.json'
        raw = path.read_bytes()
        excluded = {t['question'] for t in load_human_resources(source)[0]}
        seen = set()
        for row in json.loads(raw):
            query = row['confirmed_task']
            if query in excluded:
                raise ValueError('DHGL reference pool overlaps evaluation questions')
            if query in seen:
                continue
            seen.add(query)
            training.append({'confirmed_task': query, 'action_id_list': row['action_id_list']})
        if len(training) < 5:
            raise ValueError('Insufficient independent DHGL reference examples')
        provenance = {'file': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
                      'examples': len(training),
                      'use': 'Author-distributed TaskBench annotations; length estimation only; different domain from HR evaluation.'}
    return {'catalog': session.catalog, 'parameters': session.parameters,
            'samples': samples, 'services': services, 'graph': graph,
            'training_tasks': training, 'length_pool_provenance': provenance,
            'graph_provenance': 'Two foreign-key relationships from public employee service metadata; unit weights.',
            'sample_provenance': 'First three rows in original service order; author default sample size; identical for every method.'}


def load_corrector(source, model_path):
    import torch
    from transformers import BertModel, BertTokenizer
    from .service_baselines.data_service import author_corrector
    torch.set_num_threads(1)
    # The legacy distribution contains vocab/config but no tokenizer_config.
    # Explicitly retain the author's *uncased* tokenizer semantics across
    # transformers versions instead of allowing the v5 cased default.
    tokenizer = BertTokenizer.from_pretrained(str(model_path), local_files_only=True,
                                              do_lower_case=True, model_max_length=512)
    if tokenizer.vocab_size != 30522 or tokenizer('positionID')['input_ids'] != tokenizer('positionid')['input_ids']:
        raise ValueError('Original uncased BERT tokenizer semantics were not preserved')
    model = BertModel.from_pretrained(str(model_path), local_files_only=True)
    model.eval()
    return author_corrector(source, tokenizer, model)


def load_vectors(path):
    from gensim.models import KeyedVectors
    return KeyedVectors.load_word2vec_format(str(path), binary=True)


def question_with_output_contract(task, config):
    """Apply the same declared table schema to every comparison method."""
    query = task['question']
    columns = config.get('output_columns', {}).get(task['id'])
    if columns:
        query += ('\nRequired output table columns in this order: ' + json.dumps(columns)
                  + '. Return exactly these columns, with no explanatory columns.')
    return query
