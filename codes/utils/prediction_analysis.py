"""
Prediction analysis module.
Generates comprehensive analysis CSVs from model predictions.
"""
import os
import torch
import pandas as pd
from collections import Counter, defaultdict


def compute_conditional_probabilities(dataset):
    """
    Compute P(obj|verb) and P(verb|obj) from training pairs.
    """
    num_attrs = len(dataset.attrs)
    num_objs = len(dataset.objs)

    attr_obj_count = torch.zeros(num_attrs, num_objs)
    for (attr, obj) in dataset.train_pairs:
        attr_idx = dataset.attr2idx[attr]
        obj_idx = dataset.obj2idx[obj]
        attr_obj_count[attr_idx, obj_idx] += 1

    attr_totals = attr_obj_count.sum(dim=1, keepdim=True)
    attr_totals[attr_totals == 0] = 1
    p_obj_given_attr = attr_obj_count / attr_totals

    obj_totals = attr_obj_count.sum(dim=0, keepdim=True)
    obj_totals[obj_totals == 0] = 1
    p_attr_given_obj = (attr_obj_count / obj_totals).T

    return p_obj_given_attr, p_attr_given_obj


def build_pair_to_indices(dataset):
    """Build mappings from verb/object indices to pair indices."""
    verb_to_pairs = defaultdict(list)
    obj_to_pairs = defaultdict(list)

    for pair_idx, (verb, obj) in enumerate(dataset.pairs):
        verb_idx = dataset.attr2idx[verb]
        obj_idx = dataset.obj2idx[obj]
        verb_to_pairs[verb_idx].append(pair_idx)
        obj_to_pairs[obj_idx].append(pair_idx)

    return verb_to_pairs, obj_to_pairs


def extract_verb_obj_logits(pair_logits, dataset, verb_to_pairs, obj_to_pairs):
    """
    Extract verb and object logits from pair logits by PROPER marginalization.

    For truly independent predictions, we need to marginalize (sum) over the
    other dimension, NOT take max. Using max causes independent predictions
    to be biased toward the final pair prediction.

    Independent verb: argmax_v sum_o P(v, o)
    Independent obj:  argmax_o sum_v P(v, o)

    We use logsumexp on logits which is equivalent to summing probabilities.
    """
    num_verbs = len(dataset.attrs)
    num_objs = len(dataset.objs)

    # Initialize with -inf (log(0))
    verb_logits = torch.full((num_verbs,), float('-inf'))
    obj_logits = torch.full((num_objs,), float('-inf'))

    # Marginalize over objects to get verb logits
    # P(verb) = sum_obj P(verb, obj)
    # In log space: log P(verb) = logsumexp_obj log P(verb, obj)
    for verb_idx in range(num_verbs):
        if verb_idx in verb_to_pairs and verb_to_pairs[verb_idx]:
            pair_indices = verb_to_pairs[verb_idx]
            # Use logsumexp for proper marginalization (summing probabilities)
            verb_logits[verb_idx] = torch.logsumexp(pair_logits[pair_indices], dim=0)

    # Marginalize over verbs to get object logits
    # P(obj) = sum_verb P(verb, obj)
    for obj_idx in range(num_objs):
        if obj_idx in obj_to_pairs and obj_to_pairs[obj_idx]:
            pair_indices = obj_to_pairs[obj_idx]
            # Use logsumexp for proper marginalization (summing probabilities)
            obj_logits[obj_idx] = torch.logsumexp(pair_logits[pair_indices], dim=0)

    return verb_logits, obj_logits


def generate_prediction_analysis(dataset, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, output_dir):
    """
    Generate all analysis files from model logits and ground truth.

    Args:
        dataset: test dataset
        all_logits: tensor of shape (num_samples, num_pairs)
        all_attr_gt: ground truth verb indices
        all_obj_gt: ground truth object indices
        all_pair_gt: ground truth pair indices
        output_dir: directory to save analysis files
    """
    print(f"Generating comprehensive analysis in: {output_dir}\n")
    os.makedirs(output_dir, exist_ok=True)

    # Compute conditional probabilities from training pairs
    p_obj_given_attr, p_attr_given_obj = compute_conditional_probabilities(dataset)
    verb_to_pairs, obj_to_pairs = build_pair_to_indices(dataset)

    # Metadata
    pairs = dataset.pairs
    train_pairs = set(dataset.train_pairs)
    test_pairs = set(dataset.test_pairs)
    unseen_pairs_test = test_pairs - train_pairs

    # Storage
    prob_correct_rows = []
    prob_incorrect_rows = []

    verb_conf = Counter()
    obj_conf = Counter()
    seen_comp_conf = Counter()
    unseen_comp_conf = Counter()

    seen_verb_total = Counter()
    seen_verb_correct = Counter()
    unseen_verb_total = Counter()
    unseen_verb_correct = Counter()

    seen_obj_total = Counter()
    seen_obj_correct = Counter()
    unseen_obj_total = Counter()
    unseen_obj_correct = Counter()

    seen_comp_total = Counter()
    seen_comp_correct = Counter()
    unseen_comp_total = Counter()
    unseen_comp_correct = Counter()

    pair_stats = defaultdict(lambda: {
        'seen_count': 0, 'unseen_count': 0,
        'seen_correct': 0, 'unseen_correct': 0,
        'seen_comp_fail': 0, 'unseen_comp_fail': 0,
    })

    attr2idx_inv = {v: k for k, v in dataset.attr2idx.items()}
    obj2idx_inv = {v: k for k, v in dataset.obj2idx.items()}

    num_samples = len(all_logits)

    for i in range(num_samples):
        gt_verb_idx = int(all_attr_gt[i])
        gt_obj_idx = int(all_obj_gt[i])
        gt_pair_idx = int(all_pair_gt[i])

        gt_verb_str = attr2idx_inv[gt_verb_idx]
        gt_obj_str = obj2idx_inv[gt_obj_idx]
        gt_pair = (gt_verb_str, gt_obj_str)

        is_unseen = gt_pair in unseen_pairs_test

        pair_logits = all_logits[i].cpu()
        verb_logits, obj_logits = extract_verb_obj_logits(
            pair_logits, dataset, verb_to_pairs, obj_to_pairs
        )

        pred_verb_prob, pred_verb_idx = torch.max(verb_logits, 0)
        pred_obj_prob, pred_obj_idx = torch.max(obj_logits, 0)
        pred_pair_prob, pred_pair_idx = torch.max(pair_logits, 0)

        pred_verb_str = attr2idx_inv[pred_verb_idx.item()]
        pred_obj_str = obj2idx_inv[pred_obj_idx.item()]
        final_verb_str, final_obj_str = pairs[pred_pair_idx.item()]

        # Conditional probabilities
        p_obj_given_verb = p_obj_given_attr[pred_verb_idx.item()]
        p_verb_given_obj = p_attr_given_obj[pred_obj_idx.item()]

        best_obj_for_verb_idx = p_obj_given_verb.argmax().item()
        best_obj_for_verb_prob = p_obj_given_verb.max().item()
        best_obj_for_verb_str = obj2idx_inv[best_obj_for_verb_idx]

        best_verb_for_obj_idx = p_verb_given_obj.argmax().item()
        best_verb_for_obj_prob = p_verb_given_obj.max().item()
        best_verb_for_obj_str = attr2idx_inv[best_verb_for_obj_idx]

        # Path probabilities
        verb_softmax = torch.softmax(verb_logits, 0)
        obj_softmax = torch.softmax(obj_logits, 0)
        pair_softmax = torch.softmax(pair_logits, 0)

        path_v_verb = pred_verb_str
        path_v_obj = best_obj_for_verb_str
        path_v_prob = verb_softmax[pred_verb_idx].item() * best_obj_for_verb_prob

        path_o_verb = best_verb_for_obj_str
        path_o_obj = pred_obj_str
        path_o_prob = obj_softmax[pred_obj_idx].item() * best_verb_for_obj_prob

        final_combined_prob = pair_softmax[pred_pair_idx].item()

        # Correctness
        pair_correct = (final_verb_str == gt_verb_str) and (final_obj_str == gt_obj_str)
        comp_verb_correct = (pred_verb_str == gt_verb_str)
        comp_obj_correct = (pred_obj_str == gt_obj_str)
        comp_both_correct = comp_verb_correct and comp_obj_correct

        row = {
            'gt_verb': gt_verb_str,
            'gt_object': gt_obj_str,
            'pred_verb': pred_verb_str,
            'pred_verb_prob': pred_verb_prob.item(),
            'pred_object': pred_obj_str,
            'pred_object_prob': pred_obj_prob.item(),
            'best_obj_for_verb': best_obj_for_verb_str,
            'P(obj|verb)': best_obj_for_verb_prob,
            'best_verb_for_obj': best_verb_for_obj_str,
            'P(verb|obj)': best_verb_for_obj_prob,
            'path_o_verb': path_o_verb,
            'path_o_object': path_o_obj,
            'path_o_prob': path_o_prob,
            'path_v_verb': path_v_verb,
            'path_v_object': path_v_obj,
            'path_v_prob': path_v_prob,
            'final_verb': final_verb_str,
            'final_object': final_obj_str,
            'final_combined_prob': final_combined_prob,
            'correct': pair_correct,
        }

        if pair_correct:
            prob_correct_rows.append(row)
        else:
            prob_incorrect_rows.append(row)

        # Track confusions
        if not pair_correct:
            if final_verb_str != gt_verb_str:
                verb_conf[(gt_verb_str, final_verb_str)] += 1
            if final_obj_str != gt_obj_str:
                obj_conf[(gt_obj_str, final_obj_str)] += 1
            if is_unseen:
                unseen_comp_conf[(gt_pair, (final_verb_str, final_obj_str))] += 1
            else:
                seen_comp_conf[(gt_pair, (final_verb_str, final_obj_str))] += 1

        # Track occurrence
        if is_unseen:
            unseen_verb_total[gt_verb_str] += 1
            if comp_verb_correct:
                unseen_verb_correct[gt_verb_str] += 1
            unseen_obj_total[gt_obj_str] += 1
            if comp_obj_correct:
                unseen_obj_correct[gt_obj_str] += 1
            comp_label = f"{gt_verb_str} + {gt_obj_str}"
            unseen_comp_total[comp_label] += 1
            if pair_correct:
                unseen_comp_correct[comp_label] += 1
        else:
            seen_verb_total[gt_verb_str] += 1
            if comp_verb_correct:
                seen_verb_correct[gt_verb_str] += 1
            seen_obj_total[gt_obj_str] += 1
            if comp_obj_correct:
                seen_obj_correct[gt_obj_str] += 1
            comp_label = f"{gt_verb_str} + {gt_obj_str}"
            seen_comp_total[comp_label] += 1
            if pair_correct:
                seen_comp_correct[comp_label] += 1

        # Track pair stats
        stats = pair_stats[gt_pair]
        if is_unseen:
            stats['unseen_count'] += 1
            if pair_correct:
                stats['unseen_correct'] += 1
            if comp_both_correct and not pair_correct:
                stats['unseen_comp_fail'] += 1
        else:
            stats['seen_count'] += 1
            if pair_correct:
                stats['seen_correct'] += 1
            if comp_both_correct and not pair_correct:
                stats['seen_comp_fail'] += 1

    # Save files
    print("Saving probability analysis files...")
    df_correct = pd.DataFrame(prob_correct_rows)
    df_incorrect = pd.DataFrame(prob_incorrect_rows)
    df_correct.to_csv(os.path.join(output_dir, 'probability_analysis_correct.csv'), index=False)
    df_incorrect.to_csv(os.path.join(output_dir, 'probability_analysis_incorrect.csv'), index=False)
    print(f"   probability_analysis_correct.csv ({len(df_correct)} samples)")
    print(f"   probability_analysis_incorrect.csv ({len(df_incorrect)} samples)")

    print("Saving confusion matrices...")
    def save_conf_matrix(conf_counter, name, headers):
        if not conf_counter:
            return
        data = [(*k, v) for k, v in conf_counter.most_common()]
        df = pd.DataFrame(data, columns=headers)
        df.to_csv(os.path.join(output_dir, f'{name}.csv'), index=False)
        print(f"   {name}.csv ({len(df)} pairs)")

    save_conf_matrix(verb_conf, 'verb_confusions', ['gt_verb', 'confused_with_verb', 'count'])
    save_conf_matrix(obj_conf, 'object_confusions', ['gt_object', 'confused_with_object', 'count'])

    if seen_comp_conf:
        data = [((k[0][0], k[0][1], k[1][0], k[1][1]), v) for k, v in seen_comp_conf.most_common()]
        df = pd.DataFrame([(k[0], k[1], k[2], k[3], v) for k, v in data],
                         columns=['gt_verb', 'gt_object', 'confused_with_verb', 'confused_with_object', 'count'])
        df.to_csv(os.path.join(output_dir, 'seen_composition_confusions.csv'), index=False)
        print(f"   seen_composition_confusions.csv ({len(df)} pairs)")

    if unseen_comp_conf:
        data = [((k[0][0], k[0][1], k[1][0], k[1][1]), v) for k, v in unseen_comp_conf.most_common()]
        df = pd.DataFrame([(k[0], k[1], k[2], k[3], v) for k, v in data],
                         columns=['gt_verb', 'gt_object', 'confused_with_verb', 'confused_with_object', 'count'])
        df.to_csv(os.path.join(output_dir, 'unseen_composition_confusions.csv'), index=False)
        print(f"   unseen_composition_confusions.csv ({len(df)} pairs)")

    print("Saving occurrence vs. correctness files...")
    def save_occurrence_csv(total_counter, correct_counter, name, item_name):
        rows = []
        for item, total in total_counter.items():
            correct = correct_counter[item]
            acc = (correct / total * 100) if total > 0 else 0
            rows.append({item_name: item, 'total': total, 'correct': correct, 'accuracy_pct': acc})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(output_dir, name), index=False)
        print(f"   {name} ({len(df)} items)")

    save_occurrence_csv(seen_verb_total, seen_verb_correct, 'seen_verb_occurrence_vs_correct.csv', 'verb')
    save_occurrence_csv(unseen_verb_total, unseen_verb_correct, 'unseen_verb_occurrence_vs_correct.csv', 'verb')
    save_occurrence_csv(seen_obj_total, seen_obj_correct, 'seen_object_occurrence_vs_correct.csv', 'object')
    save_occurrence_csv(unseen_obj_total, unseen_obj_correct, 'unseen_object_occurrence_vs_correct.csv', 'object')
    save_occurrence_csv(seen_comp_total, seen_comp_correct, 'seen_composition_occurrence_vs_correct.csv', 'composition')
    save_occurrence_csv(unseen_comp_total, unseen_comp_correct, 'unseen_composition_occurrence_vs_correct.csv', 'composition')

    print("Saving pair compositional error analysis...")
    comp_error_rows = []
    for (verb, obj), stats in pair_stats.items():
        comp_error_rows.append({
            'verb': verb,
            'object': obj,
            'seen count': stats['seen_count'],
            'unseen count': stats['unseen_count'],
            'seen: correct verb & object but wrong composition': stats['seen_comp_fail'],
            'unseen: correct verb & object but wrong composition': stats['unseen_comp_fail'],
        })

    if comp_error_rows:
        df = pd.DataFrame(comp_error_rows)
        df.to_csv(os.path.join(output_dir, 'pair_compositional_error_analysis.csv'), index=False)
        print(f"   pair_compositional_error_analysis.csv ({len(df)} pairs)")

    print("\nPrediction analysis complete!")
