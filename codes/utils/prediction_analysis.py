import csv
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _pair_to_label(verb, obj):
    return f"{verb} + {obj}"


def _tensor_to_int_list(tensor_like):
    if isinstance(tensor_like, torch.Tensor):
        return [int(x) for x in tensor_like.cpu().tolist()]
    return [int(x) for x in tensor_like]


def _build_component_predictions(all_logits, dataset):
    """
    Build separate verb/object predictions from pair logits.
    We use max-over-compositions per class so component correctness can differ
    from pair top-1 correctness.
    """
    pair_attrs = torch.tensor([dataset.attr2idx[a] for a, _ in dataset.pairs], dtype=torch.long)
    pair_objs = torch.tensor([dataset.obj2idx[o] for _, o in dataset.pairs], dtype=torch.long)

    # Top-1 pair prediction.
    pred_pair_idx = torch.argmax(all_logits, dim=1)
    pred_attr_from_pair = pair_attrs[pred_pair_idx]
    pred_obj_from_pair = pair_objs[pred_pair_idx]

    # Component predictions from pair-score marginals.
    num_attrs = len(dataset.attrs)
    num_objs = len(dataset.objs)
    n = all_logits.shape[0]

    attr_scores = torch.full((n, num_attrs), -1e10, dtype=all_logits.dtype)
    obj_scores = torch.full((n, num_objs), -1e10, dtype=all_logits.dtype)

    for attr_idx in range(num_attrs):
        mask = pair_attrs == attr_idx
        attr_scores[:, attr_idx] = all_logits[:, mask].max(dim=1).values

    for obj_idx in range(num_objs):
        mask = pair_objs == obj_idx
        obj_scores[:, obj_idx] = all_logits[:, mask].max(dim=1).values

    pred_attr_component = torch.argmax(attr_scores, dim=1)
    pred_obj_component = torch.argmax(obj_scores, dim=1)

    return {
        "pred_pair_idx": pred_pair_idx,
        "pred_attr_from_pair": pred_attr_from_pair,
        "pred_obj_from_pair": pred_obj_from_pair,
        "pred_attr_component": pred_attr_component,
        "pred_obj_component": pred_obj_component,
    }


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_occurrence_vs_correct(stats_rows, item_key, title, output_path, top_n=30):
    if not stats_rows:
        return

    rows_sorted = sorted(stats_rows, key=lambda x: x["total"], reverse=True)[:top_n]
    labels = [r[item_key] for r in rows_sorted]
    totals = [r["total"] for r in rows_sorted]
    corrects = [r["correct"] for r in rows_sorted]

    fig_w = max(12, min(20, int(len(labels) * 0.5) + 6))
    plt.figure(figsize=(fig_w, 6))

    x = range(len(labels))
    plt.bar(x, totals, label="occurrence", color="#8ecae6")
    plt.bar(x, corrects, label="correct", color="#219ebc")

    plt.xticks(list(x), labels, rotation=65, ha="right", fontsize=8)
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _build_count_rows(total_counter, correct_counter, key_name):
    rows = []
    for key, total in sorted(total_counter.items(), key=lambda x: (-x[1], x[0])):
        correct = int(correct_counter.get(key, 0))
        acc = (100.0 * correct / total) if total > 0 else 0.0
        rows.append({key_name: key, "total": int(total), "correct": correct, "accuracy_pct": round(acc, 3)})
    return rows


def _aggregate_confusions(sample_rows, split_name):
    verb_counter = Counter()
    obj_counter = Counter()
    pair_counter = Counter()

    for row in sample_rows:
        if row["split_group"] != split_name:
            continue
        if row["pair_correct"] == 1:
            continue

        gt_v = row["gt_verb"]
        gt_o = row["gt_object"]
        # For verb/object confusion we track the component predictor's output
        # (pred_component_verb/object) because component_verb_correct /
        # component_object_correct are derived from that predictor.
        # For pair-level confusion we use the top-1 pair predictor's output.
        comp_pr_v = row["pred_component_verb"]
        comp_pr_o = row["pred_component_object"]
        pair_pr_v = row["pred_pair_verb"]
        pair_pr_o = row["pred_pair_object"]

        if row["component_verb_correct"] == 0:
            verb_counter[(gt_v, comp_pr_v)] += 1
        if row["component_object_correct"] == 0:
            obj_counter[(gt_o, comp_pr_o)] += 1
        pair_counter[((gt_v, gt_o), (pair_pr_v, pair_pr_o))] += 1

    return verb_counter, obj_counter, pair_counter


def _write_per_video_failures(output_dir, split_name, sample_rows):
    """
    Write three per-video failure CSVs for one split (seen / unseen):
      {split}_verb_failure_per_video.csv    – rows where verb component prediction is wrong
      {split}_object_failure_per_video.csv  – rows where object component prediction is wrong
      {split}_composition_failure_per_video.csv – rows where top-1 pair prediction is wrong
    """
    subset = [r for r in sample_rows if r["split_group"] == split_name]

    # --- verb failures (Req 1) ---
    verb_fail_rows = [
        {
            "video_id": r["video_id"],
            "split_group": r["split_group"],
            "gt_verb": r["gt_verb"],
            "confused_with_verb": r["pred_component_verb"],
        }
        for r in subset if r["component_verb_correct"] == 0
    ]
    _write_csv(
        os.path.join(output_dir, f"{split_name}_verb_failure_per_video.csv"),
        ["video_id", "split_group", "gt_verb", "confused_with_verb"],
        verb_fail_rows,
    )

    # --- object failures ---
    obj_fail_rows = [
        {
            "video_id": r["video_id"],
            "split_group": r["split_group"],
            "gt_object": r["gt_object"],
            "confused_with_object": r["pred_component_object"],
        }
        for r in subset if r["component_object_correct"] == 0
    ]
    _write_csv(
        os.path.join(output_dir, f"{split_name}_object_failure_per_video.csv"),
        ["video_id", "split_group", "gt_object", "confused_with_object"],
        obj_fail_rows,
    )

    # --- composition failures (Req 2) ---
    comp_fail_rows = [
        {
            "video_id": r["video_id"],
            "split_group": r["split_group"],
            "gt_pair": r["gt_pair"],
            "confused_with_pair": r["pred_pair"],
            "gt_verb": r["gt_verb"],
            "gt_object": r["gt_object"],
            "pred_pair_verb": r["pred_pair_verb"],
            "pred_pair_object": r["pred_pair_object"],
        }
        for r in subset if r["pair_correct"] == 0
    ]
    _write_csv(
        os.path.join(output_dir, f"{split_name}_composition_failure_per_video.csv"),
        ["video_id", "split_group", "gt_pair", "confused_with_pair",
         "gt_verb", "gt_object", "pred_pair_verb", "pred_pair_object"],
        comp_fail_rows,
    )


def _write_confusion_tables(output_dir, split_name, verb_counter, obj_counter, pair_counter):
    verb_rows = []
    for (gt_v, pr_v), cnt in verb_counter.most_common():
        verb_rows.append({
            "split_group": split_name,
            "gt_verb": gt_v,
            "confused_with_verb": pr_v,
            "count": int(cnt),
        })

    obj_rows = []
    for (gt_o, pr_o), cnt in obj_counter.most_common():
        obj_rows.append({
            "split_group": split_name,
            "gt_object": gt_o,
            "confused_with_object": pr_o,
            "count": int(cnt),
        })

    pair_rows = []
    for ((gt_v, gt_o), (pr_v, pr_o)), cnt in pair_counter.most_common():
        pair_rows.append({
            "split_group": split_name,
            "gt_pair": _pair_to_label(gt_v, gt_o),
            "confused_with_pair": _pair_to_label(pr_v, pr_o),
            "gt_verb": gt_v,
            "gt_object": gt_o,
            "pred_verb": pr_v,
            "pred_object": pr_o,
            "count": int(cnt),
        })

    _write_csv(
        os.path.join(output_dir, f"{split_name}_verb_confusions.csv"),
        ["split_group", "gt_verb", "confused_with_verb", "count"],
        verb_rows,
    )
    _write_csv(
        os.path.join(output_dir, f"{split_name}_object_confusions.csv"),
        ["split_group", "gt_object", "confused_with_object", "count"],
        obj_rows,
    )
    _write_csv(
        os.path.join(output_dir, f"{split_name}_composition_confusions.csv"),
        ["split_group", "gt_pair", "confused_with_pair", "gt_verb", "gt_object", "pred_verb", "pred_object", "count"],
        pair_rows,
    )


def _build_compositional_error_rows(sample_rows):
    pair_stats = defaultdict(lambda: {
        "total": 0,
        "seen_count": 0,
        "unseen_count": 0,
        "seen_comp_fail": 0,
        "unseen_comp_fail": 0,
    })

    for row in sample_rows:
        key = (row["gt_verb"], row["gt_object"])
        stats = pair_stats[key]
        stats["total"] += 1

        split_group = row["split_group"]
        if split_group == "seen":
            stats["seen_count"] += 1
        else:
            stats["unseen_count"] += 1

        # Composition failure despite correct component predictions.
        if row["component_both_correct"] == 1 and row["pair_correct"] == 0:
            if split_group == "seen":
                stats["seen_comp_fail"] += 1
            else:
                stats["unseen_comp_fail"] += 1

    rows = []
    for (verb, obj), stats in pair_stats.items():
        rows.append({
            "verb": verb,
            "object": obj,
            "total frequency": int(stats["total"]),
            "seen count": int(stats["seen_count"]),
            "unseen count": int(stats["unseen_count"]),
            "seen: correct verb & object but wrong composition": int(stats["seen_comp_fail"]),
            "unseen: correct verb & object but wrong composition": int(stats["unseen_comp_fail"]),
        })

    rows.sort(key=lambda r: (r["total frequency"], r["verb"], r["object"]))
    return rows


def generate_prediction_analysis(dataset, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, output_dir):
    """
    Produce requested analysis artifacts.
    Saves:
      - per_video_predictions.csv
      - seen/unseen_verb_confusions.csv          (aggregated: which verb confused with which)
      - seen/unseen_object_confusions.csv        (aggregated: which object confused with which)
      - seen/unseen_composition_confusions.csv   (aggregated: which composition confused with which)
      - seen/unseen_verb_failure_per_video.csv   (per-video: video_id + gt_verb + confused_with_verb)
      - seen/unseen_object_failure_per_video.csv (per-video: video_id + gt_object + confused_with_object)
      - seen/unseen_composition_failure_per_video.csv (per-video: video_id + gt_pair + confused_with_pair)
    - pair_compositional_error_analysis.csv
      - seen/unseen occurrence-vs-correct CSV + plots for verb/object/composition
      - analysis_summary.txt
    """
    _ensure_dir(output_dir)
    plot_dir = os.path.join(output_dir, "plots")
    _ensure_dir(plot_dir)

    gt_attr = _tensor_to_int_list(all_attr_gt)
    gt_obj = _tensor_to_int_list(all_obj_gt)
    gt_pair = _tensor_to_int_list(all_pair_gt)

    preds = _build_component_predictions(all_logits.cpu(), dataset)
    pred_pair_idx = _tensor_to_int_list(preds["pred_pair_idx"])
    pred_attr_pair = _tensor_to_int_list(preds["pred_attr_from_pair"])
    pred_obj_pair = _tensor_to_int_list(preds["pred_obj_from_pair"])
    pred_attr_comp = _tensor_to_int_list(preds["pred_attr_component"])
    pred_obj_comp = _tensor_to_int_list(preds["pred_obj_component"])

    # DataLoader in testing uses shuffle=False, so sample order matches dataset.data.
    sample_ids = [item[0] for item in dataset.data]

    train_pair_set = set(dataset.train_pairs)
    idx2attr = {v: k for k, v in dataset.attr2idx.items()}
    idx2obj = {v: k for k, v in dataset.obj2idx.items()}
    idx2pair = {v: k for k, v in dataset.pair2idx.items()}

    sample_rows = []
    for i in range(len(sample_ids)):
        gt_attr_idx = gt_attr[i]
        gt_obj_idx = gt_obj[i]
        gt_pair_idx = gt_pair[i]

        pr_attr_pair_idx = pred_attr_pair[i]
        pr_obj_pair_idx = pred_obj_pair[i]
        pr_attr_comp_idx = pred_attr_comp[i]
        pr_obj_comp_idx = pred_obj_comp[i]

        gt_verb = idx2attr[gt_attr_idx]
        gt_object = idx2obj[gt_obj_idx]
        gt_pair_name = _pair_to_label(gt_verb, gt_object)

        pred_pair = idx2pair[pred_pair_idx[i]]
        pred_pair_verb, pred_pair_object = pred_pair

        split_group = "seen" if (gt_verb, gt_object) in train_pair_set else "unseen"
        pair_correct = int(pred_pair_idx[i] == gt_pair_idx)
        comp_verb_correct = int(pr_attr_comp_idx == gt_attr_idx)
        comp_obj_correct = int(pr_obj_comp_idx == gt_obj_idx)
        comp_both_correct = int(comp_verb_correct == 1 and comp_obj_correct == 1)

        row = {
            "video_id": sample_ids[i],
            "split_group": split_group,
            "gt_verb": gt_verb,
            "gt_object": gt_object,
            "gt_pair": gt_pair_name,
            "pred_pair_verb": pred_pair_verb,
            "pred_pair_object": pred_pair_object,
            "pred_pair": _pair_to_label(pred_pair_verb, pred_pair_object),
            "pred_component_verb": idx2attr[pr_attr_comp_idx],
            "pred_component_object": idx2obj[pr_obj_comp_idx],
            "pair_correct": pair_correct,
            "component_verb_correct": comp_verb_correct,
            "component_object_correct": comp_obj_correct,
            "component_both_correct": comp_both_correct,
        }
        sample_rows.append(row)

    _write_csv(
        os.path.join(output_dir, "per_video_predictions.csv"),
        [
            "video_id", "split_group", "gt_verb", "gt_object", "gt_pair",
            "pred_pair_verb", "pred_pair_object", "pred_pair",
            "pred_component_verb", "pred_component_object",
            "pair_correct", "component_verb_correct", "component_object_correct", "component_both_correct"
        ],
        sample_rows,
    )

    pair_compositional_rows = _build_compositional_error_rows(sample_rows)
    _write_csv(
        os.path.join(output_dir, "pair_compositional_error_analysis.csv"),
        [
            "verb",
            "object",
            "total frequency",
            "seen count",
            "unseen count",
            "seen: correct verb & object but wrong composition",
            "unseen: correct verb & object but wrong composition",
        ],
        pair_compositional_rows,
    )

    # 1-2) Confusions for seen and unseen separately.
    for split_name in ["seen", "unseen"]:
        verb_counter, obj_counter, pair_counter = _aggregate_confusions(sample_rows, split_name)
        _write_confusion_tables(output_dir, split_name, verb_counter, obj_counter, pair_counter)
        _write_per_video_failures(output_dir, split_name, sample_rows)

    # 4) Occurrence vs correctness for verb/object/composition per split.
    summary_lines = []
    for split_name in ["seen", "unseen"]:
        subset = [r for r in sample_rows if r["split_group"] == split_name]

        verb_total = Counter(r["gt_verb"] for r in subset)
        verb_correct = Counter(r["gt_verb"] for r in subset if r["component_verb_correct"] == 1)

        obj_total = Counter(r["gt_object"] for r in subset)
        obj_correct = Counter(r["gt_object"] for r in subset if r["component_object_correct"] == 1)

        pair_total = Counter(r["gt_pair"] for r in subset)
        pair_correct = Counter(r["gt_pair"] for r in subset if r["pair_correct"] == 1)

        verb_rows = _build_count_rows(verb_total, verb_correct, "verb")
        obj_rows = _build_count_rows(obj_total, obj_correct, "object")
        pair_rows = _build_count_rows(pair_total, pair_correct, "composition")

        _write_csv(
            os.path.join(output_dir, f"{split_name}_verb_occurrence_vs_correct.csv"),
            ["verb", "total", "correct", "accuracy_pct"],
            verb_rows,
        )
        _write_csv(
            os.path.join(output_dir, f"{split_name}_object_occurrence_vs_correct.csv"),
            ["object", "total", "correct", "accuracy_pct"],
            obj_rows,
        )
        _write_csv(
            os.path.join(output_dir, f"{split_name}_composition_occurrence_vs_correct.csv"),
            ["composition", "total", "correct", "accuracy_pct"],
            pair_rows,
        )

        _plot_occurrence_vs_correct(
            verb_rows,
            "verb",
            f"{split_name.title()} Verb: Occurrence vs Correct",
            os.path.join(plot_dir, f"{split_name}_verb_occurrence_vs_correct.png"),
        )
        _plot_occurrence_vs_correct(
            obj_rows,
            "object",
            f"{split_name.title()} Object: Occurrence vs Correct",
            os.path.join(plot_dir, f"{split_name}_object_occurrence_vs_correct.png"),
        )
        _plot_occurrence_vs_correct(
            pair_rows,
            "composition",
            f"{split_name.title()} Composition: Occurrence vs Correct",
            os.path.join(plot_dir, f"{split_name}_composition_occurrence_vs_correct.png"),
        )

        summary_lines.append(f"{split_name}: samples={len(subset)}")
        summary_lines.append(f"{split_name}: verb_classes={len(verb_rows)}, object_classes={len(obj_rows)}, composition_classes={len(pair_rows)}")

    total_comp_fail = sum(
        r["seen: correct verb & object but wrong composition"] +
        r["unseen: correct verb & object but wrong composition"]
        for r in pair_compositional_rows
    )
    summary_lines.append(f"component-correct-but-pair-wrong={total_comp_fail}")

    with open(os.path.join(output_dir, "analysis_summary.txt"), "w") as f:
        f.write("\n".join(summary_lines) + "\n")
