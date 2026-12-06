"""
Sensitivity of the simple method to the ordering of synthetic samples.

The selected k_hat depends on the order in which synthetic answers are consumed, because
the synthetic confidence interval at k uses the first k answers of each question. This
module re-runs the simple method (empirical mean inclusion test with Bernstein synthetic
confidence intervals) after randomly permuting the synthetic answers within each question,
and records the split-averaged test miscoverage rate, test interval width and kappa_hat.

The train-test splits are identical to those used by multiple_split_run() with the same
seed, so for the original ordering the results coincide with multiple_split_run().
"""

import os
import json
import random
import copy
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

from .evaluations import CI, find_k_hat, LLM_PLOT_INFO, THRESHOLD_COLOR


def load_opinionqa_answers(
    model: str = 'gpt-4o',
    models_for_questions: list = ['claude-3.5-haiku', 'deepseek-v3', 'gpt-3.5-turbo', 'gpt-4o-mini', 'gpt-4o', 'gpt-5-mini', 'llama-3.3-70B-instruct-turbo', 'mistral-7B-instruct-v0.3', 'random'],
    synthetic_answer_folder_name: str = 'synthetic_answers'
) -> tuple:
    """
    Load real OpinionQA answers and the synthetic answers of one model.

    The question set is the intersection of the questions answered by all models in
    models_for_questions, sorted, as in evaluations().

    Returns:
        tuple: (real_answers, synthetic_answers, questions_id), where the answers are dicts
            mapping question IDs to lists of sentiment scores.
    """
    with open(os.path.join('..', 'data', 'OpinionQA', 'opinionqa_data.json'), 'r') as f:
        data = json.load(f)
    real_answers = {key: [record.get('RESPONSE_NUMERIC', 0) for record in value['survey']] for key, value in data.items()}

    keys_to_use = set(data.keys())
    synthetic_answers = None
    for model_name in models_for_questions:
        with open(os.path.join('..', 'data', 'OpinionQA', synthetic_answer_folder_name, 'clean', f'{model_name}.json'), 'r') as f:
            answers = json.load(f)
        keys_to_use = keys_to_use.intersection(answers.keys())
        if model_name == model:
            synthetic_answers = answers
    if synthetic_answers is None:
        raise ValueError(f"model '{model}' must be included in models_for_questions")
    questions_id = sorted(keys_to_use)
    real_answers = {key: real_answers[key] for key in questions_id}
    synthetic_answers = {key: synthetic_answers[key] for key in questions_id}
    return real_answers, synthetic_answers, questions_id


def permute_synthetic_answers(synthetic_answers: dict, questions_id: list, seed: int) -> dict:
    """
    Randomly permute the synthetic answers within each question.

    Questions are processed in the order of questions_id with a single generator, so the
    permutation is fully determined by the seed.
    """
    rng = np.random.default_rng(seed)
    return {key: rng.permutation(np.asarray(synthetic_answers[key], dtype=float)).tolist() for key in questions_id}


def simple_coverage_and_widths(
    real_means: np.ndarray,
    synthetic_answers: dict,
    questions_id: list,
    alpha: float,
    k_max: int,
    C: float = 2,
    k_min: int = 2,
    full_param_CI: list = [-1, 1]
) -> tuple:
    """
    Coverage indicators and clipped widths of the Bernstein synthetic CIs for all questions and k.

    Vectorized version of synthetic_CI(CI_type='bernstein') combined with the 'simple'
    coverage test of G(), using the same floating-point operations.

    Args:
        real_means (np.ndarray): Real empirical means, in the order of questions_id.
        synthetic_answers (dict): Synthetic answers keyed by question ID.
        questions_id (list): Question IDs.
        alpha, k_max, C, k_min, full_param_CI: As in multiple_split_run().

    Returns:
        tuple: (covered, widths), arrays of shape (num_questions, k_max). Entry (j, k - 1)
            refers to question questions_id[j] with the first k synthetic answers.
    """
    num_questions = len(questions_id)
    lengths = np.array([len(synthetic_answers[key]) for key in questions_id])
    max_length = lengths.max()
    prefix_sum = np.zeros((num_questions, max_length))
    prefix_sq_sum = np.zeros((num_questions, max_length))
    for j, key in enumerate(questions_id):
        values = np.asarray(synthetic_answers[key], dtype=float)
        prefix_sum[j, :values.size] = np.cumsum(values)
        prefix_sq_sum[j, :values.size] = np.cumsum(values ** 2)

    ks = np.arange(1, k_max + 1)
    n = np.minimum(ks[None, :], lengths[:, None])
    rows = np.arange(num_questions)[:, None]
    m = prefix_sum[rows, n - 1] / n
    with np.errstate(divide='ignore', invalid='ignore'):
        variance = (prefix_sq_sum[rows, n - 1] - n * m ** 2) / (n - 1)
        sd = np.sqrt(np.maximum(variance, 0.0))
        me = sd * np.sqrt(2 * C * np.log(4/alpha) / n) + 7 / 3 * C * (full_param_CI[1] - full_param_CI[0]) * np.log(4/alpha) / (n - 1)
    lower = m - me
    upper = m + me
    full = (n <= k_min) | (n <= 1)
    lower = np.where(full, full_param_CI[0], lower)
    upper = np.where(full, full_param_CI[1], upper)

    covered = (lower <= real_means[:, None]) & (real_means[:, None] <= upper)
    widths = np.minimum(upper, full_param_CI[1]) - np.maximum(lower, full_param_CI[0])
    return covered, widths


def _split_indices(questions_id: list, train_proportion: float, seed: int, num_splits: int) -> list:
    """
    Train and test question indices of the splits used by multiple_split_run().
    """
    position = {key: j for j, key in enumerate(questions_id)}
    np.random.seed(seed)
    split_seeds = [int(s) for s in np.random.randint(0, 10000, num_splits)]
    splits = []
    for split_seed in split_seeds:
        random.seed(split_seed)
        random_questions_id = copy.deepcopy(questions_id)
        random.shuffle(random_questions_id)
        split_index = int(train_proportion * len(random_questions_id))
        train = np.array([position[key] for key in random_questions_id[:split_index]])
        test = np.array([position[key] for key in random_questions_id[split_index:]])
        splits.append((train, test))
    return splits


def simple_multiple_split_run(covered: np.ndarray, widths: np.ndarray, splits: list, alpha: float, full_param_CI: list = [-1, 1]) -> pd.DataFrame:
    """
    Simple-method train-test evaluation from precomputed coverage indicators and widths.

    Returns:
        pd.DataFrame: One row per split with columns 'k_hat_train', 'k_hat_test',
            'test_miscov_rate' and 'test_synth_CI_widths_mean', as in multiple_split_run().
    """
    k_max = covered.shape[1]
    ks = np.arange(1, k_max + 1)
    threshold = alpha / 2
    rows = []
    for train, test in splits:
        Gks_train = (len(train) - covered[train].sum(axis=0)) / len(train)
        Gks_test = (len(test) - covered[test].sum(axis=0)) / len(test)
        k_hat_train = int(find_k_hat(ks, Gks_train, threshold))
        k_hat_test = int(find_k_hat(ks, Gks_test, threshold))
        if k_hat_train == 0:
            test_G = 0.0
            test_width = float(full_param_CI[1] - full_param_CI[0])
        else:
            test_G = (len(test) - covered[test, k_hat_train - 1].sum()) / len(test)
            test_width = np.mean(widths[test, k_hat_train - 1])
        rows.append([k_hat_train, k_hat_test, test_G, test_width])
    return pd.DataFrame(rows, columns=['k_hat_train', 'k_hat_test', 'test_miscov_rate', 'test_synth_CI_widths_mean'])


def ordering_sensitivity(
    model: str = 'gpt-4o',
    synthetic_answer_folder_name: str = 'synthetic_answers',
    evaluation_results_folder_name: str = 'evaluation_results_ordering',
    alphas: list = [0.05, 0.10, 0.15, 0.20],
    gamma: float = 0.5,
    k_max: int = 200,
    C: float = 2,
    train_proportion: float = 0.6,
    k_min: int = 2,
    seed: int = 0,
    num_splits: int = 100,
    num_permutations: int = 100,
    permutation_seed: int = 0
) -> dict:
    """
    Run the simple method on OpinionQA for the original and permuted orderings of synthetic answers.

    Permutation p (p = 0, ..., num_permutations - 1) uses the seed permutation_seed + p.
    Every ordering is evaluated on the same num_splits train-test splits, and the statistics
    reported for an ordering are averages over the splits.

    Returns:
        dict: {alpha: {'original': {metric: value}, 'permutations': {metric: list}}}, with
            metrics 'test_miscov_rate' (scaled by 2, as in the plots of the simple method),
            'width' (test interval width) and 'kappa_hat' (k_hat_train / C). The dict is also
            saved to ../data/OpinionQA/{evaluation_results_folder_name}/ordering_sensitivity_{model}.json.
    """
    full_param_CI = [-1, 1]
    real_answers, synthetic_answers, questions_id = load_opinionqa_answers(model, synthetic_answer_folder_name=synthetic_answer_folder_name)
    print(f'{len(questions_id)} questions are used for evaluation.')
    real_means = np.array([CI(np.asarray(real_answers[key]), gamma)[0] for key in questions_id])
    splits = _split_indices(questions_id, train_proportion, seed, num_splits)

    def summarize(answers: dict, alpha: float) -> dict:
        covered, widths = simple_coverage_and_widths(real_means, answers, questions_id, alpha, k_max, C, k_min, full_param_CI)
        results = simple_multiple_split_run(covered, widths, splits, alpha, full_param_CI)
        num_hits_kmax = (results['k_hat_train'] == k_max).sum()
        if num_hits_kmax > 0:
            print(f'Warning: k_hat_train reached the maximum budget k_max={k_max} in {num_hits_kmax}/{num_splits} splits (alpha={alpha}). Consider increasing k_max.')
        return {
            'test_miscov_rate': float(results['test_miscov_rate'].mean() * 2),
            'width': float(results['test_synth_CI_widths_mean'].mean()),
            'kappa_hat': float(results['k_hat_train'].mean() / C)
        }

    metrics = ['test_miscov_rate', 'width', 'kappa_hat']
    output = {alpha: {'original': summarize(synthetic_answers, alpha), 'permutations': {metric: [] for metric in metrics}} for alpha in alphas}
    for p in tqdm(range(num_permutations), desc='Running permutations'):
        permuted = permute_synthetic_answers(synthetic_answers, questions_id, permutation_seed + p)
        for alpha in alphas:
            summary = summarize(permuted, alpha)
            for metric in metrics:
                output[alpha]['permutations'][metric].append(summary[metric])

    save_dir = os.path.join('..', 'data', 'OpinionQA', evaluation_results_folder_name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, f'ordering_sensitivity_{model}.json'), 'w') as f:
        json.dump({str(alpha): value for alpha, value in output.items()}, f)
    print(f'Results saved to {save_dir}')
    return output


def plot_ordering_sensitivity(
    model: str = 'gpt-4o',
    evaluation_results_folder_name: str = 'evaluation_results_ordering'
) -> None:
    """
    Box plots over permutations of the split-averaged metrics, one figure per metric.

    The x-axis shows the alpha values. Each box summarizes the permuted orderings and the
    marker shows the original ordering. Figures are saved as ordering_{metric}_{model}.pdf
    in ../data/OpinionQA/{evaluation_results_folder_name}/.
    """
    save_dir = os.path.join('..', 'data', 'OpinionQA', evaluation_results_folder_name)
    with open(os.path.join(save_dir, f'ordering_sensitivity_{model}.json'), 'r') as f:
        output = json.load(f)
    alphas = sorted(float(alpha) for alpha in output.keys())
    alpha_keys = [str(alpha) for alpha in alphas]
    color = LLM_PLOT_INFO[model]['color']
    box_width = 0.4 * min(np.diff(alphas)) if len(alphas) > 1 else 0.02

    file_names = {'test_miscov_rate': 'miscoverage', 'width': 'width', 'kappa_hat': 'kappa'}
    rows = []
    for metric, file_name in file_names.items():
        values = [output[key]['permutations'][metric] for key in alpha_keys]
        originals = [output[key]['original'][metric] for key in alpha_keys]
        plt.figure(figsize=(4, 4))
        plt.boxplot(values, positions=alphas, widths=box_width, patch_artist=True, manage_ticks=False,
                    boxprops={'facecolor': color, 'alpha': 0.5, 'edgecolor': 'black'},
                    medianprops={'color': 'black'},
                    flierprops={'marker': 'o', 'markersize': 3, 'markerfacecolor': 'none', 'markeredgecolor': 'black'})
        plt.scatter(alphas, originals, marker=LLM_PLOT_INFO[model]['marker'], s=60, color=color, edgecolors='black', zorder=3, label='original ordering')
        if metric == 'test_miscov_rate':
            for alpha in alphas:
                plt.hlines(alpha, alpha - box_width, alpha + box_width, color=THRESHOLD_COLOR, linestyle='--', linewidth=1.5, alpha=0.6, zorder=0)
        plt.xlabel(r'$\alpha$', fontsize=18)
        plt.xticks(alphas, [f'{alpha:.2f}' for alpha in alphas], fontsize=14)
        plt.yticks(fontsize=14)
        plt.xlim(alphas[0] - 2 * box_width, alphas[-1] + 2 * box_width)
        plt.legend(framealpha=0.3, fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'ordering_{file_name}_{model}.pdf'), bbox_inches='tight')
        plt.show()

        for key, alpha in zip(alpha_keys, alphas):
            permuted = np.array(output[key]['permutations'][metric])
            original = output[key]['original'][metric]
            rows.append([metric, alpha, original, permuted.mean(), permuted.std(), np.percentile(permuted, 5), np.percentile(permuted, 95), permuted.min(), permuted.max(), (permuted <= original).mean()])
    table = pd.DataFrame(rows, columns=['metric', 'alpha', 'original', 'mean', 'std', 'p5', 'p95', 'min', 'max', 'original_quantile'])
    table.to_csv(os.path.join(save_dir, f'ordering_summary_{model}.csv'), index=False)
