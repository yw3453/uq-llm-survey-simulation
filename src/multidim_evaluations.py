"""
Multi-dimensional evaluation module for categorical survey responses.

This module applies the general method to a multi-dimensional parameter: the vector of
category proportions of a survey question. For the OpinionQA dataset, the five answer
options are collapsed into three categories (negative, refused, positive) according to
the sign of their sentiment scores, and the parameter is a point in the probability
simplex of dimension d = 3.

Confidence sets:
- Synthetic confidence set (dilated KL set, from the first k synthetic answers):
      {u in simplex : KL(p_hat_k || u) <= C * (d - 1) * log(2 * (d - 1) / alpha) / k}
- Real confidence set (asymptotic likelihood-ratio set, from the n real answers):
      {u in simplex : KL(p_hat || u) <= chi2_{d-1}(gamma) / (2 * n)}
  By Wilks' theorem, 2 * n * KL(p_hat || p) converges to a chi-square distribution with
  d - 1 degrees of freedom, so the real confidence set has asymptotic coverage gamma.

The miscoverage proxy, the selection of k_hat and the train-test splits follow the general
method in evaluations.py. Results are saved in the same format as evaluations(), so that
plot_from_saved_evaluations() and sharpness_analysis() can be used to visualize them.
"""

import os
import json
import random
import copy
import numpy as np
from tqdm import tqdm
from scipy.stats import chi2

from .evaluations import find_k_hat

# Category names, in the order of the coordinates of the parameter
SENTIMENT_CATEGORIES = ['negative', 'refused', 'positive']


def collapse_sentiment_scores(scores: list | np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """
    Collapse OpinionQA sentiment scores into three categories by their sign.

    Args:
        scores (list or np.ndarray): Sentiment scores in {-1, -1/3, 0, 1/3, 1}.
            The score 0 corresponds to the 'Refused' option in all OpinionQA questions.
        tol (float, optional): Tolerance for treating a score as 0. Defaults to 1e-9.

    Returns:
        np.ndarray: Integer category labels: 0 (negative), 1 (refused), 2 (positive).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.full(scores.shape, 1, dtype=int)
    labels[scores < -tol] = 0
    labels[scores > tol] = 2
    return labels


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    KL divergence KL(p || q) between categorical distributions along the last axis.

    Uses the conventions 0 * log(0 / q) = 0 and p * log(p / 0) = inf for p > 0.
    Inputs are broadcast against each other.
    """
    p, q = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(q, dtype=float))
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
    return terms.sum(axis=-1)


def binary_kl_divergence(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    KL divergence between Bernoulli(p) and Bernoulli(x), elementwise.
    """
    p = np.asarray(p, dtype=float)
    x = np.asarray(x, dtype=float)
    stacked_p = np.stack([p, 1 - p], axis=-1)
    stacked_x = np.stack(np.broadcast_arrays(x, 1 - x), axis=-1)
    return kl_divergence(stacked_p, stacked_x)


def synthetic_threshold(k: np.ndarray, alpha: float, C: float, d: int) -> np.ndarray:
    """
    Radius of the dilated KL confidence set from k synthetic answers.
    """
    return C * (d - 1) * np.log(2 * (d - 1) / alpha) / np.asarray(k, dtype=float)


def real_threshold(n: int, gamma: float, d: int) -> float:
    """
    Radius of the asymptotic likelihood-ratio confidence set from n real answers.
    """
    return chi2.ppf(gamma, d - 1) / (2 * n)


def _simplex_directions(num_directions: int) -> np.ndarray:
    """
    Unit directions in the plane {v : sum(v) = 0} of the 3-dimensional simplex.

    Besides num_directions equally spaced directions, the six directions along the edges
    of the simplex are included, so that boundary points on the edges are found exactly.
    """
    e1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    e2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6)
    thetas = np.linspace(0, 2 * np.pi, num_directions, endpoint=False)
    directions = np.cos(thetas)[:, None] * e1 + np.sin(thetas)[:, None] * e2
    edge_directions = []
    for a in range(3):
        for b in range(3):
            if a != b:
                v = np.zeros(3)
                v[a], v[b] = 1.0, -1.0
                edge_directions.append(v / np.sqrt(2))
    return np.vstack([directions, np.array(edge_directions)])


def kl_set_boundary(p_hat: np.ndarray, radius: float, num_directions: int = 720, num_iterations: int = 100) -> np.ndarray:
    """
    Points on the boundary of the KL set {u in simplex : KL(p_hat || u) <= radius}.

    The set is convex and contains p_hat. Along each ray p_hat + t * v, the function
    t -> KL(p_hat || p_hat + t * v) is convex, vanishes at t = 0, and is therefore
    increasing for t > 0. The boundary point on each ray is found by bisection, and is
    clipped to the boundary of the simplex if the ray leaves the simplex first.

    Args:
        p_hat (np.ndarray): Center of the set, a probability vector of length 3.
        radius (float): Radius of the set in KL divergence.
        num_directions (int, optional): Number of equally spaced ray directions. Defaults to 720.
        num_iterations (int, optional): Number of bisection iterations. Defaults to 100.

    Returns:
        np.ndarray: Array of shape (num_directions + 6, 3) of boundary points.
    """
    p_hat = np.asarray(p_hat, dtype=float)
    directions = _simplex_directions(num_directions)
    # Largest t such that p_hat + t * v stays in the simplex
    with np.errstate(divide='ignore', invalid='ignore'):
        limits = np.where(directions < 0, p_hat[None, :] / -directions, np.inf)
    t_max = limits.min(axis=1)

    def kl_along_ray(t):
        points = np.clip(p_hat[None, :] + t[:, None] * directions, 0.0, 1.0)
        return kl_divergence(p_hat[None, :], points)

    inside_at_t_max = kl_along_ray(t_max) <= radius
    lower = np.zeros_like(t_max)
    upper = t_max.copy()
    for _ in range(num_iterations):
        mid = (lower + upper) / 2
        inside = kl_along_ray(mid) <= radius
        lower = np.where(inside, mid, lower)
        upper = np.where(inside, upper, mid)
    t_boundary = np.where(inside_at_t_max, t_max, lower)
    return np.clip(p_hat[None, :] + t_boundary[:, None] * directions, 0.0, 1.0)


def kl_set_coordinate_ranges(p_hat: np.ndarray, radius: np.ndarray, num_iterations: int = 100) -> np.ndarray:
    """
    Ranges of each coordinate over the KL set {u in simplex : KL(p_hat || u) <= radius}.

    For a fixed value x of the i-th coordinate, the minimum of KL(p_hat || u) over the
    other coordinates is the binary KL divergence between p_hat[i] and x. Hence the range of
    the i-th coordinate over the set is the binary KL interval {x : kl(p_hat[i] || x) <= radius}.

    Args:
        p_hat (np.ndarray): Centers of the sets, array of shape (..., d).
        radius (np.ndarray): Radii of the sets, broadcastable to p_hat.shape[:-1].
        num_iterations (int, optional): Number of bisection iterations. Defaults to 100.

    Returns:
        np.ndarray: Lengths of the coordinate ranges, array of shape (..., d).
    """
    p = np.asarray(p_hat, dtype=float)
    r = np.broadcast_to(np.asarray(radius, dtype=float)[..., None], p.shape)
    # Upper end: largest x in [p, 1] with kl(p || x) <= r
    lo_u, hi_u = p.copy(), np.ones_like(p)
    upper_is_one = binary_kl_divergence(p, np.ones_like(p)) <= r
    # Lower end: smallest x in [0, p] with kl(p || x) <= r
    lo_l, hi_l = np.zeros_like(p), p.copy()
    lower_is_zero = binary_kl_divergence(p, np.zeros_like(p)) <= r
    for _ in range(num_iterations):
        mid_u = (lo_u + hi_u) / 2
        inside_u = binary_kl_divergence(p, mid_u) <= r
        lo_u = np.where(inside_u, mid_u, lo_u)
        hi_u = np.where(inside_u, hi_u, mid_u)
        mid_l = (lo_l + hi_l) / 2
        inside_l = binary_kl_divergence(p, mid_l) <= r
        hi_l = np.where(inside_l, mid_l, hi_l)
        lo_l = np.where(inside_l, lo_l, mid_l)
    upper = np.where(upper_is_one, 1.0, lo_u)
    lower = np.where(lower_is_zero, 0.0, hi_l)
    return upper - lower


def real_set_coverage_check(
    real_counts: np.ndarray,
    gamma: float,
    num_resamples: int = 2000,
    seed: int = 0
) -> np.ndarray:
    """
    Parametric bootstrap check of the coverage of the real confidence sets.

    For each question, draws num_resamples multinomial samples of size n from the empirical
    distribution p_hat, and computes the frequency with which the asymptotic likelihood-ratio
    set built from the resample covers p_hat.

    Args:
        real_counts (np.ndarray): Category counts of the real answers, shape (num_questions, d).
        gamma (float): Target coverage probability of the real confidence sets.
        num_resamples (int, optional): Number of bootstrap resamples. Defaults to 2000.
        seed (int, optional): Random seed. Defaults to 0.

    Returns:
        np.ndarray: Estimated coverage probability for each question.
    """
    rng = np.random.default_rng(seed)
    real_counts = np.asarray(real_counts)
    d = real_counts.shape[1]
    coverages = np.zeros(len(real_counts))
    for j, counts in enumerate(real_counts):
        n = counts.sum()
        p_hat = counts / n
        resampled = rng.multinomial(n, p_hat, size=num_resamples) / n
        coverages[j] = np.mean(kl_divergence(resampled, p_hat[None, :]) <= real_threshold(n, gamma, d))
    return coverages


def _prefix_proportions(labels: np.ndarray, k_max: int, d: int) -> np.ndarray:
    """
    Empirical category proportions from the first k labels, for k = 1, ..., k_max.

    If k exceeds the number of available labels, all labels are used.
    """
    one_hot = np.eye(d)[labels]
    prefix_counts = np.cumsum(one_hot, axis=0)
    n = np.minimum(np.arange(1, k_max + 1), len(labels))
    return prefix_counts[n - 1] / n[:, None]


def precompute_multidim_statistics(
    real_labels: dict,
    synthetic_labels: dict,
    questions_id: list,
    alphas: list,
    gamma: float,
    k_max: int,
    C: float,
    k_min: int = 2,
    d: int = 3,
    num_directions: int = 720
) -> dict:
    """
    Precompute containment indicators and set sizes for every question and sample size k.

    The containment test {real set} subset of {synthetic set} holds if and only if the maximum
    of KL(p_hat_k || u) over the boundary points u of the real set is at most the radius of
    the synthetic set. This maximum does not depend on alpha, C or the train-test split.

    Args:
        real_labels (dict): Question ID -> array of real category labels.
        synthetic_labels (dict): Question ID -> array of synthetic category labels.
        questions_id (list): Question IDs to evaluate.
        alphas (list): Target miscoverage levels.
        gamma (float): Coverage probability of the real confidence sets.
        k_max (int): Simulation budget. If k exceeds the number of available synthetic
            answers, all available answers are used.
        C (float): Dilation factor of the synthetic confidence sets.
        k_min (int, optional): For k <= k_min, the synthetic set is the whole simplex. Defaults to 2.
        d (int, optional): Number of categories. Defaults to 3.
        num_directions (int, optional): Number of boundary points of each real set. Defaults to 720.

    Returns:
        dict: Keys:
            - 'contained' (dict): alpha -> boolean array (num_questions, k_max); entry [j, k-1]
              indicates whether the real set of question j is contained in the synthetic set
              from its first k synthetic answers.
            - 'sizes' (dict): alpha -> array (num_questions, k_max) of the largest coordinate
              range of the synthetic set.
            - 'num_available' (np.ndarray): Number of synthetic answers per question.
    """
    ks = np.arange(1, k_max + 1)
    num_available = np.array([len(synthetic_labels[q]) for q in questions_id])
    n_used = np.minimum(ks[None, :], num_available[:, None])
    full_set = n_used <= k_min

    max_kl = np.zeros((len(questions_id), k_max))
    proportions = np.zeros((len(questions_id), k_max, d))
    for j, q in enumerate(questions_id):
        labels = np.asarray(real_labels[q])
        real_p_hat = np.bincount(labels, minlength=d) / len(labels)
        boundary = kl_set_boundary(real_p_hat, real_threshold(len(labels), gamma, d), num_directions)
        proportions[j] = _prefix_proportions(np.asarray(synthetic_labels[q]), k_max, d)
        max_kl[j] = kl_divergence(proportions[j][:, None, :], boundary[None, :, :]).max(axis=1)

    contained, sizes = {}, {}
    for alpha in alphas:
        radius = synthetic_threshold(n_used, alpha, C, d)
        contained[alpha] = full_set | (max_kl <= radius)
        ranges = kl_set_coordinate_ranges(proportions, radius).max(axis=-1)
        sizes[alpha] = np.where(full_set, 1.0, ranges)
    return {'contained': contained, 'sizes': sizes, 'num_available': num_available}


def multidim_multiple_split_run(
    contained: np.ndarray,
    sizes: np.ndarray,
    questions_id: list,
    alpha: float,
    gamma: float,
    train_proportion: float,
    seed: int = 0,
    num_splits: int = 100
) -> dict:
    """
    Select k_hat on random train-test splits and evaluate it on the test questions.

    Uses the same split seeds and splitting procedure as multiple_split_run in evaluations.py,
    and the general method's threshold gamma * alpha.

    Args:
        contained (np.ndarray): Containment indicators (num_questions, k_max) for this alpha.
        sizes (np.ndarray): Synthetic set sizes (num_questions, k_max) for this alpha.
        questions_id (list): Question IDs, in the row order of contained and sizes.
        alpha (float): Target miscoverage level.
        gamma (float): Coverage probability of the real confidence sets.
        train_proportion (float): Proportion of questions used for training.
        seed (int, optional): Random seed for generating split seeds. Defaults to 0.
        num_splits (int, optional): Number of train-test splits. Defaults to 100.

    Returns:
        dict: Per-split lists 'k_hat_train', 'k_hat_test', 'test_miscov_rate',
            'synth_CI_widths_mean', 'test_synth_CI_widths_mean', 'Gks_train', 'Gks_test'.
    """
    np.random.seed(seed)
    split_seeds = [int(s) for s in np.random.randint(0, 10000, num_splits)]
    row = {q: j for j, q in enumerate(questions_id)}
    k_max = contained.shape[1]
    ks = np.arange(1, k_max + 1)
    threshold = alpha * gamma

    results = {key: [] for key in ['k_hat_train', 'k_hat_test', 'test_miscov_rate', 'synth_CI_widths_mean',
                                   'test_synth_CI_widths_mean', 'Gks_train', 'Gks_test']}
    for split_seed in split_seeds:
        random.seed(split_seed)
        shuffled = copy.deepcopy(questions_id)
        random.shuffle(shuffled)
        split_index = int(train_proportion * len(shuffled))
        train = np.array([row[q] for q in shuffled[:split_index]])
        test = np.array([row[q] for q in shuffled[split_index:]])

        Gks_train = 1 - contained[train].mean(axis=0)
        Gks_test = 1 - contained[test].mean(axis=0)
        k_hat_train = int(find_k_hat(ks, Gks_train, threshold))
        k_hat_test = int(find_k_hat(ks, Gks_test, threshold))
        if k_hat_train == 0:
            test_G, test_size = 0.0, 1.0
        else:
            test_G = Gks_test[k_hat_train - 1]
            test_size = sizes[test, k_hat_train - 1].mean()

        results['k_hat_train'].append(k_hat_train)
        results['k_hat_test'].append(k_hat_test)
        results['test_miscov_rate'].append(float(test_G))
        results['synth_CI_widths_mean'].append(float(sizes[train].mean()))
        results['test_synth_CI_widths_mean'].append(float(test_size))
        results['Gks_train'].append(Gks_train.tolist())
        results['Gks_test'].append(Gks_test.tolist())
    return results


def multidim_evaluations(
    dataset_name: str = 'OpinionQA',
    models: list = ['claude-3.5-haiku', 'deepseek-v3', 'gpt-3.5-turbo', 'gpt-4o-mini', 'gpt-4o', 'gpt-5-mini', 'llama-3.3-70B-instruct-turbo', 'mistral-7B-instruct-v0.3', 'random'],
    synthetic_answer_folder_name: str = 'synthetic_answers',
    evaluation_results_folder_name: str = 'evaluation_results_multidim',
    alphas: list = [0.05, 0.10, 0.15, 0.20],
    gamma: float = 0.5,
    k_max: int = 200,
    C: float = 2,
    train_proportion: float = 0.6,
    k_min: int = 2,
    seed: int = 0,
    num_splits: int = 100,
    num_directions: int = 720,
    num_coverage_resamples: int = 2000
) -> None:
    """
    Run the three-dimensional evaluation pipeline for multiple models and save the results.

    The five OpinionQA answer options are collapsed into three categories (negative, refused,
    positive). For each model and alpha, k_hat is selected with the general method over random
    train-test splits, using the dilated KL synthetic sets and the asymptotic likelihood-ratio
    real sets described in the module docstring. The size of a synthetic set is measured by
    the largest range of its coordinates.

    Results are saved to ../data/{dataset_name}/{evaluation_results_folder_name}/general/ in the
    same format as evaluations(), so they can be visualized with plot_from_saved_evaluations()
    (with types=['general']) and sharpness_analysis() (with type='general'). In addition,
    real_set_coverage.json records the bootstrap coverage of the real confidence sets.

    Args:
        dataset_name (str, optional): Only 'OpinionQA' is supported. Defaults to 'OpinionQA'.
        models (list, optional): Models to evaluate (must match synthetic answer file names).
        synthetic_answer_folder_name (str, optional): Folder containing synthetic answers.
        evaluation_results_folder_name (str, optional): Folder to save evaluation results.
            Defaults to 'evaluation_results_multidim'.
        alphas (list, optional): Target miscoverage levels. Defaults to [0.05, 0.10, 0.15, 0.20].
        gamma (float, optional): Coverage probability of the real confidence sets. Defaults to 0.5.
        k_max (int, optional): Simulation budget. Defaults to 200.
        C (float, optional): Dilation factor. Defaults to 2.
        train_proportion (float, optional): Proportion of questions for training. Defaults to 0.6.
        k_min (int, optional): For k <= k_min, the synthetic set is the whole simplex. Defaults to 2.
        seed (int, optional): Random seed for generating split seeds. Defaults to 0.
        num_splits (int, optional): Number of train-test splits. Defaults to 100.
        num_directions (int, optional): Number of boundary points of each real set. Defaults to 720.
        num_coverage_resamples (int, optional): Bootstrap resamples for the real-set coverage check.
            Defaults to 2000.
    """
    if dataset_name != 'OpinionQA':
        raise ValueError('multidim_evaluations() only supports the OpinionQA dataset.')
    d = len(SENTIMENT_CATEGORIES)

    with open(os.path.join('..', 'data', dataset_name, 'opinionqa_data.json'), 'r') as f:
        data = json.load(f)
    real_labels = {
        key: collapse_sentiment_scores([record['RESPONSE_NUMERIC'] for record in value['survey']])
        for key, value in data.items()
    }
    synthetic_labels_all = {}
    for model in models:
        path = os.path.join('..', 'data', dataset_name, synthetic_answer_folder_name, 'clean', f'{model}.json')
        with open(path, 'r') as f:
            synthetic_labels_all[model] = {key: collapse_sentiment_scores(v) for key, v in json.load(f).items()}

    keys_to_use = set(real_labels.keys())
    for model in models:
        keys_to_use = keys_to_use.intersection(synthetic_labels_all[model].keys())
    questions_id = sorted(keys_to_use)
    print(f'{len(questions_id)} questions are used for evaluation.')

    save_dir = os.path.join('..', 'data', dataset_name, evaluation_results_folder_name)
    type_dir = os.path.join(save_dir, 'general')
    os.makedirs(type_dir, exist_ok=True)

    # Coverage check of the real confidence sets
    real_counts = np.array([np.bincount(real_labels[q], minlength=d) for q in questions_id])
    coverages = real_set_coverage_check(real_counts, gamma, num_coverage_resamples, seed)
    coverage_summary = {
        'gamma': gamma,
        'num_resamples': num_coverage_resamples,
        'mean': float(coverages.mean()),
        'min': float(coverages.min()),
        'quantile_0.05': float(np.quantile(coverages, 0.05)),
        'max': float(coverages.max())
    }
    with open(os.path.join(save_dir, 'real_set_coverage.json'), 'w') as f:
        json.dump(coverage_summary, f, indent=2)
    print(f'Bootstrap coverage of the real confidence sets (target {gamma}): '
          f'mean {coverage_summary["mean"]:.3f}, min {coverage_summary["min"]:.3f}')

    reports_all = {}
    sharpness_all = {key: {} for key in ['Gks_train', 'Gks_test', 'k_hat_train', 'k_hat_test']}
    for model in tqdm(models, desc='Evaluating models'):
        stats = precompute_multidim_statistics(
            real_labels, synthetic_labels_all[model], questions_id, alphas, gamma, k_max, C,
            k_min=k_min, d=d, num_directions=num_directions
        )
        reports_all[model] = {}
        for key in sharpness_all:
            sharpness_all[key][model] = {}
        for alpha in alphas:
            results = multidim_multiple_split_run(
                stats['contained'][alpha], stats['sizes'][alpha], questions_id, alpha, gamma,
                train_proportion, seed=seed, num_splits=num_splits
            )
            num_exceeding = int(np.sum(np.array(results['k_hat_train']) >= stats['num_available'].min()))
            if num_exceeding > 0:
                print(f'Warning: for {model} and alpha={alpha}, k_hat_train reached the number of available '
                      f'synthetic answers ({stats["num_available"].min()}) in {num_exceeding}/{num_splits} splits.')
            reports_all[model][alpha] = {
                metric: {'mean': float(np.mean(results[metric])), 'std': float(np.std(results[metric]))}
                for metric in ['k_hat_train', 'synth_CI_widths_mean', 'k_hat_test', 'test_miscov_rate', 'test_synth_CI_widths_mean']
            }
            for key in sharpness_all:
                sharpness_all[key][model][alpha] = results[key]

    with open(os.path.join(type_dir, 'reports_all.json'), 'w') as f:
        json.dump(reports_all, f)
    with open(os.path.join(type_dir, 'sharpness_analysis_all.json'), 'w') as f:
        json.dump(sharpness_all, f)
    print(f'Results saved to {type_dir}')
