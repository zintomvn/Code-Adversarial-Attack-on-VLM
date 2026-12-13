"""NumPy-only descriptive geometry. No pretrained imports or automatic metric selection."""
import numpy as np


def matrix(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or min(value.shape) < 2 or not np.isfinite(value).all():
        raise ValueError('Expected finite N by D matrix with N,D >= 2')
    return value


def unit(value):
    value = matrix(value)
    norms = np.linalg.norm(value, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError('Zero embedding norm')
    return value / norms


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return None
    return dict(n=int(values.size), mean=float(values.mean()), std=float(values.std()),
                min=float(values.min()), p05=float(np.quantile(values, .05)),
                median=float(np.median(values)), p95=float(np.quantile(values, .95)), max=float(values.max()))


def geometry(features, random_seed=0, random_pairs=4096):
    """Spectrum of centered sample covariance; entropy rank is NOT matrix rank."""
    x = matrix(features)
    n, d = x.shape
    centered = x-x.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = singular**2/(n-1)
    tolerance = max(n, d)*np.finfo(float).eps*(singular[0] if singular.size else 0)
    rank = int(np.sum(singular > tolerance))
    variance = float(eigenvalues.sum())
    shares = eigenvalues/variance if variance > 0 else np.zeros_like(eigenvalues)
    positive = shares[shares > 0]
    normalized = unit(x)
    mean_direction = normalized.mean(axis=0)
    rng = np.random.default_rng(random_seed)
    first = rng.integers(0, n, size=random_pairs)
    offset = rng.integers(1, n, size=random_pairs)
    second = (first+offset) % n
    random_cos = np.sum(normalized[first]*normalized[second], axis=1)
    result = dict(n=n, dimension=d, centered_rank_upper_bound=min(n-1,d), numerical_centered_rank=rank,
                  spectrum=eigenvalues.tolist(), spectrum_explained_fraction=shares.tolist(),
                  effective_rank_entropy=float(np.exp(-np.sum(positive*np.log(positive)))) if positive.size else 0.,
                  participation_ratio=float(1/np.sum(shares**2)) if variance > 0 else 0.,
                  top1_variance_fraction=float(shares[0]) if shares.size else 0.,
                  top10_variance_fraction=float(shares[:10].sum()),
                  unit_mean_vector_norm=float(np.linalg.norm(mean_direction)),
                  nonmatching_random_pair_cosine=summary(random_cos),
                  norm=summary(np.linalg.norm(x,axis=1)),
                  warning='Spectrum is sample-dependent; no covariance inverse, whitening or automatic attack metric is fitted.')
    # This diagnostic basis is learned from the supplied fit subset only.
    return result, dict(mean=x.mean(axis=0), eigenbasis_rows=vt, eigenvalues=eigenvalues)


def cross_modal(images, texts):
    images, texts = unit(images), unit(texts)
    if images.shape != texts.shape:
        raise ValueError('Image/text projected shapes must match')
    n = len(images)
    matched = np.sum(images*texts, axis=1)
    mismatched = np.sum(images*np.roll(texts,1,axis=0), axis=1)
    return dict(matched_cosine=summary(matched), fixed_deranged_caption_cosine=summary(mismatched),
                matched_minus_deranged_margin=summary(matched-mismatched),
                image_to_text_recall1=float(np.mean(np.argmax(images@texts.T,axis=1)==np.arange(n))),
                text_to_image_recall1=float(np.mean(np.argmax(texts@images.T,axis=1)==np.arange(n))),
                unit_modality_mean_gap_l2=float(np.linalg.norm(images.mean(0)-texts.mean(0))),
                warning='Modality mean gap differs from within-modality covariance anisotropy. Deranged pairs may share semantics.')


def contribution_concentration(first, second, eigenbasis_rows=None):
    """Absolute dot-contribution shares, explicitly basis-dependent; signed dot also saved."""
    first, second = unit(first), unit(second)
    if first.shape != second.shape:
        raise ValueError('Contribution pair shapes differ')
    if eigenbasis_rows is not None:
        basis = matrix(eigenbasis_rows)
        if basis.shape[1] != first.shape[1]:
            raise ValueError('Eigenbasis dimension mismatch')
        first, second = first@basis.T, second@basis.T
    contributions = first*second
    absolute = np.abs(contributions)
    denominator = absolute.sum(1)
    shares = np.divide(absolute, denominator[:,None], out=np.zeros_like(absolute), where=denominator[:,None]>0)
    ordered = np.sort(shares,axis=1)[:,::-1]
    return dict(signed_dot_in_reported_basis=summary(contributions.sum(1)),
                top1_absolute_share=summary(ordered[:,0]),
                top10_absolute_share=summary(ordered[:,:10].sum(1)),
                zero_absolute_contribution_pairs=int(np.sum(denominator==0)),
                basis='fit-centered PCA eigenvectors; may span only sample rank' if eigenbasis_rows is not None else 'native model coordinates; NOT rotation invariant',
                warning='Absolute contribution concentration is not causal importance or pixel-gradient attribution; a truncated PCA basis need not preserve cosine.')


def labeled_image_margin(features, group_ids):
    """Optional clean image-image discrimination using externally declared group labels."""
    x = unit(features)
    groups = np.asarray(group_ids)
    if len(groups) != len(x):
        raise ValueError('Group count mismatch')
    similarity = x@x.T
    positives, negatives = [], []
    for i in range(len(x)):
        same = np.where((groups==groups[i]) & (np.arange(len(x))!=i))[0]
        other = np.where(groups!=groups[i])[0]
        if same.size and other.size:
            positives.append(float(similarity[i,same].mean()))
            negatives.append(float(similarity[i,other].mean()))
    if not positives:
        return dict(available=False, reason='No independently labeled positive and negative image pairs in this subset')
    return dict(available=True, positive_mean_cosine=summary(positives), negative_mean_cosine=summary(negatives),
                positive_minus_negative_margin=summary(np.asarray(positives)-negatives),
                warning='Group labels define coarse semantics, not exact scene or attack success.')
