"""FrugalGPT scorer baseline: the input it sees and the settings it inherits."""
import pytest

from cre_router.baselines.frugal_scorer import (
    DEFAULT_BASE_MODEL,
    FRUGALGPT_BASE_MODEL,
    ScorerConfig,
    scorer_input,
)


def test_the_scorer_sees_the_question_and_the_answer_only():
    """Not the token count. Our own estimator uses it; the baseline must not."""
    text = scorer_input("What is 2+2?", "The answer is 4.")
    assert text == "What is 2+2? The answer is 4."
    assert "num_tokens" not in text


def test_training_settings_are_the_ones_in_their_TrainingArguments():
    cfg = ScorerConfig()
    assert (cfg.epochs, cfg.batch_size, cfg.warmup_steps) == (8, 8, 500)
    assert (cfg.weight_decay, cfg.max_length, cfg.seed) == (0.01, 512, 2024)


def test_their_unusual_validation_split_is_kept_not_corrected():
    """test_size=0.55 in their code: 45% trains, 55% validates."""
    assert ScorerConfig().val_fraction == 0.55


def test_the_backbone_defaults_to_ours_so_the_comparison_is_of_methods():
    cfg = ScorerConfig()
    assert cfg.base_model == DEFAULT_BASE_MODEL
    assert cfg.base_model != FRUGALGPT_BASE_MODEL
    assert ScorerConfig(base_model=FRUGALGPT_BASE_MODEL).base_model == "distilbert-base-uncased"


def test_labels_must_be_binary():
    from cre_router.baselines.frugal_scorer import train_scorer
    with pytest.raises(ValueError, match="two-class"):
        train_scorer(["a", "b"], [0, 2], out_dir="/tmp/never-written")


def test_mismatched_lengths_raise_before_any_training_starts():
    from cre_router.baselines.frugal_scorer import train_scorer
    with pytest.raises(ValueError, match="against"):
        train_scorer(["a", "b", "c"], [1, 0], out_dir="/tmp/never-written")


def test_split_without_groups_is_their_row_split():
    from sklearn.model_selection import train_test_split
    from cre_router.baselines.frugal_scorer import split_rows
    tr, va = split_rows(100, 0.55, 2024)
    a, b = train_test_split(list(range(100)), test_size=0.55, random_state=2024)
    assert (tr, va) == (list(a), list(b))


def test_grouped_split_keeps_every_query_on_one_side():
    import math
    from cre_router.baselines.frugal_scorer import split_rows
    groups = [f"q{i // 5}" for i in range(500)]      # 100 queries, 5 answers each
    tr, va = split_rows(500, 0.55, 2024, groups)
    assert sorted(tr + va) == list(range(500))
    assert not {groups[i] for i in tr} & {groups[i] for i in va}
    assert len({groups[i] for i in va}) == math.ceil(0.55 * 100)   # sklearn rounds the held-out side up


def test_groups_must_match_rows():
    import pytest
    from cre_router.baselines.frugal_scorer import split_rows, train_scorer
    with pytest.raises(ValueError):
        split_rows(4, 0.5, 0, ["a", "b"])
    with pytest.raises(ValueError):
        train_scorer(["a", "b"], [0, 1], out_dir="/tmp/never-written", groups=["a"])
