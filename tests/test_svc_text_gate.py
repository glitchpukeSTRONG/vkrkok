from ml.svc_text_gate import enough, fix_limit


def test_word_limit_rejects_an_intro_with_enough_characters():
    text = "материалы " * 35
    assert enough(text, 15)
    assert not enough(text, 40)


def test_word_limit_selection_preserves_recall_on_complete_texts():
    def row(words, coverage, recall, short):
        return dict(min_words=words, synthetic_prefix_rejected_by_length={35: short}, intact=dict(
            coverage=coverage, full_positive_recall=recall,
            rejected_by_label=[1, 0], accepted={"n": 29},
        ))

    assert fix_limit([row(15, .95, .9, 0), row(40, .95, .8, 30), row(60, .95, .9, 30)], 30) == 60
    assert fix_limit([row(15, .95, .9, 0), row(40, .8, .9, 30)], 30) is None
