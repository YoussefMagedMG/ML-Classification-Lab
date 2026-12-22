from classifier_lab import DATASETS, evaluate_dataset, get_dataset, load_dataset


def test_registry_has_ten_datasets():
    assert len(DATASETS) == 10
    assert get_dataset(1).key == "student"


def test_student_dataset_excludes_id():
    X, y = load_dataset(get_dataset("student"))
    assert X.shape == (500, 6)
    assert "Student_ID" not in X.columns
    assert set(y.unique()) == {"Pass", "Fail"}


def test_student_models_reach_expected_accuracy():
    result = evaluate_dataset(get_dataset("student"))
    assert result["models"]["Logistic Regression"]["accuracy"] == 0.94
    assert result["models"]["Gaussian Naive Bayes"]["accuracy"] == 0.94
