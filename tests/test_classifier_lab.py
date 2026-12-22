import subprocess
import sys


def test_student_dataset():
    result = subprocess.run(
        [sys.executable, "classifier_lab.py", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("Accuracy: 0.94") == 2
